"""
pick_mink.py
============

Pick-and-place pipeline for a deformable bag (chips pack) with the Franka
Panda arm in MuJoCo, instrumented with the deformable-object metrics defined
in Section 2.6 of the thesis.

Compared to the original version, this file:

* swaps the position-controlled "crush" gripper for an adaptive force-feedback
  controller that closes only until a target contact force is reached
  (`AdaptiveForceGripController`); the original behaviour is preserved as a
  baseline through ``--mode crush``;
* monitors compression of the bag via `CompressionMonitor` (volume loss,
  local strain, strain-energy proxy);
* tracks the success criterion via `SuccessChecker`
  (reached / intact / lifted / held);
* writes a per-step CSV and a per-episode JSON summary via `MetricsLogger`,
  ready for the analysis tables in Section 2.9;
* optionally applies domain randomization on reset
  (`DomainRandomizer`, --randomize flag).

The state machine itself is kept identical so that comparisons between modes
are apples-to-apples.

Run with::

    python pick_mink.py                       # default: force mode, no DR
    python pick_mink.py --mode crush          # original baseline
    python pick_mink.py --target-force 8.0    # force sweep
    python pick_mink.py --randomize           # enable domain randomization
    python pick_mink.py --headless            # no viewer, max throughput
    python pick_mink.py --max-steps 4000      # episode length cap
"""

from __future__ import annotations

import argparse
import os
import time
from dataclasses import dataclass
from typing import Optional

import mink
import mujoco
import mujoco.viewer
import numpy as np

from compression_monitor import CompressionMonitor, CompressionThresholds
from domain_randomizer import DomainRandomizer, RandomizationConfig
from force_grip_controller import (
    AdaptiveForceGripController,
    FixedPositionGripController,
    ForceGripParams,
    GRIP_OPEN,
)
from force_sensing import GripForceSensor
from grasp_reward import RewardWeights, compute_reward
from metrics_logger import MetricsLogger
from success_checker import SuccessChecker, SuccessConfig

# Path to the model XML, identical to the original.
_XML = "../mink/examples/franka_emika_panda/chipsmodelsecond.xml"

SLEEP_DT = 0.000001
IK_DT = 0.01
APPROACH_STEPS = 300
LIFT_Z = 0.65


# ---------------------------------------------------------------------------
# Arm IK controller (unchanged from original)
# ---------------------------------------------------------------------------

class ArmIKController:
    def __init__(self, model, data, configuration, site_name,
                 ik_dt=IK_DT, approach_steps=APPROACH_STEPS):
        self.model = model
        self.data = data
        self.configuration = configuration
        self.site_id = model.site(site_name).id
        self.ik_dt = ik_dt

        gain = 1.0 - 0.01 ** (1.0 / approach_steps)
        self.task = mink.FrameTask(
            frame_name=site_name,
            frame_type="site",
            position_cost=1.0,
            orientation_cost=1.0,
            gain=gain,
        )

    @property
    def ee_pos(self):
        return self.data.site_xpos[self.site_id].copy()

    def set_gain(self, gain):
        self.task.gain = gain

    def move_to(self, pos, R):
        self.configuration.q[:7] = self.data.qpos[:7]
        self.task.set_target(mink.SE3.from_rotation_and_translation(R, pos))
        vel = mink.solve_ik(self.configuration, [self.task], self.ik_dt,
                            "daqp", damping=1e-3)
        self.configuration.integrate_inplace(vel, self.ik_dt)
        self.data.ctrl[:7] = self.configuration.q[:7]


# ---------------------------------------------------------------------------
# Pick-and-place state machine
# ---------------------------------------------------------------------------

class PickAndPlaceTask:
    """
    Same phase order as the original:
        APPROACH → GRIP → LIFT → MOVE → LOWER → RELEASE → RETREAT

    The GRIP phase delegates to the gripper controller (force or position
    based) and exits when the controller reports it is settled.
    """

    APPROACH = "approach"
    GRIP = "grip"
    LIFT = "lift"
    MOVE = "move"
    LOWER = "lower"
    RELEASE = "release"
    RETREAT = "retreat"

    def __init__(self, arm: ArmIKController, gripper, force_sensor: GripForceSensor,
                 model, data, table_geom_name="table_top", lift_z=LIFT_Z):
        self.arm = arm
        self.gripper = gripper
        self.force_sensor = force_sensor
        self.model = model
        self.data = data
        self.table_id = model.geom(table_geom_name).id
        self.lift_z = lift_z
        self.phase = self.APPROACH

        self.R_carry = (mink.SO3.from_y_radians(np.pi)
                        @ mink.SO3.from_z_radians(np.pi / 2))

    # -- helpers ------------------------------------------------------------

    def _bag_top(self):
        verts = self.data.flexvert_xpos
        center = verts.mean(axis=0).copy()
        center[2] = verts[:, 2].max()
        return center

    def _table_top_z(self):
        pos = self.data.geom_xpos[self.table_id]
        half_z = self.model.geom_size[self.table_id][2]
        return pos[2] + half_z

    def _table_xy(self):
        return self.data.geom_xpos[self.table_id][:2].copy()

    def _measured_force(self) -> float:
        return self.force_sensor.measure(self.data).total_force

    # -- phases -------------------------------------------------------------

    def phase_approach(self):
        ee = self.arm.ee_pos
        top = self._bag_top()
        self.arm.move_to(top, self.R_carry)
        if np.linalg.norm(ee - top) < 0.07:
            return self.GRIP
        return self.APPROACH

    def phase_grip(self):
        # Drive the gripper one step toward target force.
        f = self._measured_force()
        self.gripper.update(f)
        if self.gripper.is_settled(f):
            self.arm.set_gain(0.5)
            return self.LIFT
        return self.GRIP

    def phase_lift(self):
        # Keep regulating force during lift to prevent slip.
        self.gripper.update(self._measured_force())
        ee = self.arm.ee_pos
        target = np.array([ee[0], ee[1], self.lift_z])
        self.arm.move_to(target, self.R_carry)
        if ee[2] >= self.lift_z - 0.05:
            return self.MOVE
        return self.LIFT

    def phase_move(self):
        self.gripper.update(self._measured_force())
        ee = self.arm.ee_pos
        xy = self._table_xy()
        target = np.array([xy[0], xy[1], self.lift_z])
        self.arm.move_to(target, self.R_carry)
        if np.linalg.norm(ee[:2] - xy) < 0.08:
            return self.LOWER
        return self.MOVE

    def phase_lower(self):
        self.gripper.update(self._measured_force())
        ee = self.arm.ee_pos
        xy = self._table_xy()
        table_top = self._table_top_z()
        bag_bot = self.data.flexvert_xpos[:, 2].min()
        target_z = (table_top + 0.02) - (bag_bot - ee[2])
        target = np.array([xy[0], xy[1], target_z])
        self.arm.move_to(target, self.R_carry)
        if np.linalg.norm(ee - target) < 0.05:
            return self.RELEASE
        return self.LOWER

    def phase_release(self):
        if self.gripper.step_open():
            return self.RETREAT
        return self.RELEASE

    def phase_retreat(self):
        self.gripper.ctrl = self.gripper.open_val
        xy = self._table_xy()
        target = np.array([xy[0], xy[1], self.lift_z])
        self.arm.move_to(target, self.R_carry)
        return self.RETREAT

    _DISPATCH = {
        APPROACH: phase_approach,
        GRIP: phase_grip,
        LIFT: phase_lift,
        MOVE: phase_move,
        LOWER: phase_lower,
        RELEASE: phase_release,
        RETREAT: phase_retreat,
    }

    def step(self):
        self.phase = self._DISPATCH[self.phase](self)
        return self.phase


# ---------------------------------------------------------------------------
# CLI / main
# ---------------------------------------------------------------------------

@dataclass
class RunConfig:
    mode: str = "force"            # 'force' or 'crush'
    target_force: float = 4.0
    max_steps: int = 5000
    headless: bool = False
    randomize: bool = False
    log_dir: str = "./logs"
    run_id: Optional[str] = None
    target_xyz: Optional[np.ndarray] = None
    crush_volume_loss: float = 0.20
    crush_local_strain: float = 0.40
    crush_strain_energy: float = 1.5
    seed: int = 0


def build_gripper(cfg: RunConfig, physics_dt: float):
    if cfg.mode == "crush":
        return FixedPositionGripController(physics_dt=physics_dt)
    if cfg.mode == "force":
        params = ForceGripParams(
            target_force=cfg.target_force,
            physics_dt=physics_dt,
        )
        return AdaptiveForceGripController(params)
    raise ValueError(f"Unknown mode: {cfg.mode}")


def parse_args() -> RunConfig:
    p = argparse.ArgumentParser(
        description="Run a single pick-and-place episode with deformable-object metrics.",
    )
    p.add_argument("--mode", choices=["force", "crush"], default="force",
                   help="Gripper controller: force-feedback (new) or position-only (baseline).")
    p.add_argument("--target-force", type=float, default=4.0,
                   help="Target contact force in Newtons (force mode only).")
    p.add_argument("--max-steps", type=int, default=5000,
                   help="Maximum number of physics steps before forced termination.")
    p.add_argument("--headless", action="store_true",
                   help="Run without the interactive viewer (faster).")
    p.add_argument("--randomize", action="store_true",
                   help="Apply domain randomization to physics, visuals, and pose on reset.")
    p.add_argument("--log-dir", type=str, default="./logs",
                   help="Directory for CSV/JSON logs.")
    p.add_argument("--run-id", type=str, default=None,
                   help="Run identifier; defaults to mode_force_<timestamp>.")
    p.add_argument("--seed", type=int, default=0,
                   help="Seed for randomization.")
    p.add_argument("--target-x", type=float, default=0.5)
    p.add_argument("--target-y", type=float, default=0.5)
    p.add_argument("--target-z", type=float, default=0.50)

    a = p.parse_args()
    cfg = RunConfig(
        mode=a.mode,
        target_force=a.target_force,
        max_steps=a.max_steps,
        headless=a.headless,
        randomize=a.randomize,
        log_dir=a.log_dir,
        run_id=a.run_id,
        target_xyz=np.array([a.target_x, a.target_y, a.target_z]),
        seed=a.seed,
    )
    if cfg.run_id is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        force_tag = f"f{cfg.target_force:.1f}" if cfg.mode == "force" else "crush"
        dr_tag = "_dr" if cfg.randomize else ""
        cfg.run_id = f"{cfg.mode}_{force_tag}{dr_tag}_{ts}"
    return cfg


def run_episode(cfg: RunConfig) -> None:
    print(f"[run] {cfg.run_id}  mode={cfg.mode}  target_force={cfg.target_force}")

    model = mujoco.MjModel.from_xml_path(_XML)
    data = mujoco.MjData(model)
    configuration = mink.Configuration(model)

    # Components
    arm = ArmIKController(model, data, configuration, "attachment_site")
    gripper = build_gripper(cfg, model.opt.timestep)
    force_sensor = GripForceSensor(
        model, flex_name="pack",
        left_pad_geom="left_finger_pad",
        right_pad_geom="right_finger_pad",
        left_touch_sensor="left_pad_touch",
        right_touch_sensor="right_pad_touch",
    )
    compression = CompressionMonitor(
        model, "pack",
        thresholds=CompressionThresholds(
            crush_volume_loss=cfg.crush_volume_loss,
            crush_local_strain=cfg.crush_local_strain,
            crush_strain_energy=cfg.crush_strain_energy,
        ),
    )
    success_cfg = SuccessConfig(
        target_xyz=cfg.target_xyz if cfg.target_xyz is not None
        else np.array([0.5, 0.5, 0.50]),
    )
    success = SuccessChecker(compression, force_sensor, success_cfg)

    # Optional domain randomization
    randomizer: Optional[DomainRandomizer] = None
    if cfg.randomize:
        randomizer = DomainRandomizer(model, "pack", seed=cfg.seed)

    # Logger
    logger = MetricsLogger(
        run_id=cfg.run_id,
        out_dir=cfg.log_dir,
        object_class="chips",
        target_force_setpoint=(cfg.target_force if cfg.mode == "force" else None),
    )

    task = PickAndPlaceTask(arm, gripper, force_sensor, model, data, "table_top")

    # Reset to keyframe and (optionally) randomize
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    if randomizer is not None:
        randomizer.randomize(data)
    mujoco.mj_forward(model, data)
    configuration.update_from_keyframe("home")
    compression.reset(data)
    success.reset()

    print("[init]", compression.describe())

    weights = RewardWeights()

    def loop_one_step(step_idx: int) -> bool:
        """Returns True if the episode should terminate."""
        # 1) Run state machine
        phase = task.step()

        # 2) Apply controls
        data.ctrl[7] = gripper.ctrl

        # 3) Step physics
        mujoco.mj_step(model, data)

        # 4) Read metrics
        metrics = compression.step(data)
        force_report = force_sensor.measure(data)
        report = success.update(data, metrics)

        # 5) Compute reward (for diagnostics; not driving anything yet)
        reward, done, breakdown = compute_reward(
            object_xyz=report.object_xyz,
            target_xyz=success_cfg.target_xyz,
            contact_force=force_report.total_force,
            compression=metrics,
            success=report,
            weights=weights,
        )

        # 6) Log
        logger.log_step(
            step=step_idx,
            sim_time=float(data.time),
            phase=phase,
            success_report=report,
            compression=metrics,
            contact_force=force_report.total_force,
            ctrl_setpoint=float(data.ctrl[7]),
            reward=reward,
            reward_breakdown=breakdown,
        )

        # 7) Print one-line status periodically
        if step_idx % 200 == 0:
            print(
                f"  step={step_idx:5d}  phase={phase:<8s}  "
                f"F={force_report.total_force:5.2f}N  "
                f"strain={metrics['max_local_strain']:.3f}  "
                f"vloss={metrics['volume_loss']:.3f}  "
                f"crushed={int(metrics['is_crushed'])}  "
                f"reward={reward:+.2f}"
            )

        # Early termination: damage detected, or success.
        if metrics["is_crushed"]:
            print(f"[term] step {step_idx}: object crushed (volume_loss="
                  f"{metrics['volume_loss']:.3f}, max_strain="
                  f"{metrics['max_local_strain']:.3f})")
            return True
        if report.success:
            print(f"[term] step {step_idx}: SUCCESS")
            return True
        return False

    # ---- main loop ---------------------------------------------------------
    if cfg.headless:
        for step_idx in range(cfg.max_steps):
            if loop_one_step(step_idx):
                break
        else:
            print(f"[term] reached max_steps={cfg.max_steps}")
    else:
        with mujoco.viewer.launch_passive(
            model=model, data=data, show_left_ui=True, show_right_ui=False
        ) as viewer:
            mujoco.mjv_defaultFreeCamera(model, viewer.cam)
            step_idx = 0
            while viewer.is_running() and step_idx < cfg.max_steps:
                if loop_one_step(step_idx):
                    break
                viewer.sync()
                time.sleep(SLEEP_DT)
                step_idx += 1

    # ---- summary -----------------------------------------------------------
    summary = logger.close()
    print("\n[summary]")
    print(f"  success         = {summary.success}")
    print(f"  reached / intact / lifted / held = "
          f"{int(summary.reached)} / {int(summary.intact)} / "
          f"{int(summary.lifted)} / {int(summary.held)}")
    print(f"  peak force      = {summary.peak_force:.2f} N")
    print(f"  peak vol loss   = {summary.peak_volume_loss:.3f}")
    print(f"  peak strain     = {summary.peak_local_strain:.3f}")
    print(f"  total reward    = {summary.total_reward:.2f}")
    print(f"  log dir         = {cfg.log_dir}")
    print(f"  CSV             = {os.path.join(cfg.log_dir, cfg.run_id + '.csv')}")
    print(f"  JSON            = {os.path.join(cfg.log_dir, cfg.run_id + '.json')}")


def main():
    cfg = parse_args()
    run_episode(cfg)


if __name__ == "__main__":
    main()
