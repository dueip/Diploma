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

from assets_catalog import get_asset, list_assets
from compression_monitor import CompressionMonitor, CompressionThresholds
from domain_randomizer import DomainRandomizer, RandomizationConfig
from experiment_config import ExperimentConfig, get_preset
from extended_metrics import (
    JerkMonitor, RecoveryMonitor, SlipMonitor, WorkMonitor,
)
from force_grip_controller import (
    AdaptiveForceGripController,
    FixedPositionGripController,
    ForceGripParams,
    GRIP_OPEN,
)
from force_sensing import GripForceSensor
from grasp_planner import PCAGraspPlanner
from grasp_reward import RewardWeights, compute_reward
from metrics_logger import MetricsLogger
from scene_builder import build_scene_xml
from success_checker import SuccessChecker, SuccessConfig

# Path to the model XML used when no --asset / --config is supplied.
# Kept for backwards compatibility with the original direct-XML invocation.
_REPO_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
_XML_DEFAULT = os.path.join(
    _REPO_ROOT, "mink", "examples", "franka_emika_panda", "chipsmodel.xml"
)

SLEEP_DT = 0.000001
IK_DT = 0.01
APPROACH_STEPS = 300
LIFT_Z = 0.54
MOVE_GAIN = 0.055
MOVE_GAIN_NEAR_TARGET = 0.04
MOVE_STEP_XY = 0.014
MOVE_FORCE_FLOOR_RATIO = 0.78
MOVE_FORCE_RELAX_RATIO = 0.92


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
    Phase order:
        APPROACH → DESCEND → GRIP → LIFT → MOVE → LOWER → RELEASE → RETREAT

    Compared to the original (which went APPROACH → GRIP directly), a
    dedicated DESCEND phase was added between hovering and closing the
    fingers.  This is essential for objects that lie flat on the table:
    if the EE flies straight to the grasp height with the fingers open,
    the pads can hit the table top or push down through the object's
    upper face before the gripper has a chance to close laterally.
    Splitting hover from descend lets the EE come down slowly and
    settle on the side of the object instead.

    The GRIP phase delegates to the gripper controller (force or position
    based) and exits when the controller reports it is settled.
    """

    APPROACH = "approach"
    DESCEND = "descend"
    GRIP = "grip"
    LIFT = "lift"
    MOVE = "move"
    LOWER = "lower"
    RELEASE = "release"
    RETREAT = "retreat"

    def __init__(self, arm: ArmIKController, gripper, force_sensor: GripForceSensor,
                 model, data, table_geom_name="table_top", lift_z=LIFT_Z,
                 planner=None, grasp_z_offset=None):
        self.arm = arm
        self.gripper = gripper
        self.force_sensor = force_sensor
        self.model = model
        self.data = data
        self.table_id = model.geom(table_geom_name).id
        self.lift_z = lift_z
        self.phase = self.APPROACH
        self.planner = planner
        self.grasp_z_offset = grasp_z_offset

        # Default carry orientation; updated by the planner in phase_approach.
        self.R_carry = (mink.SO3.from_y_radians(np.pi)
                        @ mink.SO3.from_z_radians(np.pi / 2))
        # Target positions for the two-stage approach.  Both are populated
        # by _ensure_plan() the first time we enter APPROACH.
        self.hover_target = None      # high-altitude pre-grasp pose
        self.grasp_target = None      # actual grasp height
        self._planned_pose = None     # full GraspPose for logging
        # Backwards-compat alias used by older code paths
        self.planned_target = None

        # Simple iteration limit on DESCEND so we don't get stuck if the
        # IK can't reach (e.g. table collision).
        self._descend_steps = 0
        self._descend_max_steps = 800
        self._grasp_force_target = None
        self._lift_regrip_ticks = 0
        self._retreat_xy = None

    # -- helpers ------------------------------------------------------------

    def _bag_top(self):
        verts = self.data.flexvert_xpos
        return verts[verts[:, 2].argmax()].copy()

    def _flex_vertices(self):
        # Read all flex vertices for this scene's single flex.
        return self.data.flexvert_xpos.copy()

    def _object_centroid(self):
        return self._flex_vertices().mean(axis=0)

    def _ensure_plan(self):
        """Lazy: plan the grasp the first time we enter APPROACH."""
        if self.hover_target is not None:
            return
        if self.planner is not None:
            verts = self._flex_vertices()
            pose = self.planner.plan(verts)
            self.grasp_target = np.asarray(pose.position).copy()
            # GraspPose.hover_position is set by __post_init__ even for legacy
            # callers, so this is always safe.
            self.hover_target = np.asarray(pose.hover_position).copy()
            self.R_carry = pose.rotation
            self._planned_pose = pose
            self.planned_target = self.grasp_target  # backwards-compat
            obj_h = getattr(pose, "object_height", 0.05)
            print(f"[plan] yaw={np.degrees(pose.yaw):+.1f}°  "
                  f"width={pose.width_estimate*1000:.1f}mm  "
                  f"obj_h={obj_h*1000:.1f}mm  "
                  f"hover_z={self.hover_target[2]:.3f}m  "
                  f"grasp_z={self.grasp_target[2]:.3f}m  "
                  f"confidence={pose.confidence:.2f}")
        else:
            # Legacy: top-vertex approach with auto-yaw.
            verts = self._flex_vertices()
            # Bounding-box centre in XY: robust to uneven vertex density.
            verts_min = verts.min(axis=0)
            verts_max = verts.max(axis=0)
            center_xy = (verts_min[:2] + verts_max[:2]) / 2.0
            obj_top_z = float(verts_max[2])
            centroid = verts.mean(axis=0)
            # For a flat bag, centroid+15mm is a top pinch. Grip slightly
            # below the centroid so the pads support the object instead of
            # sliding over its upper face during transport.
            z_offset = (
                float(self.grasp_z_offset)
                if self.grasp_z_offset is not None else -0.010
            )
            grasp_z = float(centroid[2]) + z_offset

            # Compute the yaw that aligns the fingers with the bag's short
            # horizontal axis — same logic as PCAGraspPlanner.  The fixed
            # R_carry (π/2 yaw) was correct for the upright bag but is
            # wrong when the bag lies flat at a different rotation.
            try:
                centered = verts - verts.mean(axis=0)
                _, _, vh = np.linalg.svd(centered, full_matrices=False)
                yaw = np.pi / 2  # fallback
                for axis in [vh[2], vh[1], vh[0]]:  # short → long
                    xy = np.array([axis[0], axis[1], 0.0])
                    n = float(np.linalg.norm(xy))
                    if n >= 0.3:
                        yaw = float(np.arctan2(xy[1] / n, xy[0] / n))
                        break
            except Exception:
                yaw = np.pi / 2
            self.R_carry = (mink.SO3.from_y_radians(np.pi)
                            @ mink.SO3.from_z_radians(yaw + np.pi / 2.0))

            self.grasp_target = np.array([center_xy[0], center_xy[1], grasp_z])
            self.hover_target = np.array([center_xy[0], center_xy[1], obj_top_z + 0.08])
            self.planned_target = self.grasp_target.copy()
            print(f"[plan] legacy grasp_z_offset={z_offset:+.3f}m  "
                  f"centroid_z={centroid[2]:.3f}m  grasp_z={grasp_z:.3f}m")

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
        """Fly the gripper to the high hover point above the object.

        Gripper is open and stationary in width; we just move XYZ.
        """
        self._ensure_plan()
        ee = self.arm.ee_pos
        target = self.hover_target
        self.arm.move_to(target, self.R_carry)
        if np.linalg.norm(ee - target) < 0.04:
            self._descend_steps = 0
            return self.DESCEND
        return self.APPROACH

    # Steps to hold position at the start of DESCEND before moving or
    # checking force.  Lets approach-phase oscillations die out so the
    # force gate doesn't fire on vibration artefacts.
    _DESCEND_SETTLE = 80   # 80 × 0.002 s = 0.16 s

    def phase_descend(self):
        """Slowly lower the (still-open) gripper to the grasp height.

        We move only along Z, using the current XY of the EE so any small
        drift from APPROACH gets preserved.  Gripper stays open during
        this phase — actual closure begins in GRIP.

        The descent stops as soon as the finger pads register contact
        (measured force > 0.3 N).  This self-calibrates the grasp height
        to wherever the object surface actually is, which is essential for
        flat objects where the planned grasp_z may sit slightly inside the
        object's height range.

        If we time out without converging, fall through to GRIP anyway:
        it is better to start closing slightly above the optimal height
        than to stall here forever.
        """
        self._descend_steps += 1

        # Settle window: hold hover position and ignore force so that any
        # residual arm velocity from APPROACH has time to dissipate.
        if self._descend_steps <= self._DESCEND_SETTLE:
            ee = self.arm.ee_pos
            self.arm.move_to(np.array([ee[0], ee[1], ee[2]]), self.R_carry)
            return self.DESCEND

        # Early-exit: pads touched something — grip from right here.
        if self._measured_force() > 0.3:
            return self.GRIP

        ee = self.arm.ee_pos
        # Hold XY at the planned grasp XY, drive Z down to grasp_z.
        target = np.array([self.grasp_target[0],
                           self.grasp_target[1],
                           self.grasp_target[2]])
        self.arm.move_to(target, self.R_carry)
        z_err = abs(ee[2] - self.grasp_target[2])
        if z_err < 0.005 or self._descend_steps >= self._descend_max_steps:
            return self.GRIP
        return self.DESCEND

    def phase_grip(self):
        # Drive the gripper one step toward target force.
        f = self._measured_force()
        self.gripper.update(f)
        target_force = float(getattr(getattr(self.gripper, "p", None), "target_force", 0.0))
        tolerance = float(getattr(getattr(self.gripper, "p", None), "force_tolerance", 1.5))
        raw_force_ready = target_force > 0.0 and f >= max(0.0, target_force - tolerance)
        raw_force_overshoot = target_force > 0.0 and f >= target_force + 2.0 * tolerance
        if raw_force_ready or self.gripper.is_settled(f):
            # Do not wait on the smoothed settle counter once the real measured
            # force is already in-band. Waiting here pins the bag against the
            # table and accumulates local strain before lift begins.
            self.arm.set_gain(0.15)  # slow lift to reduce inertial crush
            if hasattr(self.gripper, "p"):
                self._grasp_force_target = float(self.gripper.p.target_force)
            if raw_force_overshoot:
                self.gripper.step_open()
            return self.LIFT
        return self.GRIP

    def phase_lift(self):
        # Keep regulating force during lift to prevent slip.
        measured_force = self._measured_force()
        self.gripper.update(measured_force)
        ee = self.arm.ee_pos
        if self._grasp_force_target is not None and ee[2] > self.lift_z - 0.10:
            force_floor = self._grasp_force_target * MOVE_FORCE_FLOOR_RATIO
            if measured_force < force_floor and self._lift_regrip_ticks < 120:
                self._lift_regrip_ticks += 1
                if hasattr(self.gripper, "p"):
                    self.gripper.p.target_force = self._grasp_force_target
                self.arm.set_gain(0.02)
                self.arm.move_to(ee, self.R_carry)
                return self.LIFT
            if measured_force >= force_floor:
                self._lift_regrip_ticks = 0
        # Use fixed grasp XY — tracking current ee[0]/ee[1] amplifies the
        # natural X-drift that occurs as the arm extends upward, causing
        # oscillation that spikes local strain and crushes the bag.
        target = np.array([self.grasp_target[0], self.grasp_target[1], self.lift_z])
        # Pre-decelerate over the last 12 cm so MOVE starts without a vertical
        # impulse, but do not spend hundreds of steps hanging at high strain.
        if ee[2] >= self.lift_z - 0.12 and self.arm.task.gain > 0.035:
            self.arm.set_gain(0.03)
        self.arm.move_to(target, self.R_carry)
        if ee[2] >= self.lift_z - 0.02:
            return self.MOVE
        return self.LIFT

    def phase_move(self):
        # Transport is object-centric: command small nudges in the direction
        # the bag centroid still needs to move. An absolute EE target at the
        # table centre made the arm sweep through a bad path and crushed the
        # bag while the object was still far from the cylinder centre.
        if self.arm.task.gain > MOVE_GAIN + 0.01 or self.arm.task.gain < MOVE_GAIN - 0.01:
            self.arm.set_gain(MOVE_GAIN)
        if hasattr(self.gripper, "p") and self._grasp_force_target is not None:
            self.gripper.p.target_force = max(
                self._grasp_force_target * MOVE_FORCE_RELAX_RATIO,
                self._grasp_force_target - 4.0,
            )
        measured_force = self._measured_force()
        self.gripper.update(measured_force)
        ee = self.arm.ee_pos
        xy = self._table_xy()
        obj = self._object_centroid()
        err = xy - obj[:2]
        dist = float(np.linalg.norm(err))
        if dist < 0.04:
            self.arm.set_gain(MOVE_GAIN_NEAR_TARGET)
            if hasattr(self.gripper, "p") and self._grasp_force_target is not None:
                self.gripper.p.target_force = self._grasp_force_target
            return self.LOWER
        if self._grasp_force_target is not None:
            force_floor = self._grasp_force_target * MOVE_FORCE_FLOOR_RATIO
            if measured_force < force_floor:
                if hasattr(self.gripper, "p"):
                    self.gripper.p.target_force = self._grasp_force_target
                self.arm.move_to(np.array([ee[0], ee[1], self.lift_z]), self.R_carry)
                return self.MOVE
        direction = err / max(dist, 1e-9)
        step_xy = min(MOVE_STEP_XY, 0.25 * dist)
        target_xy = ee[:2] + direction * step_xy
        target = np.array([target_xy[0], target_xy[1], self.lift_z])
        self.arm.move_to(target, self.R_carry)
        return self.MOVE

    def phase_lower(self):
        if self.arm.task.gain > MOVE_GAIN_NEAR_TARGET + 0.01:
            self.arm.set_gain(MOVE_GAIN_NEAR_TARGET)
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
            self._retreat_xy = self.arm.ee_pos[:2].copy()
            return self.RETREAT
        return self.RELEASE

    def phase_retreat(self):
        self.gripper.ctrl = self.gripper.open_val
        ee = self.arm.ee_pos
        xy = self._retreat_xy if self._retreat_xy is not None else ee[:2]
        target = np.array([xy[0], xy[1], self.lift_z])
        self.arm.move_to(target, self.R_carry)
        return self.RETREAT

    _DISPATCH = {
        APPROACH: phase_approach,
        DESCEND: phase_descend,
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

def build_gripper(cfg: ExperimentConfig, physics_dt: float):
    if cfg.controller == "crush":
        return FixedPositionGripController(physics_dt=physics_dt)
    if cfg.controller == "force":
        if cfg.target_force > 55.0:
            print(f"[warn] target_force={cfg.target_force:.1f}N is unsafe for "
                  "the chips scripted placement controller; clamping to 55N.")
            cfg.target_force = 55.0
        params = ForceGripParams(
            target_force=cfg.target_force,
            physics_dt=physics_dt,
            force_smooth_alpha=0.35,
            close_speed=0.12,
            initial_pre_close_speed=0.18,
        )
        return AdaptiveForceGripController(params)
    if cfg.controller == "rl":
        # RL controller is loaded by the caller; here we just return the
        # adaptive force-controlled gripper as a fallback for the gripper
        # state machine. The RL policy will set arm targets directly.
        params = ForceGripParams(target_force=cfg.target_force, physics_dt=physics_dt)
        return AdaptiveForceGripController(params)
    raise ValueError(f"Unknown controller: {cfg.controller}")


def parse_args() -> ExperimentConfig:
    p = argparse.ArgumentParser(
        description="Run a single pick-and-place episode with deformable-object metrics.",
    )
    # --- top-level: pick a config or build one ---
    p.add_argument("--config", type=str, default=None,
                   help="Path to a YAML/JSON ExperimentConfig file. "
                        "If given, all other CLI args override it.")
    p.add_argument("--preset", type=str, default=None,
                   help="Name of a built-in preset (run with --list-presets to see).")
    p.add_argument("--list-presets", action="store_true",
                   help="List available presets and exit.")
    p.add_argument("--list-assets", action="store_true",
                   help="List available deformable assets and exit.")

    # --- direct overrides (apply on top of config/preset) ---
    p.add_argument("--asset", type=str, default=None,
                   help="Asset key (run with --list-assets).")
    p.add_argument("--controller", choices=["force", "crush", "rl"], default=None,
                   help="Controller type.")
    p.add_argument("--sensor-mode", choices=["touch", "contact", "auto"], default=None,
                   help="Force sensing modality: 'touch' uses <touch> sensors, "
                        "'contact' aggregates mj_contactForce; 'auto' picks "
                        "based on availability.")
    p.add_argument("--grasp-planner", choices=["pca", "antipodal", "top"], default=None,
                   help="Grasp pose selection: 'pca' uses principal-component "
                        "analysis of object geometry; 'antipodal' samples "
                        "antipodal contact pairs (Nguyen 1988, Ferrari-Canny "
                        "scoring); 'top' (legacy) grabs the highest vertex "
                        "with a fixed orientation.")
    p.add_argument("--target-force", type=float, default=None)
    p.add_argument("--max-steps", type=int, default=None)
    p.add_argument("--headless", action="store_true", default=None)
    p.add_argument("--randomize", action="store_true", default=None)
    p.add_argument("--log-dir", type=str, default=None)
    p.add_argument("--run-id", type=str, default=None)
    p.add_argument("--seed", type=int, default=None)
    p.add_argument("--target-x", type=float, default=None)
    p.add_argument("--target-y", type=float, default=None)
    p.add_argument("--target-z", type=float, default=None)
    p.add_argument("--grasp-z-offset", type=float, default=None,
                   help="Override gripper height relative to object centroid "
                        "during scripted grasp; negative grips lower.")

    a = p.parse_args()

    if a.list_presets:
        from experiment_config import list_presets
        for cfg in list_presets():
            print(f"  {cfg.name:<24}  {cfg.notes}")
        raise SystemExit(0)

    if a.list_assets:
        from assets_catalog import assets_summary
        print(assets_summary())
        raise SystemExit(0)

    # Start from config / preset / default
    if a.config:
        cfg = ExperimentConfig.load(a.config)
    elif a.preset:
        cfg = get_preset(a.preset)
    else:
        cfg = get_preset("default")

    # Apply overrides
    if a.asset is not None:
        cfg.asset_key = a.asset
    if a.controller is not None:
        cfg.controller = a.controller
    if a.sensor_mode is not None:
        cfg.sensor_mode = a.sensor_mode
    if a.grasp_planner is not None:
        cfg.grasp_planner = a.grasp_planner
    if a.target_force is not None:
        cfg.target_force = a.target_force
    if a.max_steps is not None:
        cfg.max_steps = a.max_steps
    if a.headless:
        cfg.headless = True
    if a.randomize:
        cfg.randomize = True
    if a.log_dir is not None:
        cfg.log_dir = a.log_dir
    if a.run_id is not None:
        cfg.run_id = a.run_id
    if a.seed is not None:
        cfg.seed = a.seed
    if a.target_x is not None:
        cfg.target_xyz[0] = a.target_x
    if a.target_y is not None:
        cfg.target_xyz[1] = a.target_y
    if a.target_z is not None:
        cfg.target_xyz[2] = a.target_z
    if a.grasp_z_offset is not None:
        cfg.grasp_z_offset = a.grasp_z_offset

    if cfg.run_id is None:
        ts = time.strftime("%Y%m%d_%H%M%S")
        force_tag = (f"f{cfg.target_force:.1f}"
                     if cfg.controller == "force" else cfg.controller)
        dr_tag = "_dr" if cfg.randomize else ""
        cfg.run_id = f"{cfg.asset_key}_{force_tag}{dr_tag}_{ts}"
    return cfg


# ---------------------------------------------------------------------------
# Run a single episode
# ---------------------------------------------------------------------------

def run_episode(cfg: ExperimentConfig, on_step=None) -> None:
    """Run one full pick-and-place episode and write logs.

    Parameters
    ----------
    cfg :
        Fully-populated ExperimentConfig.
    on_step :
        Optional callable invoked once per physics step with a dict of live
        metrics.  Used by the GUI dashboard to update its widgets without
        having to scrape stdout.
    """
    print(f"[run] {cfg.run_id}  asset={cfg.asset_key}  "
          f"controller={cfg.controller}  F*={cfg.target_force}")

    # Resolve the scene XML: either build it from the catalogue, or fall
    # back to the original direct file if the requested asset doesn't have
    # a matching mesh on disk.
    asset = get_asset(cfg.asset_key)
    try:
        scene_name = f"{cfg.run_id or cfg.asset_key}.xml"
        xml_path = build_scene_xml(
            asset,
            output_dir=os.path.join(os.path.dirname(__file__), "generated_scenes"),
            overrides=cfg.asset_overrides,
            filename=scene_name,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[warn] scene_builder failed ({exc}); falling back to {_XML_DEFAULT}")
        xml_path = _XML_DEFAULT

    model = mujoco.MjModel.from_xml_path(xml_path)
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
        mode=cfg.sensor_mode,
    )
    thresholds = CompressionThresholds(
        crush_volume_loss=(cfg.crush_volume_loss_override
                           if cfg.crush_volume_loss_override is not None
                           else asset.crush_volume_loss),
        crush_local_strain=(cfg.crush_local_strain_override
                            if cfg.crush_local_strain_override is not None
                            else asset.crush_local_strain),
        crush_strain_energy=(cfg.crush_strain_energy_override
                             if cfg.crush_strain_energy_override is not None
                             else asset.crush_strain_energy),
    )
    compression = CompressionMonitor(model, "pack", thresholds=thresholds)

    mujoco.mj_forward(model, data)
    table_top_id = model.geom("table_top").id
    table_top_z = float(
        data.geom_xpos[table_top_id][2] + model.geom_size[table_top_id][2]
    )
    success_cfg = SuccessConfig(
        target_xyz=np.asarray(cfg.target_xyz, dtype=np.float64),
        target_radius=cfg.target_radius,
        min_lift_height=cfg.min_lift_height,
        hold_steps=cfg.hold_steps,
        table_top_z=table_top_z,
        placement_height_margin=cfg.placement_height_margin,
        stable_linear_speed=cfg.stable_linear_speed,
        release_force_threshold=cfg.release_force_threshold,
    )
    success = SuccessChecker(compression, force_sensor, success_cfg)

    # Optional domain randomization
    randomizer: Optional[DomainRandomizer] = None
    if cfg.randomize:
        randomizer = DomainRandomizer(
            model, "pack",
            cfg=RandomizationConfig(
                randomize_visual=cfg.randomize_visual,
                randomize_physics=cfg.randomize_physics,
                randomize_pose=cfg.randomize_pose,
            ),
            seed=cfg.seed,
        )

    logger = MetricsLogger(
        run_id=cfg.run_id,
        out_dir=cfg.log_dir,
        object_class=cfg.asset_key,
        target_force_setpoint=(cfg.target_force if cfg.controller == "force" else None),
    )

    # Choose grasp planner.  The finger offset above centroid comes from the
    # asset, since it depends on the object's typical thickness and shape.
    if cfg.grasp_planner == "pca":
        planner_obj = PCAGraspPlanner(
            hover_offset_z=cfg.hover_offset_z,
            finger_offset_above_centroid=getattr(
                asset, "finger_offset_above_centroid", 0.015
            ),
        )
    elif cfg.grasp_planner == "antipodal":
        from antipodal_planner import AntipodalGraspPlanner, AntipodalParams
        planner_obj = AntipodalGraspPlanner(
            AntipodalParams(hover_offset_z=cfg.hover_offset_z)
        )
    else:  # 'top' or anything unknown — fall back to legacy argmax-z
        planner_obj = None

    task = PickAndPlaceTask(
        arm, gripper, force_sensor, model, data, "table_top",
        planner=planner_obj,
        grasp_z_offset=cfg.grasp_z_offset,
    )

    # Reset
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    if randomizer is not None:
        randomizer.randomize(data)
    mujoco.mj_forward(model, data)
    configuration.update_from_keyframe("home")
    # Let the bag fall and settle on the table before capturing the rest
    # state.  Without this, reset() snapshots the "floating" initial pose
    # and the monitor starts near the crush threshold before any contact.
    for _ in range(500):
        mujoco.mj_step(model, data)
    compression.reset(data)
    success.reset()

    # Extended metrics
    physics_dt = float(model.opt.timestep)
    slip_mon = SlipMonitor(physics_dt=physics_dt)
    jerk_mon = JerkMonitor(physics_dt=physics_dt)
    work_mon = WorkMonitor(physics_dt=physics_dt)
    recovery_mon = RecoveryMonitor()

    ee_site_id = model.site("attachment_site").id
    init_verts = data.flexvert_xpos[compression.vert_slice].copy()
    obj0 = init_verts.mean(axis=0)
    ee0 = data.site_xpos[ee_site_id].copy()
    slip_mon.reset(obj0, ee0)
    jerk_mon.reset(t0=float(data.time))
    work_mon.reset(obj0, ee0)
    recovery_mon.snapshot_initial(init_verts)

    print("[init]", compression.describe())

    weights = RewardWeights(
        reach_weight=cfg.reach_weight,
        height_bonus=cfg.height_bonus,
        alpha_force=cfg.alpha_force,
        beta_deform=cfg.beta_deform,
        crush_penalty=cfg.crush_penalty,
        success_bonus=cfg.success_bonus,
    )

    def loop_one_step(step_idx: int) -> bool:
        phase = task.step()
        data.ctrl[7] = gripper.ctrl
        mujoco.mj_step(model, data)

        metrics = compression.step(data)
        force_report = force_sensor.measure(data)
        report = success.update(data, metrics)

        # Extended per-step updates
        ee_now = data.site_xpos[ee_site_id].copy()
        obj_now = data.flexvert_xpos[compression.vert_slice].mean(axis=0)
        slip_mon.step(obj_now, ee_now, in_contact=force_report.in_contact)
        jerk_mon.step(ee_now, float(data.time))
        work_mon.step(obj_now, ee_now, contact_force=force_report.total_force)

        reward, done, breakdown = compute_reward(
            object_xyz=report.object_xyz,
            target_xyz=success_cfg.target_xyz,
            contact_force=force_report.total_force,
            compression=metrics,
            success=report,
            weights=weights,
        )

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

        # Live callback (used by the GUI dashboard)
        if on_step is not None:
            try:
                on_step({
                    "step": step_idx,
                    "phase": phase,
                    "force": force_report.total_force,
                    "ctrl": float(data.ctrl[7]),
                    "compression": metrics,
                    "success": report,
                    "reward": reward,
                })
            except Exception as exc:  # noqa: BLE001
                print(f"[on_step] callback error: {exc}")

        if step_idx % 10 == 0:
            ee = data.site_xpos[ee_site_id]
            target_xy = np.asarray(cfg.target_xyz, dtype=np.float64)[:2]
            obj_dxy = float(np.linalg.norm(report.object_xyz[:2] - target_xy))
            ee_dxy = float(np.linalg.norm(ee[:2] - target_xy))
            print(
                f"  step={step_idx:5d}  phase={phase:<8s}  "
                f"F={force_report.total_force:5.2f}N  "
                f"strain={metrics['max_local_strain']:.3f}  "
                f"vloss={metrics['volume_loss']:.3f}  "
                f"crushed={int(metrics['is_crushed'])}  "
                f"ee=({ee[0]:.3f},{ee[1]:.3f},{ee[2]:.3f})  "
                f"obj=({report.object_xyz[0]:.3f},{report.object_xyz[1]:.3f},{report.object_xyz[2]:.3f})  "
                f"dxy(obj/ee)={obj_dxy:.3f}/{ee_dxy:.3f}  "
                f"gain={task.arm.task.gain:.3f}  "
                f"reward={reward:+.2f}"
            )

        if metrics["is_crushed"]:
            print(f"[term] step {step_idx}: object crushed")
            return True
        if report.success:
            print(f"[term] step {step_idx}: SUCCESS")
            return True
        return False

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

    # Snapshot the object shape just before release & after settling, for
    # the recovery-ratio metric.  We do a brief settling phase with the
    # gripper open to let the object find its rest pose.
    recovery_mon.snapshot_at_release(
        data.flexvert_xpos[compression.vert_slice].copy()
    )
    # Open gripper and let physics relax.
    data.ctrl[7] = gripper.open_val
    for _ in range(200):
        mujoco.mj_step(model, data)
    recovery_mon.snapshot_after_settle(
        data.flexvert_xpos[compression.vert_slice].copy()
    )

    # Finalise extended metrics
    slip_finals = slip_mon.finalize()
    jerk_finals = jerk_mon.finalize()
    work_finals = work_mon.finalize()
    rec_finals = recovery_mon.finalize()

    summary = logger.close()
    # Stash extended metrics into the JSON summary file by re-writing it.
    import json as _json
    json_path = os.path.join(cfg.log_dir, cfg.run_id + ".json")
    try:
        with open(json_path, "r", encoding="utf-8") as fh:
            base = _json.load(fh)
        base.update({
            **slip_finals,
            **jerk_finals,
            **work_finals,
            **rec_finals,
        })
        with open(json_path, "w", encoding="utf-8") as fh:
            _json.dump(base, fh, indent=2)
    except Exception:
        pass

    print("\n[summary]")
    print(f"  success         = {summary.success}")
    print(f"  reached / intact / lifted / held = "
          f"{int(summary.reached)} / {int(summary.intact)} / "
          f"{int(summary.lifted)} / {int(summary.held)}")
    print(f"  placed / released / stable = "
          f"{int(summary.placed)} / {int(summary.released)} / "
          f"{int(summary.stable)}")
    print(f"  peak force      = {summary.peak_force:.2f} N")
    print(f"  peak vol loss   = {summary.peak_volume_loss:.3f}")
    print(f"  peak strain     = {summary.peak_local_strain:.3f}")
    print(f"  total reward    = {summary.total_reward:.2f}")
    print()
    print(f"  [extended]")
    print(f"  slip events     = {slip_finals['slip_events']}  "
          f"(d={slip_finals['total_slip_distance_m']*1000:.2f} mm)")
    print(f"  mean jerk       = {jerk_finals['mean_jerk_m_per_s3']:.2e} m/s³  "
          f"(twj={jerk_finals['time_weighted_jerk']:.4f})")
    print(f"  grasp work      = {work_finals['grasp_work_J']*1000:.3f} mJ")
    print(f"  recovery ratio  = {rec_finals['recovery_ratio']:.3f}  "
          f"(perm={rec_finals['permanent_deformation_ratio']:.3f})")
    print(f"  CSV             = {os.path.join(cfg.log_dir, cfg.run_id + '.csv')}")
    print(f"  JSON            = {json_path}")


def main():
    cfg = parse_args()
    run_episode(cfg)


if __name__ == "__main__":
    main()
