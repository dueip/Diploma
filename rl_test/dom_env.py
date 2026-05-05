"""
dom_env.py
==========

Gymnasium environment for deformable-object pick-and-place.

The environment wraps the existing scene (built from `scene_builder` for
any catalogued asset), the IK arm controller, the adaptive force gripper,
the compression monitor, the success checker, and the reward function.
The agent learns at the *Cartesian + force* level of abstraction:

    action[0:3]  = Δposition of the end-effector (m) per env-step
    action[3]    = target grip force (N), denormalised from [-1, 1]

Lower-level details (IK, gripper closure dynamics, contact tracking) are
kept inside the env, just as DefGraspSim [Huang et al., 2022] and the
SoftGym benchmark [Lin et al., 2020] keep their primitives outside the
learnable policy.

Episode flow
------------
The episode is split into two phases by an internal mode flag:

* ``approach`` — the IK controller flies the gripper to a hover point
  above the object using a fixed scripted trajectory.  No RL action is
  applied yet.  Once the EE is within `approach_threshold` of the hover
  point, the env transitions to ``grasp``.

* ``grasp`` — every env-step the policy emits an action; the env applies
  the EE delta and the grip force, runs ``physics_substeps`` MuJoCo
  steps, computes reward, and checks termination.

This split is the standard "skill chaining" technique used in deformable
manipulation literature — the policy focuses on the genuinely deformable-
specific subskill (modulating force during grasp + lift) rather than
relearning IK from scratch.

Observation
-----------
A flat ``Box`` of length 38 by default (see ``_build_observation``):

    [0:7]    arm joint positions (qpos[:7])
    [7:14]   arm joint velocities (qvel[:7])
    [14:17]  end-effector position
    [17:20]  end-effector linear velocity
    [20:23]  object centroid position
    [23:26]  object centroid velocity
    [26:30]  force sensor: total, left, right, imbalance  (modality-dependent)
    [30:31]  current grip-control setpoint
    [31:34]  target xyz
    [34:35]  distance from EE to object
    [35:38]  distance vector from object to target

Action
------
A flat ``Box(low=-1, high=1, shape=(4,))``:

    action[0:3]  EE delta in robot frame, scaled by max_ee_step (m)
    action[3]    target grip force, scaled to [force_min, force_max] (N)

Termination
-----------
``terminated = True`` when the object is crushed or the success criterion
fires.  ``truncated = True`` when ``max_steps`` is reached.
"""

from __future__ import annotations

from dataclasses import dataclass, field
import os
from typing import Any, Dict, List, Optional, Tuple

import numpy as np

import gymnasium as gym
from gymnasium import spaces

import mujoco
import mink

from assets_catalog import DeformableAsset, get_asset
from compression_monitor import CompressionMonitor, CompressionThresholds
from domain_randomizer import DomainRandomizer, RandomizationConfig
from experiment_config import ExperimentConfig
from extended_metrics import (
    JerkMonitor, RecoveryMonitor, SlipMonitor, WorkMonitor,
)
from force_grip_controller import (
    AdaptiveForceGripController,
    ForceGripParams,
    GRIP_OPEN,
)
from force_sensing import GripForceSensor
from grasp_planner import PCAGraspPlanner, GraspPose
from grasp_reward import RewardWeights, compute_reward
from scene_builder import build_scene_xml
from success_checker import SuccessChecker, SuccessConfig


# ---------------------------------------------------------------------------
# Env config
# ---------------------------------------------------------------------------

@dataclass
class EnvConfig:
    """Constructor-time options for PandaDeformableEnv.

    Mirrors the relevant subset of ExperimentConfig but exposes only the
    knobs that change RL semantics (action scale, substeps, etc.).
    """
    asset_key: str = "chips"
    asset_overrides: Dict[str, Any] = field(default_factory=dict)
    sensor_mode: str = "auto"

    # grasp pose selection — see grasp_planner.py
    grasp_planner: str = "pca"          # 'pca' | 'top'  ('top' = legacy argmax-z)
    hover_offset_z: float = -0.06        # m, distance above object centroid
    grasp_z_offset: Optional[float] = None
    grasp_z_action_min: float = -0.020
    grasp_z_action_max: float = 0.005

    # action scaling
    max_ee_step: float = 0.01           # m per env-step (10 mm — small)
    force_min: float = 5.0             # N — minimum target force RL can pick
    force_max: float = 50.0            # N — maximum
    hard_force_limit: float = 100.0    # measured N; treat spikes above this as crush

    lift_contact_threshold: float = 5.0   # N - force needed before lift bias
    lift_min_up_fraction: float = 0.50    # min upward dz after contact
    lift_fixed_settle_steps: int = 20      # env steps to close before lifting
    lift_fixed_min_up_fraction: float = 0.75
    lift_fixed_step_scale: float = 2.00
    transport_lift_threshold: float = 0.30
    transport_contact_threshold: float = 5.0
    transport_xy_step_scale: float = 0.35
    transport_xy_target_bias: float = 1.00
    transport_timeout_penalty: float = 5000.0
    transport_z_target_margin: float = 0.03
    transport_z_target_bias: float = 0.75

    # action space simplification (diagnostic / curriculum)
    action_mode: str = "full"           # 'full' | 'lift' | 'lift_learn_force' | 'grasp_height_lift_force' | 'lift_xy_force' | 'lift_fixed_force' | 'force_only'
    # 'full'       — Δx, Δy, Δz, target_force            (default, hardest)
    # 'lift'       — Δz only, fixed Δx=Δy=0, target_force (medium, recommended for diagnosis)
    # 'force_only' — target_force only, EE held fixed     (easiest, sanity check)

    # diagnostic: print reward breakdown every N env-steps (0 = off)
    debug_print_reward_every: int = 0

    # episode timing
    physics_substeps: int = 5           # MuJoCo steps per env-step
    max_env_steps: int = 200            # cap on env-steps per episode
    approach_max_substeps: int = 600    # MuJoCo steps spent in scripted approach
    approach_threshold: float = 0.07    # m, EE-to-object distance to enter grasp

    # success / damage
    target_xyz: Tuple[float, float, float] = (0.5, 0.5, 0.50)
    target_radius: float = 0.10
    min_lift_height: float = 0.50
    hold_steps: int = 20
    placement_height_margin: float = 0.015
    stable_linear_speed: float = 0.01
    release_force_threshold: float = 0.5

    # randomization
    randomize: bool = False
    randomize_visual: bool = False
    randomize_physics: bool = True
    randomize_pose: bool = True

    # reward weights
    reward: RewardWeights = field(default_factory=RewardWeights)


# ---------------------------------------------------------------------------
# Gymnasium env
# ---------------------------------------------------------------------------

class PandaDeformableEnv(gym.Env):
    """Pick-and-place env for one catalogued deformable asset."""

    metadata = {"render_modes": ["human"], "render_fps": 30}

    def __init__(self, env_cfg: Optional[EnvConfig] = None,
                 render_mode: Optional[str] = None):
        super().__init__()
        self.cfg = env_cfg or EnvConfig()
        self.render_mode = render_mode

        # ---- build scene -------------------------------------------------
        self.asset: DeformableAsset = get_asset(self.cfg.asset_key)
        xml_path = build_scene_xml(self.asset, overrides=self.cfg.asset_overrides)
        self.model = mujoco.MjModel.from_xml_path(xml_path)
        self.data = mujoco.MjData(self.model)
        mujoco.mj_forward(self.model, self.data)
        self.configuration = mink.Configuration(self.model)

        # ---- attached components ----------------------------------------
        self.ee_site_id = self.model.site("attachment_site").id
        self.left_pad_site_id = self.model.site("left_pad_site").id
        self.right_pad_site_id = self.model.site("right_pad_site").id
        self.gripper = AdaptiveForceGripController(
            ForceGripParams(
                target_force=self.asset.suggested_target_force,
                physics_dt=self.model.opt.timestep,
            )
        )
        self.force_sensor = GripForceSensor(
            self.model, "pack", mode=self.cfg.sensor_mode,
        )
        self.compression = CompressionMonitor(
            self.model, "pack",
            thresholds=CompressionThresholds(
                crush_volume_loss=self.asset.crush_volume_loss,
                crush_local_strain=self.asset.crush_local_strain,
                crush_strain_energy=self.asset.crush_strain_energy,
            ),
        )
        table_top_id = self.model.geom("table_top").id
        table_top_z = float(
            self.data.geom_xpos[table_top_id][2]
            + self.model.geom_size[table_top_id][2]
        )
        self.success = SuccessChecker(
            self.compression, self.force_sensor,
            SuccessConfig(
                target_xyz=np.asarray(self.cfg.target_xyz, dtype=np.float64),
                target_radius=self.cfg.target_radius,
                min_lift_height=self.cfg.min_lift_height,
                hold_steps=self.cfg.hold_steps,
                table_top_z=table_top_z,
                placement_height_margin=self.cfg.placement_height_margin,
                stable_linear_speed=self.cfg.stable_linear_speed,
                release_force_threshold=self.cfg.release_force_threshold,
            ),
        )

        # ---- extended metrics ------------------------------------------
        physics_dt = float(self.model.opt.timestep)
        self.slip_monitor = SlipMonitor(physics_dt=physics_dt)
        self.jerk_monitor = JerkMonitor(physics_dt=physics_dt)
        self.work_monitor = WorkMonitor(physics_dt=physics_dt)
        self.recovery_monitor = RecoveryMonitor()
        self.randomizer: Optional[DomainRandomizer] = None
        if self.cfg.randomize:
            self.randomizer = DomainRandomizer(
                self.model, "pack",
                cfg=RandomizationConfig(
                    randomize_visual=self.cfg.randomize_visual,
                    randomize_physics=self.cfg.randomize_physics,
                    randomize_pose=self.cfg.randomize_pose,
                ),
            )

        # ---- IK task ----------------------------------------------------
        gain = 1.0 - 0.01 ** (1.0 / self.cfg.approach_max_substeps)
        self.ik_task = mink.FrameTask(
            frame_name="attachment_site",
            frame_type="site",
            position_cost=1.0,
            orientation_cost=1.0,
            gain=gain,
        )
        # Default carry orientation; the planner may override per-episode.
        self.R_carry = (mink.SO3.from_y_radians(np.pi)
                        @ mink.SO3.from_z_radians(np.pi / 2))

        # ---- grasp planner ---------------------------------------------
        if self.cfg.grasp_planner == "pca":
            self.planner = PCAGraspPlanner(
                hover_offset_z=self.cfg.hover_offset_z,
                finger_offset_above_centroid=(
                    float(self.cfg.grasp_z_offset)
                    if self.cfg.grasp_z_offset is not None
                    else getattr(self.asset, "finger_offset_above_centroid", 0.015)
                ),
            )
        elif self.cfg.grasp_planner == "antipodal":
            from antipodal_planner import AntipodalGraspPlanner, AntipodalParams
            self.planner = AntipodalGraspPlanner(
                AntipodalParams(hover_offset_z=self.cfg.hover_offset_z)
            )
        else:
            # 'top' / legacy: use the highest vertex with a fixed orientation
            self.planner = None
        self._planned_pose: Optional[GraspPose] = None

        # ---- spaces -----------------------------------------------------
        # observation dim = 7 + 7 + 3 + 3 + 3 + 3 + 4 + 1 + 3 + 1 + 3 = 38
        self._obs_dim = 38
        self.observation_space = spaces.Box(
            low=-np.inf, high=np.inf, shape=(self._obs_dim,), dtype=np.float32,
        )
        # Action dim depends on action_mode:
        #   full          — 4D: Δx, Δy, Δz, target_force
        #   lift_xy_force — 4D: gated Δx, Δy, biased Δz, target_force
        #   lift          — 2D: Δz, target_force
        #   force_only    — 1D: target_force
        if self.cfg.action_mode in ("full", "lift_xy_force"):
            self._action_dim = 4
        elif self.cfg.action_mode in ("lift", "lift_learn_force"):
            self._action_dim = 2
        elif self.cfg.action_mode == "grasp_height_lift_force":
            self._action_dim = 3
        elif self.cfg.action_mode == "lift_fixed_force":
            self._action_dim = 1
        elif self.cfg.action_mode == "force_only":
            self._action_dim = 1
        else:
            raise ValueError(
                f"Unknown action_mode {self.cfg.action_mode!r}; "
                f"expected 'full' | 'lift' | 'lift_learn_force' | "
                f"'grasp_height_lift_force' | 'lift_xy_force' | "
                f"'lift_fixed_force' | 'force_only'"
            )
        self.action_space = spaces.Box(
            low=-1.0, high=1.0, shape=(self._action_dim,), dtype=np.float32,
        )

        # ---- mutable state ----------------------------------------------
        self._env_step = 0
        self._prev_ee_pos = np.zeros(3)
        self._prev_obj_pos = np.zeros(3)
        self._initial_obj_height = 0.0
        self._peak_obj_height = 0.0
        self._sum_obj_height = 0.0
        self._peak_obj_lift_speed = 0.0
        self._sum_obj_lift_speed = 0.0
        self._peak_measured_force = 0.0
        self._peak_target_force = 0.0
        self._sum_target_force = 0.0
        self._peak_gripper_ctrl = 0.0
        self._sum_gripper_ctrl = 0.0
        self._sum_finger_center_rel_z = 0.0
        self._scripted_approach_done = False
        self._episode_grasp_z_offset = (
            float(self.cfg.grasp_z_offset)
            if self.cfg.grasp_z_offset is not None else None
        )
        self._viewer = None
        self.np_random = np.random.default_rng()

    # -------------------------------------------------------------------
    # gym API
    # -------------------------------------------------------------------

    def reset(self, *, seed: Optional[int] = None,
              options: Optional[Dict[str, Any]] = None
              ) -> Tuple[np.ndarray, Dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.np_random = np.random.default_rng(seed)

        mujoco.mj_resetDataKeyframe(
            self.model, self.data, self.model.key("home").id
        )
        if self.randomizer is not None:
            self.randomizer.randomize(self.data)
        mujoco.mj_forward(self.model, self.data)
        self.configuration.update_from_keyframe("home")

        self.gripper.reset()
        self.compression.reset(self.data)
        self.success.reset()

        # Reset extended metrics. RecoveryMonitor needs the *initial*
        # (pre-contact) shape — capture it now.
        verts = self._object_vertices()
        ee0 = self.data.site_xpos[self.ee_site_id].copy()
        obj0 = verts.mean(axis=0)
        self.slip_monitor.reset(obj0, ee0)
        self.jerk_monitor.reset(t0=float(self.data.time))
        self.work_monitor.reset(obj0, ee0)
        self.recovery_monitor.snapshot_initial(verts)

        self._scripted_approach_done = False
        self._episode_grasp_z_offset = (
            float(self.cfg.grasp_z_offset)
            if self.cfg.grasp_z_offset is not None else None
        )

        # --- run scripted approach ---
        # In most modes this is done before the first policy action. In
        # grasp_height_lift_force, the first policy action chooses the grasp
        # height, so the approach is deferred until step().
        if self.cfg.action_mode != "grasp_height_lift_force":
            self._scripted_approach()
            self._scripted_approach_done = True
            # Boost IK gain for the RL phase.  The approach used gain≈0.0077
            # (slow convergence over 600 substeps).  At that gain a 1 cm EE
            # delta produces only ~0.4 mm of real motion per env-step, making
            # the entire action space effectively dead.  0.5 achieves ~94% of
            # the commanded delta within the 5-substep window.
            self.ik_task.gain = 0.5

        self._env_step = 0
        ee_pos = self.data.site_xpos[self.ee_site_id].copy()
        obj_pos = self._object_centroid()
        self._prev_ee_pos = ee_pos
        self._prev_obj_pos = obj_pos
        self._initial_obj_height = float(obj_pos[2])
        self._peak_obj_height = float(obj_pos[2])
        self._sum_obj_height = 0.0
        self._peak_obj_lift_speed = 0.0
        self._sum_obj_lift_speed = 0.0
        self._peak_measured_force = 0.0
        self._peak_target_force = 0.0
        self._sum_target_force = 0.0
        self._peak_gripper_ctrl = 0.0
        self._sum_gripper_ctrl = 0.0
        self._sum_finger_center_rel_z = 0.0
        self._transport_active = False
        return self._build_observation(), self._info()

    def step(self, action: np.ndarray
             ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        a = np.asarray(action, dtype=np.float32).clip(-1.0, 1.0)
        if (
            self.cfg.action_mode == "grasp_height_lift_force"
            and not self._scripted_approach_done
        ):
            # First policy action chooses the scripted pre-grasp height. This
            # keeps approach IK deterministic while letting RL learn whether
            # the bag should be gripped lower or higher.
            z01 = 0.5 * (float(a[0]) + 1.0)
            self._episode_grasp_z_offset = (
                float(self.cfg.grasp_z_action_min)
                + z01 * (
                    float(self.cfg.grasp_z_action_max)
                    - float(self.cfg.grasp_z_action_min)
                )
            )
            self._scripted_approach(grasp_z_offset=self._episode_grasp_z_offset)
            self._scripted_approach_done = True
            self.ik_task.gain = 0.5  # same boost as the non-deferred path

            ee_pos = self.data.site_xpos[self.ee_site_id].copy()
            obj_pos = self._object_centroid()
            self._prev_ee_pos = ee_pos
            self._prev_obj_pos = obj_pos
            self._initial_obj_height = float(obj_pos[2])
            self._peak_obj_height = float(obj_pos[2])
            self._sum_obj_height = 0.0
            self._peak_obj_lift_speed = 0.0
            self._sum_obj_lift_speed = 0.0

        measured_before_action = self.force_sensor.measure(self.data)

        # Expand to the full 4D action [Δx, Δy, Δz, force_norm] depending
        # on the current action_mode.  Reduced-dimensionality modes are
        # useful for diagnosing whether the policy can learn at all when
        # the search space is smaller — see EnvConfig.action_mode docs.
        if self.cfg.action_mode == "full":
            full = a                                        # (Δx, Δy, Δz, F)
        elif self.cfg.action_mode == "lift":
            # 2D input: (Δz, F).  XY held at 0, only vertical motion + force.
            z_cmd = float(a[0])
            if measured_before_action.total_force > self.cfg.lift_contact_threshold:
                up01 = 0.5 * (z_cmd + 1.0)
                min_up = float(np.clip(self.cfg.lift_min_up_fraction, 0.0, 1.0))
                z_cmd = min_up + (1.0 - min_up) * up01
            full = np.array([0.0, 0.0, z_cmd, float(a[1])], dtype=np.float32)
        elif self.cfg.action_mode == "lift_learn_force":
            # 2D input: dz + learned force. Use the same stable lift
            # curriculum as lift_fixed_force, but keep force learnable.
            if self._env_step < self.cfg.lift_fixed_settle_steps:
                z_cmd = 0.0
            else:
                z_cmd = float(a[0])
                up01 = 0.5 * (z_cmd + 1.0)
                min_up = float(np.clip(
                    self.cfg.lift_fixed_min_up_fraction, 0.0, 1.0
                ))
                z_cmd = min_up + (1.0 - min_up) * up01
                z_cmd *= max(float(self.cfg.lift_fixed_step_scale), 0.0)
            full = np.array([0.0, 0.0, z_cmd, float(a[1])], dtype=np.float32)
        elif self.cfg.action_mode == "grasp_height_lift_force":
            # 3D input: grasp_z_offset, dz, force. The first component only
            # affects the deferred scripted approach above; after that, use
            # the same stable lift curriculum as lift_learn_force.
            if self._env_step < self.cfg.lift_fixed_settle_steps:
                z_cmd = 0.0
            else:
                z_cmd = float(a[1])
                up01 = 0.5 * (z_cmd + 1.0)
                min_up = float(np.clip(
                    self.cfg.lift_fixed_min_up_fraction, 0.0, 1.0
                ))
                z_cmd = min_up + (1.0 - min_up) * up01
                z_cmd *= max(float(self.cfg.lift_fixed_step_scale), 0.0)
            full = np.array([0.0, 0.0, z_cmd, float(a[2])], dtype=np.float32)
        elif self.cfg.action_mode == "lift_xy_force":
            # 4D input: dx, dy, dz, learned force. This preserves the useful
            # lift curriculum, then unlocks lateral transport after a real lift.
            lift_delta_now = max(
                0.0,
                float(self._object_centroid()[2]) - float(self._initial_obj_height),
            )
            if self._env_step < self.cfg.lift_fixed_settle_steps:
                dx_cmd = 0.0
                dy_cmd = 0.0
                z_cmd = 0.0
            else:
                has_transport_grip = (
                    measured_before_action.total_force
                    >= self.cfg.transport_contact_threshold
                )
                # Hysteresis: activate at threshold, deactivate only when well below
                # (0.75×threshold). Without this the bag oscillates in/out of
                # transport mode every step, giving only 1-2 steps of XY movement.
                if lift_delta_now >= self.cfg.transport_lift_threshold and has_transport_grip:
                    self._transport_active = True
                elif lift_delta_now < self.cfg.transport_lift_threshold * 0.75 or not has_transport_grip:
                    self._transport_active = False
                if self._transport_active:
                    obj_xy = self._object_centroid()[:2]
                    target_xy = np.asarray(self.cfg.target_xyz, dtype=np.float64)[:2]
                    to_target = target_xy - obj_xy
                    dist_xy = float(np.linalg.norm(to_target))
                    if dist_xy > 1e-6:
                        target_dir = to_target / dist_xy
                    else:
                        target_dir = np.zeros(2, dtype=np.float64)
                    xy_cmd = (
                        np.asarray(a[:2], dtype=np.float64)
                        * float(self.cfg.transport_xy_step_scale)
                        + target_dir * float(self.cfg.transport_xy_target_bias)
                    )
                    xy_cmd = np.clip(xy_cmd, -1.0, 1.0)
                    dx_cmd = float(xy_cmd[0])
                    dy_cmd = float(xy_cmd[1])
                    target_z = float(self.cfg.target_xyz[2])
                    obj_z = float(self._object_centroid()[2])
                    if obj_z < target_z - self.cfg.transport_z_target_margin:
                        up01 = 0.5 * (float(a[2]) + 1.0)
                        z_cmd = (
                            float(self.cfg.transport_z_target_bias)
                            + (1.0 - float(self.cfg.transport_z_target_bias)) * up01
                        )
                    else:
                        z_cmd = max(float(a[2]), -0.25)
                else:
                    dx_cmd = 0.0
                    dy_cmd = 0.0
                    up01 = 0.5 * (float(a[2]) + 1.0)
                    min_up = float(np.clip(
                        self.cfg.lift_fixed_min_up_fraction, 0.0, 1.0
                    ))
                    z_cmd = min_up + (1.0 - min_up) * up01
                    z_cmd *= max(float(self.cfg.lift_fixed_step_scale), 0.0)
            full = np.array([dx_cmd, dy_cmd, z_cmd, float(a[3])], dtype=np.float32)
        elif self.cfg.action_mode == "lift_fixed_force":
            if self._env_step < self.cfg.lift_fixed_settle_steps:
                z_cmd = 0.0
            else:
                z_cmd = float(a[0])
                up01 = 0.5 * (z_cmd + 1.0)
                min_up = float(np.clip(
                    self.cfg.lift_fixed_min_up_fraction, 0.0, 1.0
                ))
                z_cmd = min_up + (1.0 - min_up) * up01
                z_cmd *= max(float(self.cfg.lift_fixed_step_scale), 0.0)
            suggested = float(np.clip(
                self.asset.suggested_target_force,
                self.cfg.force_min,
                self.cfg.force_max,
            ))
            f_norm = 2.0 * (suggested - self.cfg.force_min) / max(
                self.cfg.force_max - self.cfg.force_min, 1e-6
            ) - 1.0
            full = np.array([0.0, 0.0, z_cmd, f_norm], dtype=np.float32)
        elif self.cfg.action_mode == "force_only":
            # 1D input: (F).  All motion frozen; pure force-control study.
            full = np.array([0.0, 0.0, 0.0, float(a[0])], dtype=np.float32)
        else:
            raise ValueError(f"Unknown action_mode {self.cfg.action_mode!r}")

        # Decode action
        ee_delta = full[:3] * self.cfg.max_ee_step
        f_norm = (full[3] + 1.0) * 0.5    # [-1,1] → [0,1]
        target_force = (
            self.cfg.force_min + f_norm * (self.cfg.force_max - self.cfg.force_min)
        )
        self.gripper.p.target_force = float(target_force)
        self._peak_target_force = max(self._peak_target_force, float(target_force))
        self._sum_target_force += float(target_force)

        # Apply: move EE toward (current + delta), keep planned orientation
        ee_pos = self.data.site_xpos[self.ee_site_id].copy()
        target_pos = ee_pos + ee_delta
        rot = (self._planned_pose.rotation
               if self._planned_pose is not None else self.R_carry)
        self._set_arm_target(target_pos, rot)

        # Step physics N times
        last_force_report = None
        last_metrics = None
        crushed = False
        succeeded = False
        for _ in range(self.cfg.physics_substeps):
            measured = self.force_sensor.measure(self.data)
            self.gripper.update(measured.total_force)
            self.data.ctrl[7] = self.gripper.ctrl
            self._peak_gripper_ctrl = max(
                self._peak_gripper_ctrl, abs(float(self.gripper.ctrl))
            )
            self._sum_gripper_ctrl += abs(float(self.gripper.ctrl))
            mujoco.mj_step(self.model, self.data)

            last_metrics = self.compression.step(self.data)
            last_force_report = self.force_sensor.measure(self.data)
            self._peak_measured_force = max(
                self._peak_measured_force, float(last_force_report.total_force)
            )
            self.success.update(self.data, last_metrics)
            if last_force_report.total_force > self.cfg.hard_force_limit:
                last_metrics = dict(last_metrics)
                last_metrics["is_crushed"] = True
                crushed = True
                break
            if last_metrics["is_crushed"]:
                crushed = True
                break

        # Compute final per-step reward & flags
        report = self.success.update(self.data, last_metrics)
        succeeded = report.success

        # Update extended metrics
        ee_now = self.data.site_xpos[self.ee_site_id].copy()
        obj_now = self._object_centroid()
        step_dt = max(
            self.model.opt.timestep * self.cfg.physics_substeps,
            1e-9,
        )
        object_lift_speed = float((obj_now[2] - self._prev_obj_pos[2]) / step_dt)
        upward_lift_speed = max(0.0, object_lift_speed)
        self._peak_obj_lift_speed = max(self._peak_obj_lift_speed, upward_lift_speed)
        self._sum_obj_lift_speed += upward_lift_speed
        self._peak_obj_height = max(self._peak_obj_height, float(obj_now[2]))
        self._sum_obj_height += float(obj_now[2])
        self.slip_monitor.step(obj_now, ee_now,
                               in_contact=last_force_report.in_contact)
        self.jerk_monitor.step(ee_now, float(self.data.time))
        self.work_monitor.step(obj_now, ee_now,
                               contact_force=last_force_report.total_force)

        reward, _, breakdown = compute_reward(
            object_xyz=report.object_xyz,
            target_xyz=np.asarray(self.cfg.target_xyz),
            contact_force=last_force_report.total_force,
            compression=last_metrics,
            success=report,
            weights=self.cfg.reward,
            initial_object_z=self._initial_obj_height,
            object_lift_speed=object_lift_speed,
            previous_object_xyz=self._prev_obj_pos,
        )
        ee_up = max(0.0, float(ee_now[2] - self._prev_ee_pos[2]))
        r_ee_up = (
            300.0 * ee_up
            if last_force_report.total_force > 5.0 else 0.0
        )
        if r_ee_up:
            reward += r_ee_up
        breakdown["ee_up"] = r_ee_up

        finger_rel_z = self._finger_center_rel_z(obj_now)
        self._sum_finger_center_rel_z += finger_rel_z
        if self.cfg.action_mode == "grasp_height_lift_force":
            # Prefer the pads around or slightly under the object centroid.
            # A top pinch can show high force but still slide off during carry.
            r_finger_depth = 4.0 * float(np.exp(-abs(finger_rel_z) / 0.015))
            if finger_rel_z > 0.0:
                r_finger_depth -= 20.0 * min(finger_rel_z / 0.03, 1.0)
            elif finger_rel_z < -0.018:
                r_finger_depth -= 18.0 * min((-finger_rel_z - 0.018) / 0.025, 1.0)
        else:
            r_finger_depth = 0.0
        reward += r_finger_depth
        breakdown["finger_depth"] = r_finger_depth

        self._env_step += 1
        terminated = bool(crushed or succeeded)
        truncated = bool(self._env_step >= self.cfg.max_env_steps and not terminated)
        if (
            truncated
            and self.cfg.action_mode == "lift_xy_force"
            and report.lifted
            and not report.reached
        ):
            dist_xy = float(
                np.linalg.norm(report.object_xyz[:2] - np.asarray(self.cfg.target_xyz)[:2])
            )
            miss_scale = min(1.0, dist_xy / max(float(self.cfg.target_radius), 1e-6))
            r_timeout_miss = -float(self.cfg.transport_timeout_penalty) * miss_scale
            reward += r_timeout_miss
            breakdown["timeout_miss"] = r_timeout_miss
        else:
            breakdown["timeout_miss"] = 0.0

        # Diagnostic: print per-step reward breakdown.  Useful for catching
        # the case where one component dominates and starves the policy of
        # signal from the others.
        if (self.cfg.debug_print_reward_every > 0
                and self._env_step % self.cfg.debug_print_reward_every == 0):
            parts = " ".join(f"{k}={v:+.3f}" for k, v in breakdown.items())
            print(f"[env step {self._env_step:>3d}] r={reward:+.3f}  {parts}  "
                  f"F={last_force_report.total_force:.2f}N  "
                  f"strain={last_metrics['max_local_strain']:.3f}")

        # On termination, snapshot at-release shape for recovery analysis.
        # (We don't have a true "release" event here since the episode
        # ends before the gripper opens, but the at-termination shape is
        # the best surrogate.)
        if terminated or truncated:
            self.recovery_monitor.snapshot_at_release(self._object_vertices())

        info = self._info()
        info.update({
            "force": last_force_report.total_force,
            "peak_force": float(self._peak_measured_force),
            "left_force": last_force_report.left_force,
            "right_force": last_force_report.right_force,
            "target_force": float(self.gripper.p.target_force),
            "object_lift_speed": object_lift_speed,
            "peak_object_lift_speed": float(self._peak_obj_lift_speed),
            "mean_object_lift_speed": float(
                self._sum_obj_lift_speed / max(self._env_step + 1, 1)
            ),
            "peak_target_force": float(self._peak_target_force),
            "mean_target_force": float(
                self._sum_target_force / max(self._env_step + 1, 1)
            ),
            "gripper_ctrl": float(self.gripper.ctrl),
            "peak_gripper_ctrl": float(self._peak_gripper_ctrl),
            "mean_gripper_ctrl": float(
                self._sum_gripper_ctrl
                / max((self._env_step + 1) * self.cfg.physics_substeps, 1)
            ),
            "max_local_strain": last_metrics["max_local_strain"],
            "volume_loss": last_metrics["volume_loss"],
            "strain_energy": last_metrics["strain_energy"],
            "is_crushed": last_metrics["is_crushed"],
            "success": succeeded,
            "reached": report.reached,
            "intact": report.intact,
            "lifted": report.lifted,
            "held": report.held,
            "placed": report.placed,
            "stable": report.stable,
            "released": report.released,
            "object_speed": report.object_speed,
            "object_bottom_height": report.bottom_height,
            "reward_breakdown": breakdown,
            "sensor_mode": self.force_sensor.active_mode,
        })
        # Add extended-metric finals at terminal step
        if terminated or truncated:
            info.update(self.slip_monitor.finalize())
            info.update(self.jerk_monitor.finalize())
            info.update(self.work_monitor.finalize())
            info.update(self.recovery_monitor.finalize())

        obs = self._build_observation()
        self._prev_ee_pos = self.data.site_xpos[self.ee_site_id].copy()
        self._prev_obj_pos = self._object_centroid()
        return obs, float(reward), terminated, truncated, info

    def render(self):
        if self.render_mode != "human":
            return
        if self._viewer is None:
            self._viewer = mujoco.viewer.launch_passive(  # type: ignore[attr-defined]
                self.model, self.data, show_left_ui=False, show_right_ui=False,
            )
        self._viewer.sync()

    def close(self):
        if self._viewer is not None:
            try:
                self._viewer.close()
            except Exception:
                pass
            self._viewer = None

    # -------------------------------------------------------------------
    # internals
    # -------------------------------------------------------------------

    def _object_centroid(self) -> np.ndarray:
        return self.data.flexvert_xpos[self.compression.vert_slice].mean(axis=0)

    def _object_vertices(self) -> np.ndarray:
        return self.data.flexvert_xpos[self.compression.vert_slice].copy()

    def _finger_center(self) -> np.ndarray:
        left = self.data.site_xpos[self.left_pad_site_id]
        right = self.data.site_xpos[self.right_pad_site_id]
        return 0.5 * (left + right)

    def _finger_center_rel_z(self, obj: Optional[np.ndarray] = None) -> float:
        obj_pos = self._object_centroid() if obj is None else obj
        return float(self._finger_center()[2] - obj_pos[2])

    def _bag_top(self) -> np.ndarray:
        verts = self.data.flexvert_xpos
        return verts[verts[:, 2].argmax()].copy()

    def _set_arm_target(self, pos_world: np.ndarray,
                        rotation: Optional["mink.SO3"] = None) -> None:
        """One IK iteration toward `pos_world` with the requested orientation.

        If `rotation` is None, falls back to ``self.R_carry``.
        """
        self.configuration.q[:7] = self.data.qpos[:7]
        rot = rotation if rotation is not None else self.R_carry
        self.ik_task.set_target(
            mink.SE3.from_rotation_and_translation(rot, pos_world)
        )
        vel = mink.solve_ik(
            self.configuration, [self.ik_task],
            self.model.opt.timestep, "daqp", damping=1e-3,
        )
        self.configuration.integrate_inplace(vel, self.model.opt.timestep)
        self.data.ctrl[:7] = self.configuration.q[:7]

    def _plan_grasp(self) -> GraspPose:
        """Run the grasp planner on the current vertex cloud.

        Returns a GraspPose. For the legacy 'top' planner, mirror
        pick_mink.py: use the bag's XY center, a grasp height near the
        centroid, and a separate hover point above the object.
        """
        verts = self.data.flexvert_xpos[self.compression.vert_slice].copy()
        if self.planner is not None:
            return self.planner.plan(verts)
        # Legacy 'top' fallback: match pick_mink.py's legacy grasp geometry.
        verts_min = verts.min(axis=0)
        verts_max = verts.max(axis=0)
        center_xy = (verts_min[:2] + verts_max[:2]) / 2.0
        centroid = verts.mean(axis=0)
        finger_offset = (
            float(self.cfg.grasp_z_offset)
            if self.cfg.grasp_z_offset is not None
            else getattr(self.asset, "finger_offset_above_centroid", 0.015)
        )
        grasp_position = np.array([
            center_xy[0],
            center_xy[1],
            float(centroid[2] + finger_offset),
        ])
        hover_position = np.array([
            center_xy[0],
            center_xy[1],
            float(verts_max[2] + 0.08),
        ])

        yaw = np.pi / 2
        try:
            centered = verts - centroid
            _, _, vh = np.linalg.svd(centered, full_matrices=False)
            for axis in [vh[2], vh[1], vh[0]]:
                xy = np.array([axis[0], axis[1], 0.0])
                n = float(np.linalg.norm(xy))
                if n >= 0.3:
                    yaw = float(np.arctan2(xy[1] / n, xy[0] / n))
                    break
        except Exception:
            pass

        rotation = (mink.SO3.from_y_radians(np.pi)
                    @ mink.SO3.from_z_radians(yaw + np.pi / 2.0))
        return GraspPose(
            position=grasp_position,
            rotation=rotation,
            yaw=yaw,
            short_axis=np.array([1.0, 0.0, 0.0]),
            width_estimate=0.06,
            confidence=1.0,
            hover_position=hover_position,
            object_height=float(verts_max[2] - verts_min[2]),
        )

    def _scripted_approach(self, grasp_z_offset: Optional[float] = None) -> None:
        """Fly the gripper to a hover point above the planned grasp pose.

        Uses pure IK + open gripper; no learned action involved. Like
        pick_mink.py, reset first moves to a high hover pose and then descends
        to the actual grasp pose before the policy starts.
        """
        # Plan once at the start of the episode.
        self._planned_pose = self._plan_grasp()
        if grasp_z_offset is not None:
            verts = self._object_vertices()
            centroid = verts.mean(axis=0)
            verts_max = verts.max(axis=0)
            self._planned_pose.position = self._planned_pose.position.copy()
            self._planned_pose.hover_position = self._planned_pose.hover_position.copy()
            self._planned_pose.position[2] = float(centroid[2] + grasp_z_offset)
            self._planned_pose.hover_position[:2] = self._planned_pose.position[:2]
            self._planned_pose.hover_position[2] = float(verts_max[2] + 0.08)
        hover_pos = np.asarray(self._planned_pose.hover_position).copy()
        grasp_pos = np.asarray(self._planned_pose.position).copy()
        target_rot = self._planned_pose.rotation
        hover_threshold = min(self.cfg.approach_threshold, 0.04)
        grasp_threshold = min(self.cfg.approach_threshold, 0.02)
        half_budget = max(1, self.cfg.approach_max_substeps // 2)

        for _ in range(half_budget):
            self._set_arm_target(hover_pos, target_rot)
            self.data.ctrl[7] = self.gripper.ctrl
            mujoco.mj_step(self.model, self.data)
            ee_pos = self.data.site_xpos[self.ee_site_id]
            if np.linalg.norm(ee_pos - hover_pos) < hover_threshold:
                break

        for _ in range(self.cfg.approach_max_substeps - half_budget):
            self._set_arm_target(grasp_pos, target_rot)
            self.data.ctrl[7] = self.gripper.ctrl
            mujoco.mj_step(self.model, self.data)
            ee_pos = self.data.site_xpos[self.ee_site_id]
            if np.linalg.norm(ee_pos - grasp_pos) < grasp_threshold:
                break

    def _build_observation(self) -> np.ndarray:
        d = self.data
        ee_pos = d.site_xpos[self.ee_site_id].copy()
        # finite-difference velocity (no need for site_xvelp on every build)
        ee_vel = (ee_pos - self._prev_ee_pos) / max(
            self.model.opt.timestep * self.cfg.physics_substeps, 1e-9
        )
        obj_pos = self._object_centroid()
        obj_vel = (obj_pos - self._prev_obj_pos) / max(
            self.model.opt.timestep * self.cfg.physics_substeps, 1e-9
        )

        force_report = self.force_sensor.measure(d)
        target = np.asarray(self.cfg.target_xyz, dtype=np.float32)

        obs = np.concatenate([
            d.qpos[:7].astype(np.float32),
            d.qvel[:7].astype(np.float32),
            ee_pos.astype(np.float32),
            ee_vel.astype(np.float32),
            obj_pos.astype(np.float32),
            obj_vel.astype(np.float32),
            force_report.to_obs(),
            np.array([d.ctrl[7]], dtype=np.float32),
            target,
            np.array([np.linalg.norm(ee_pos - obj_pos)], dtype=np.float32),
            (target - obj_pos).astype(np.float32),
        ])
        return obs.astype(np.float32)

    def _info(self) -> Dict[str, Any]:
        obj = self._object_centroid()
        target = np.asarray(self.cfg.target_xyz, dtype=np.float64)
        mean_height = (
            self._sum_obj_height / max(self._env_step, 1)
            if self._env_step > 0 else float(obj[2])
        )
        finger_rel_z = self._finger_center_rel_z(obj)
        mean_finger_rel_z = (
            self._sum_finger_center_rel_z / max(self._env_step, 1)
            if self._env_step > 0 else finger_rel_z
        )
        return {
            "asset": self.asset.key,
            "env_step": self._env_step,
            "sensor_mode": self.force_sensor.active_mode,
            "object_height": float(obj[2]),
            "initial_object_height": float(self._initial_obj_height),
            "peak_object_height": float(self._peak_obj_height),
            "mean_object_height": float(mean_height),
            "lift_delta": float(self._peak_obj_height - self._initial_obj_height),
            "dist_to_target_xy": float(np.linalg.norm(obj[:2] - target[:2])),
            "dist_to_target": float(np.linalg.norm(obj - target)),
            "grasp_z_offset": (
                float(self._episode_grasp_z_offset)
                if self._episode_grasp_z_offset is not None else 0.0
            ),
            "finger_center_rel_z": finger_rel_z,
            "mean_finger_center_rel_z": float(mean_finger_rel_z),
        }


# ---------------------------------------------------------------------------
# Convenience factory used by training/eval scripts
# ---------------------------------------------------------------------------

def make_env(cfg: EnvConfig, render: bool = False) -> gym.Env:
    """Factory for use with vectorised wrappers (SubprocVecEnv etc.)."""
    return PandaDeformableEnv(
        env_cfg=cfg,
        render_mode="human" if render else None,
    )


def env_from_experiment_config(exp: ExperimentConfig,
                               render: bool = False) -> PandaDeformableEnv:
    """Build a PandaDeformableEnv from a higher-level ExperimentConfig."""
    diagnostic_min_lift = (
        0.06 if exp.action_mode in (
            "lift_fixed_force", "lift_learn_force", "lift_xy_force",
            "grasp_height_lift_force",
        )
        else exp.min_lift_height
    )
    return make_env(
        EnvConfig(
            asset_key=exp.asset_key,
            asset_overrides=exp.asset_overrides,
            sensor_mode=exp.sensor_mode,
            grasp_planner=exp.grasp_planner,
            hover_offset_z=exp.hover_offset_z,
            grasp_z_offset=exp.grasp_z_offset,
            action_mode=exp.action_mode,
            debug_print_reward_every=exp.debug_print_reward_every,
            target_xyz=tuple(exp.target_xyz),
            target_radius=exp.target_radius,
            min_lift_height=diagnostic_min_lift,
            hold_steps=exp.hold_steps,
            placement_height_margin=exp.placement_height_margin,
            stable_linear_speed=exp.stable_linear_speed,
            release_force_threshold=exp.release_force_threshold,
            randomize=exp.randomize,
            randomize_visual=exp.randomize_visual,
            randomize_physics=exp.randomize_physics,
            randomize_pose=exp.randomize_pose,
            max_env_steps=max(exp.max_steps // 5, 50),  # heuristic
            reward=RewardWeights(
                reach_weight=exp.reach_weight,
                height_bonus=exp.height_bonus,
                lift_speed_bonus=exp.lift_speed_bonus,
                lift_speed_cap=exp.lift_speed_cap,
                alpha_force=exp.alpha_force,
                beta_deform=exp.beta_deform,
                crush_penalty=exp.crush_penalty,
                success_bonus=exp.success_bonus,
            ),
        ),
        render=render,
    )
