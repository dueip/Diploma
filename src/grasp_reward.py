"""
grasp_reward.py
===============

Composite reward for RL training, exactly as defined in Section 2.7.1 of
the thesis:

    R = R_reach + R_grip + R_def + R_term

* `R_reach` — distance shaping (negative L2 distance from object to target).
* `R_grip`  — soft quadratic penalty for over-squeezing (force sensor based).
* `R_def`   — soft quadratic penalty for excessive local strain.
* `R_term`  — large negative on damage, large positive on success.

The function is self-contained; it consumes the dictionaries produced by
`CompressionMonitor` and `SuccessChecker` and the contact report from
`GripForceSensor`, so it does not need to know about MuJoCo internals.

Usage
-----
    reward, done = compute_reward(
        object_xyz=success.object_xyz,
        target_xyz=cfg.target_xyz,
        contact_force=force_report.total_force,
        compression=compression_metrics,
        success=success_report,
    )
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Tuple

import numpy as np

from success_checker import SuccessReport


@dataclass
class RewardWeights:
    # shaping weights
    reach_weight: float = 1.0          # multiplies -‖p - p*‖
    height_bonus: float = 20.0         # rewards lifting above lift_reference_z
    lift_speed_bonus: float = 150.0    # rewards upward object velocity, m/s
    lift_speed_cap: float = 0.0        # <= 0 means uncapped speed reward
    lift_reference_z: float = 0.03     # chips starts near this height
    no_lift_penalty: float = 2.0
    no_lift_threshold: float = 0.15
    hold_without_lift_penalty: float = 6.5
    hold_force_threshold: float = 20.0
    good_force_min: float = 25.0
    good_force_max: float = 45.0
    good_force_bonus: float = 8.0
    low_force_penalty: float = 6.0
    target_proximity_bonus: float = 2.0
    target_proximity_radius: float = 0.35
    target_progress_bonus: float = 8000.0
    target_height_progress_bonus: float = 3000.0
    near_target_low_height_penalty: float = 12.0
    near_target_height_margin: float = 0.03

    # safety thresholds
    force_safe_threshold: float = 45.0  # N
    deform_safe_threshold: float = 0.15

    # quadratic penalty coefficients
    alpha_force: float = 0.05
    beta_deform: float = 10.0

    # terminal rewards
    crush_penalty: float = -5000.0
    success_bonus: float = 50.0


def compute_reward(
    object_xyz: np.ndarray,
    target_xyz: np.ndarray,
    contact_force: float,
    compression: Dict[str, float],
    success: SuccessReport,
    weights: RewardWeights = RewardWeights(),
    initial_object_z: float | None = None,
    object_lift_speed: float = 0.0,
    previous_object_xyz: np.ndarray | None = None,
) -> Tuple[float, bool, Dict[str, float]]:
    """
    Returns
    -------
    reward : float
        Scalar reward for this step.
    done : bool
        True if the episode must be terminated (crush or success).
    breakdown : dict
        Per-component reward values (handy for logging and tuning).
    """
    w = weights
    breakdown: Dict[str, float] = {}

    # 1. Reach shaping --------------------------------------------------------
    dist = float(np.linalg.norm(object_xyz - target_xyz))
    r_reach = -w.reach_weight * dist
    breakdown["reach"] = r_reach

    # 2. Lift bonus (encourage actual object lift from its episode start) -----
    lift_delta = (
        max(0.0, float(object_xyz[2]) - float(initial_object_z))
        if initial_object_z is not None else 0.0
    )
    r_height = w.height_bonus * lift_delta
    breakdown["height"] = r_height

    # Dense speed shaping: reward upward motion now, not only accumulated lift.
    # This helps distinguish a policy that lifts immediately from one that
    # eventually reaches the same height very slowly.
    upward_speed = max(float(object_lift_speed), 0.0)
    if w.lift_speed_cap > 0.0:
        upward_speed = min(upward_speed, w.lift_speed_cap)
    r_lift_speed = w.lift_speed_bonus * upward_speed
    breakdown["lift_speed"] = r_lift_speed

    # 3. Low-height penalty ---------------------------------------------------
    # A policy that simply grips and waits can otherwise become a stable local
    # optimum. Penalize time spent near the table so vertical motion becomes
    # worth exploring before full task success is discovered.
    lift_gap = max(0.0, w.no_lift_threshold - lift_delta)
    r_no_lift = -w.no_lift_penalty * lift_gap / max(
        w.no_lift_threshold, 1e-6
    )
    breakdown["no_lift"] = r_no_lift

    # 4. Gripping-without-lifting penalty ------------------------------------
    # Once the fingers have a real grasp force, standing still near the table
    # should be worse than trying to lift. This targets the common local
    # optimum where the policy squeezes safely and waits until timeout.
    if contact_force > w.hold_force_threshold:
        r_hold_no_lift = -w.hold_without_lift_penalty * lift_gap / max(
            w.no_lift_threshold, 1e-6
        )
    else:
        r_hold_no_lift = 0.0
    breakdown["hold_no_lift"] = r_hold_no_lift

    # 5. Grip-force shaping ---------------------------------------------------
    # The chips setup needs a real grasp force to carry the bag. Without an
    # explicit attraction to the safe force band, PPO tends to choose tiny
    # force because high force only has safety downside.
    if w.good_force_min <= contact_force <= w.good_force_max:
        center = 0.5 * (w.good_force_min + w.good_force_max)
        half_width = max(0.5 * (w.good_force_max - w.good_force_min), 1e-6)
        band_score = max(0.0, 1.0 - abs(contact_force - center) / half_width)
        r_good_force = w.good_force_bonus * band_score
    else:
        r_good_force = 0.0
    breakdown["good_force"] = r_good_force

    if lift_delta < 0.02 and contact_force < w.good_force_min:
        force_gap = (w.good_force_min - contact_force) / max(w.good_force_min, 1e-6)
        r_low_force = -w.low_force_penalty * force_gap
    else:
        r_low_force = 0.0
    breakdown["low_force"] = r_low_force

    # 6. Target-cylinder proximity bonus -------------------------------------
    dist_xy = float(np.linalg.norm(object_xyz[:2] - target_xyz[:2]))
    r_target = w.target_proximity_bonus * float(
        np.exp(-dist_xy / max(w.target_proximity_radius, 1e-6))
    )
    breakdown["target_proximity"] = r_target

    if previous_object_xyz is not None:
        prev_dist_xy = float(
            np.linalg.norm(np.asarray(previous_object_xyz)[:2] - target_xyz[:2])
        )
        xy_progress = max(0.0, prev_dist_xy - dist_xy)
    else:
        xy_progress = 0.0
    r_target_progress = w.target_progress_bonus * xy_progress
    breakdown["target_progress"] = r_target_progress

    target_z = float(target_xyz[2])
    z_gap = max(0.0, target_z - float(object_xyz[2]))
    if previous_object_xyz is not None:
        prev_z_gap = max(0.0, target_z - float(np.asarray(previous_object_xyz)[2]))
        z_progress = max(0.0, prev_z_gap - z_gap)
    else:
        z_progress = 0.0
    r_target_height_progress = w.target_height_progress_bonus * z_progress
    breakdown["target_height_progress"] = r_target_height_progress

    if dist_xy < w.target_proximity_radius:
        height_gap = max(0.0, target_z - float(object_xyz[2]) - w.near_target_height_margin)
        r_near_target_low = -w.near_target_low_height_penalty * (
            height_gap / max(target_z, 1e-6)
        )
    else:
        r_near_target_low = 0.0
    breakdown["near_target_low_height"] = r_near_target_low

    # 7. Force penalty -------------------------------------------------------
    f_excess = max(0.0, contact_force - w.force_safe_threshold)
    r_force = -w.alpha_force * f_excess ** 2
    breakdown["force"] = r_force

    # 8. Deformation penalty -------------------------------------------------
    s_excess = max(0.0, compression.get("max_local_strain", 0.0)
                   - w.deform_safe_threshold)
    r_deform = -w.beta_deform * s_excess ** 2
    breakdown["deform"] = r_deform

    # 9. Terminal signals ----------------------------------------------------
    if compression.get("is_crushed", False):
        breakdown["terminal"] = w.crush_penalty
        return float(w.crush_penalty), True, breakdown

    if success.success:
        total = (
            r_reach + r_height + r_no_lift + r_hold_no_lift
            + r_good_force + r_low_force + r_target + r_force + r_deform
            + r_lift_speed + r_target_progress + r_target_height_progress
            + r_near_target_low + w.success_bonus
        )
        breakdown["terminal"] = w.success_bonus
        return float(total), True, breakdown

    breakdown["terminal"] = 0.0
    total = (
        r_reach + r_height + r_no_lift + r_hold_no_lift
        + r_good_force + r_low_force + r_target + r_force + r_deform
        + r_lift_speed + r_target_progress + r_target_height_progress
        + r_near_target_low
    )
    return float(total), False, breakdown
