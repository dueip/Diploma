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
    height_bonus: float = 0.5          # rewards lifting (z above table)
    table_z: float = 0.42              # table top height (for height_bonus)

    # safety thresholds
    force_safe_threshold: float = 5.0  # N
    deform_safe_threshold: float = 0.15

    # quadratic penalty coefficients
    alpha_force: float = 0.5
    beta_deform: float = 10.0

    # terminal rewards
    crush_penalty: float = -50.0
    success_bonus: float = 50.0


def compute_reward(
    object_xyz: np.ndarray,
    target_xyz: np.ndarray,
    contact_force: float,
    compression: Dict[str, float],
    success: SuccessReport,
    weights: RewardWeights = RewardWeights(),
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

    # 2. Height bonus (encourage lift) ---------------------------------------
    height_above_table = max(0.0, float(object_xyz[2]) - w.table_z)
    r_height = w.height_bonus * height_above_table
    breakdown["height"] = r_height

    # 3. Force penalty -------------------------------------------------------
    f_excess = max(0.0, contact_force - w.force_safe_threshold)
    r_force = -w.alpha_force * f_excess ** 2
    breakdown["force"] = r_force

    # 4. Deformation penalty -------------------------------------------------
    s_excess = max(0.0, compression.get("max_local_strain", 0.0)
                   - w.deform_safe_threshold)
    r_deform = -w.beta_deform * s_excess ** 2
    breakdown["deform"] = r_deform

    # 5. Terminal signals ----------------------------------------------------
    if compression.get("is_crushed", False):
        breakdown["terminal"] = w.crush_penalty
        return float(w.crush_penalty), True, breakdown

    if success.success:
        total = r_reach + r_height + r_force + r_deform + w.success_bonus
        breakdown["terminal"] = w.success_bonus
        return float(total), True, breakdown

    breakdown["terminal"] = 0.0
    total = r_reach + r_height + r_force + r_deform
    return float(total), False, breakdown
