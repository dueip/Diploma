"""
extended_metrics.py
===================

Extended quality metrics for deformable-object pick-and-place, drawn from
the wider literature beyond DefGraspSim.

This module implements four metric families, each in its own class.  All
classes share a common interface: construct once, call ``reset(...)``
at the start of an episode, ``step(...)`` every physics step, and
``finalize()`` at the end to produce per-episode aggregates.

Each metric returns a plain dict on ``finalize`` so it can be appended to
``MetricsLogger.summary`` or written to CSV.

Implemented families
--------------------

* :class:`SlipMonitor` — slip events and slip distance, computed as the
  difference between gripper motion and object motion under contact.
  Adapted from RoboEval [arXiv:2507.00435] and the slip-distance
  formulation in Dong et al. [GelSlim, 2018].

* :class:`JerkMonitor` — Cartesian jerk of the end-effector and its
  time-weighted variant from TacMan-Turbo [arXiv:2508.02204].  Reflects
  trajectory smoothness and is sensitive to "jittery" RL policies.

* :class:`WorkMonitor` — total grasp work (∫ F·dx) approximating the
  Minimal Work metric of Xu et al. [ICRA 2020].  Higher work means the
  grasp had to push harder for longer to keep the object stable; lower
  work means the grasp was efficient.

* :class:`RecoveryMonitor` — elastic vs plastic deformation index.
  Captures volume recovery after the gripper releases.  No single
  citation; follows from the elastic/plastic split used in continuum
  mechanics, particularly relevant for food and packaging.

* :class:`ShakeRobustnessTest` — sweep an external acceleration on the
  gripper after the lift phase and find the threshold at which the
  object slips out.  Implements the linear/angular instability tests
  of DefGraspSim [Huang et al., RA-L 2022, Sec. III-D] in a more
  principled way than peak-force estimation.

Adopt them à la carte: add only the families you have time to interpret
in the thesis.  See the README for the suggested adoption order.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np


# ===========================================================================
# Slip detection
# ===========================================================================

@dataclass
class SlipMonitor:
    """Detects slip events between the object and the gripper.

    Idea
    ----
    When the object is in contact with the gripper, both should move
    together (rigidly, modulo deformation).  Any *relative* motion
    between the object centroid and the gripper centroid while the
    object is held indicates slip.

    Per step we measure the relative displacement; a step is counted as a
    slip event whenever its norm exceeds ``slip_velocity_threshold * dt``.
    Cumulative slip distance is the sum of all such excess displacements.

    Notes
    -----
    This is a *proxy* for the ground-truth incipient slip detection
    that requires high-resolution tactile sensors (GelSlim, GelSight).
    For a single-touch sensor it is the best signal available.
    """

    slip_velocity_threshold: float = 0.005  # m/step — empirical
    physics_dt: float = 0.002

    # Internal state
    _prev_obj_pos: Optional[np.ndarray] = None
    _prev_ee_pos: Optional[np.ndarray] = None
    _slip_events: int = 0
    _total_slip_distance: float = 0.0
    _max_instant_slip: float = 0.0

    def reset(self, obj_pos: np.ndarray, ee_pos: np.ndarray) -> None:
        self._prev_obj_pos = np.asarray(obj_pos, dtype=np.float64)
        self._prev_ee_pos = np.asarray(ee_pos, dtype=np.float64)
        self._slip_events = 0
        self._total_slip_distance = 0.0
        self._max_instant_slip = 0.0

    def step(self, obj_pos: np.ndarray, ee_pos: np.ndarray,
             in_contact: bool) -> float:
        """Return the per-step slip distance (m).  0.0 if not in contact."""
        if self._prev_obj_pos is None or self._prev_ee_pos is None:
            self.reset(obj_pos, ee_pos)
            return 0.0
        if not in_contact:
            self._prev_obj_pos = np.asarray(obj_pos, dtype=np.float64)
            self._prev_ee_pos = np.asarray(ee_pos, dtype=np.float64)
            return 0.0

        d_obj = np.asarray(obj_pos, dtype=np.float64) - self._prev_obj_pos
        d_ee = np.asarray(ee_pos, dtype=np.float64) - self._prev_ee_pos
        relative = d_obj - d_ee
        instant_slip = float(np.linalg.norm(relative))

        threshold = self.slip_velocity_threshold * self.physics_dt
        if instant_slip > threshold:
            self._slip_events += 1
            self._total_slip_distance += instant_slip - threshold
        self._max_instant_slip = max(self._max_instant_slip, instant_slip)

        self._prev_obj_pos = np.asarray(obj_pos, dtype=np.float64)
        self._prev_ee_pos = np.asarray(ee_pos, dtype=np.float64)
        return instant_slip

    def finalize(self) -> Dict[str, float]:
        return {
            "slip_events": int(self._slip_events),
            "total_slip_distance_m": float(self._total_slip_distance),
            "max_instant_slip_m": float(self._max_instant_slip),
        }


# ===========================================================================
# Trajectory smoothness via jerk
# ===========================================================================

@dataclass
class JerkMonitor:
    """Cartesian jerk (3rd derivative of position) of the end-effector.

    Two summary statistics:

    * ``mean_jerk`` — average jerk magnitude over the episode.
    * ``time_weighted_jerk`` — mean_jerk × episode_duration; this
      penalises both jittery *and* artificially slow motion (a policy
      cannot game smoothness by going at a snail's pace).  Per
      TacMan-Turbo [arXiv:2508.02204].

    Implementation uses third-order finite differences over the recorded
    EE positions.
    """

    physics_dt: float = 0.002
    _positions: List[np.ndarray] = field(default_factory=list)
    _start_time: float = 0.0
    _end_time: float = 0.0

    def reset(self, t0: float = 0.0) -> None:
        self._positions = []
        self._start_time = float(t0)
        self._end_time = float(t0)

    def step(self, ee_pos: np.ndarray, t: float) -> None:
        self._positions.append(np.asarray(ee_pos, dtype=np.float64).copy())
        self._end_time = float(t)

    def finalize(self) -> Dict[str, float]:
        if len(self._positions) < 4:
            return {
                "mean_jerk_m_per_s3": 0.0,
                "max_jerk_m_per_s3": 0.0,
                "time_weighted_jerk": 0.0,
            }
        p = np.asarray(self._positions)        # (N, 3)
        dt = self.physics_dt
        # third-order finite differences:  (p[t+1] - 3 p[t] + 3 p[t-1] - p[t-2]) / dt^3
        jerk_vec = (p[3:] - 3 * p[2:-1] + 3 * p[1:-2] - p[:-3]) / (dt ** 3)
        jerk_mag = np.linalg.norm(jerk_vec, axis=1)
        mean_j = float(jerk_mag.mean())
        max_j = float(jerk_mag.max())
        duration = max(self._end_time - self._start_time, 1e-6)
        return {
            "mean_jerk_m_per_s3": mean_j,
            "max_jerk_m_per_s3": max_j,
            "time_weighted_jerk": mean_j * duration,
            "duration_s": float(duration),
        }


# ===========================================================================
# Grasp work (Minimal Work metric proxy)
# ===========================================================================

@dataclass
class WorkMonitor:
    """Approximate the Minimal Work grasp quality metric of Xu et al.

    Definition
    ----------
    The work done by the gripper on the object is

        W = ∫ F(t) · v_rel(t) dt

    where F is the contact force vector and v_rel is the relative
    velocity between the gripper and the object.  In the ideal closed
    grasp, v_rel = 0 and the work is zero.  Whenever the grasp is
    imperfect — fingers slip, gripper has to keep tightening — work
    accumulates.

    For our single-scalar contact_force we approximate

        dW ≈ F_total * |v_obj_rel_gripper| * dt

    which is the magnitude of work the contact force does to keep up
    with relative motion.  Lower values mean a more efficient grasp.
    """

    physics_dt: float = 0.002
    _accumulated_work: float = 0.0
    _prev_obj_pos: Optional[np.ndarray] = None
    _prev_ee_pos: Optional[np.ndarray] = None

    def reset(self, obj_pos: np.ndarray, ee_pos: np.ndarray) -> None:
        self._accumulated_work = 0.0
        self._prev_obj_pos = np.asarray(obj_pos, dtype=np.float64)
        self._prev_ee_pos = np.asarray(ee_pos, dtype=np.float64)

    def step(self, obj_pos: np.ndarray, ee_pos: np.ndarray,
             contact_force: float) -> float:
        if self._prev_obj_pos is None:
            self.reset(obj_pos, ee_pos)
            return 0.0
        d_obj = np.asarray(obj_pos, dtype=np.float64) - self._prev_obj_pos
        d_ee = np.asarray(ee_pos, dtype=np.float64) - self._prev_ee_pos
        v_rel = float(np.linalg.norm(d_obj - d_ee))
        dW = abs(contact_force) * v_rel
        self._accumulated_work += dW
        self._prev_obj_pos = np.asarray(obj_pos, dtype=np.float64)
        self._prev_ee_pos = np.asarray(ee_pos, dtype=np.float64)
        return dW

    def finalize(self) -> Dict[str, float]:
        return {"grasp_work_J": float(self._accumulated_work)}


# ===========================================================================
# Recovery / reversibility (elastic vs plastic deformation)
# ===========================================================================

@dataclass
class RecoveryMonitor:
    """Measure how much of the deformation an object recovers after release.

    Procedure
    ---------
    1. ``snapshot_initial`` is called once at episode start, after
       mj_forward but *before* any contact happens.  It records the
       baseline shape of the object.

    2. ``snapshot_at_release`` is called when the gripper opens the
       fingers, recording the maximally-deformed shape under load.

    3. ``snapshot_after_settle`` is called after a settling delay
       (e.g. 200 physics steps), recording the post-release shape.

    4. ``finalize()`` returns

           recovery_ratio = (V_after − V_release) / (V_initial − V_release)

       which is 1.0 for fully elastic objects (full shape recovery) and
       0.0 for fully plastic ones (deformation is permanent).

    Negative values indicate the object expanded *past* its original
    volume on release (rare, can happen with sealed-air objects like
    chips bags).  We clamp them at 0.
    """

    _v_initial: Optional[float] = None
    _v_release: Optional[float] = None
    _v_after: Optional[float] = None

    @staticmethod
    def _convex_volume(pts: np.ndarray) -> float:
        try:
            from scipy.spatial import ConvexHull
            return float(ConvexHull(pts).volume)
        except Exception:
            mn, mx = pts.min(axis=0), pts.max(axis=0)
            return float(np.prod(np.maximum(mx - mn, 1e-9)))

    def snapshot_initial(self, vertices: np.ndarray) -> None:
        self._v_initial = self._convex_volume(np.asarray(vertices))
        self._v_release = None
        self._v_after = None

    def snapshot_at_release(self, vertices: np.ndarray) -> None:
        self._v_release = self._convex_volume(np.asarray(vertices))

    def snapshot_after_settle(self, vertices: np.ndarray) -> None:
        self._v_after = self._convex_volume(np.asarray(vertices))

    def finalize(self) -> Dict[str, float]:
        if self._v_initial is None:
            return {
                "v_initial_m3": 0.0, "v_release_m3": 0.0, "v_after_m3": 0.0,
                "recovery_ratio": 0.0, "permanent_deformation_ratio": 0.0,
            }
        v0 = self._v_initial
        v_rel = self._v_release if self._v_release is not None else v0
        v_aft = self._v_after if self._v_after is not None else v_rel

        deformation_at_release = max(v0 - v_rel, 0.0)
        deformation_after = max(v0 - v_aft, 0.0)

        if deformation_at_release < 1e-9:
            recovery = 1.0
            permanent = 0.0
        else:
            recovery = float(np.clip(
                1.0 - deformation_after / deformation_at_release, 0.0, 1.0
            ))
            permanent = float(deformation_after / max(v0, 1e-9))

        return {
            "v_initial_m3": float(v0),
            "v_release_m3": float(v_rel),
            "v_after_m3": float(v_aft),
            "recovery_ratio": recovery,
            "permanent_deformation_ratio": permanent,
        }


# ===========================================================================
# Shake robustness test
# ===========================================================================

@dataclass
class ShakeRobustnessConfig:
    """Configuration for the post-lift shake test."""
    accelerations_m_per_s2: List[float] = field(
        default_factory=lambda: [1.0, 2.0, 4.0, 8.0, 16.0]
    )
    duration_per_level_steps: int = 200
    direction: Tuple[float, float, float] = (1.0, 0.0, 0.0)  # initial test axis
    contact_loss_threshold: float = 0.1  # N below this we consider it lost


@dataclass
class ShakeRobustnessReport:
    """Output of a shake test."""
    max_survived_acceleration: float = 0.0
    failed_at_level: Optional[float] = None
    levels_tested: int = 0


class ShakeRobustnessTest:
    """Probe grasp stability by sweeping external acceleration after lift.

    Usage pattern
    -------------
    The test is a *separate procedure* run after the main pick-and-place
    succeeds.  Caller is responsible for actually applying the force in
    the simulation; this class just bookkeeps which levels have been
    tested and at which one the grasp failed.

    See ``ShakeRobustnessTest.example_loop`` in the docstring below for a
    sketch of how to plug it into the existing state machine — pulling
    in actual MuJoCo would create a hard dependency, so we keep the
    helper as pseudo-code in the docstring.

    Why this design
    ---------------
    DefGraspSim Section III-D describes a similar protocol:  apply
    increasing accelerations to the gripper until contact is lost, then
    report the breakdown threshold as the linear/angular instability
    metric.  Our implementation is a faithful adaptation to MuJoCo
    flex objects, with the added wrinkle that contact is now detected
    via our composite ``in_contact`` flag (touch sensor or contact
    aggregation), not by checking pose drift.
    """

    def __init__(self, config: Optional[ShakeRobustnessConfig] = None):
        self.config = config or ShakeRobustnessConfig()
        self._report = ShakeRobustnessReport()

    def reset(self) -> None:
        self._report = ShakeRobustnessReport()

    def declare_survived(self, acceleration: float) -> None:
        """Record that a level passed without losing contact."""
        self._report.levels_tested += 1
        self._report.max_survived_acceleration = max(
            self._report.max_survived_acceleration, float(acceleration)
        )

    def declare_failed(self, acceleration: float) -> None:
        """Record that the grasp lost contact at this level."""
        self._report.levels_tested += 1
        self._report.failed_at_level = float(acceleration)

    def finalize(self) -> Dict[str, float]:
        r = self._report
        return {
            "shake_max_survived_acc": r.max_survived_acceleration,
            "shake_failed_at_acc": (
                r.failed_at_level if r.failed_at_level is not None else -1.0
            ),
            "shake_levels_tested": int(r.levels_tested),
        }

    # -- pseudo-code for the actual driver loop ---------------------------
    # (lives in pick_mink.py; reproduced here for clarity)
    EXAMPLE = """
    test = ShakeRobustnessTest()
    for acc in test.config.accelerations_m_per_s2:
        # Apply external acceleration to the gripper body for N steps:
        force = mass_of_held_object * acc
        for _ in range(test.config.duration_per_level_steps):
            data.xfrc_applied[ee_body_id, :3] = direction * force
            mujoco.mj_step(model, data)
            if force_sensor.measure(data).total_force < threshold:
                test.declare_failed(acc)
                return test.finalize()
        test.declare_survived(acc)
    return test.finalize()
    """


# ===========================================================================
# Convenience: aggregate everything into one record
# ===========================================================================

def empty_extended_metrics() -> Dict[str, float]:
    """Initial value of an extended-metrics dict (used by MetricsLogger
    to write CSV headers consistently even when a metric is disabled).
    """
    out: Dict[str, float] = {}
    out.update(SlipMonitor().finalize())
    out.update(JerkMonitor().finalize())
    out.update(WorkMonitor().finalize())
    out.update(RecoveryMonitor().finalize())
    out.update(ShakeRobustnessTest().finalize())
    return out
