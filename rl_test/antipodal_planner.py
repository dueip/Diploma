"""
antipodal_planner.py
====================

Sampling-based antipodal grasp planner — a stronger classical baseline
than the PCA heuristic in `grasp_planner.py`.

Background
----------
A *parallel-jaw* grasp consists of two contacts.  In Nguyen's classical
formulation [Nguyen, 1988], the pair (p₁, p₂) is *antipodal* if the line
connecting the contacts lies inside both friction cones at the contact
points.  Concretely, with surface normals n̂₁ and n̂₂, friction coefficient
μ, and friction half-angle θ_f = arctan(μ):

    cos θ_f · ‖p̂₁₂‖ ≤  p̂₁₂ · n̂₁
    cos θ_f · ‖p̂₂₁‖ ≤  p̂₂₁ · n̂₂

where p̂₁₂ = p₂ − p₁ is the line from contact 1 to contact 2.

If both inequalities hold, the contacts can resist any external wrench
without slipping (within the friction cone limits).  Sampling pairs of
points from the surface and checking this condition is the most basic
form of analytical grasp planning.  It's the algorithm GraspIt!
[Miller & Allen, 2004] uses internally; Dex-Net [Mahler et al., 2017]
extends it to point clouds with a noise model.

For deformable objects this is *approximate* — true antipodal points
shift as the object deforms.  We compute the condition once on the
initial vertex cloud and pick the best resulting candidate, then apply
the same approach as the PCA planner: hover above, descend, close.

Quality metric
--------------
For each valid candidate we compute the normalised Ferrari-Canny radius
of the friction cone-bounded wrench space.  For a parallel-jaw two-finger
grasp this simplifies to:

    Q = sin θ_f · min(‖p̂₁₂ · n̂₁‖, ‖p̂₂₁ · n̂₂‖)

Larger Q = the grasp can resist more external disturbance before sliding.
The planner picks the candidate with the largest Q.

Limitations
-----------
* Surface normals from a tetrahedral flex are noisy — we estimate them
  by averaging the directions to nearby vertices in a small radius.
* No collision check between gripper body and surrounding scene.
* Quality metric is parallel-jaw specific; doesn't generalise to
  multi-finger hands.

For the thesis this planner serves as the canonical "stronger baseline"
to bracket where simple geometry (PCA) ends and where serious
sampling-based methods begin.  RL is then expected to beat *both*.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

import mink

from grasp_planner import GraspPose


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _estimate_normal(point: np.ndarray, vertices: np.ndarray,
                     k: int = 12) -> np.ndarray:
    """Approximate surface normal at `point` from nearby vertices.

    Uses PCA on the k nearest neighbours: the eigenvector with the
    smallest eigenvalue of the local covariance matrix is the normal
    direction.  Sign is fixed to point outward from the centroid of
    the full cloud.
    """
    diffs = vertices - point
    d2 = (diffs * diffs).sum(axis=1)
    nn_idx = np.argpartition(d2, min(k, len(d2) - 1))[:k]
    local = vertices[nn_idx]
    local_centered = local - local.mean(axis=0)
    cov = local_centered.T @ local_centered
    eigvals, eigvecs = np.linalg.eigh(cov)
    normal = eigvecs[:, 0]   # smallest eigenvalue
    # Orient outward
    centroid = vertices.mean(axis=0)
    if np.dot(normal, point - centroid) < 0:
        normal = -normal
    n = np.linalg.norm(normal)
    return normal / n if n > 1e-9 else np.array([1.0, 0.0, 0.0])


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

@dataclass
class AntipodalParams:
    """Configuration for antipodal grasp sampling."""
    n_samples: int = 200                # pairs sampled per call
    friction_coefficient: float = 0.5   # μ
    max_finger_width: float = 0.08      # m, gripper opening limit
    min_finger_width: float = 0.005     # m, gripper closure limit
    hover_offset_z: float = -0.06        # m above grasp midpoint
    rng_seed: Optional[int] = None


class AntipodalGraspPlanner:
    """Sample-based antipodal grasp planner for flex objects.

    Workflow on each call to ``plan(vertices)``:

    1. Sample N random pairs of vertices.
    2. For each pair, estimate surface normals.
    3. Reject pairs whose connecting line falls outside either friction
       cone, or whose distance is outside the gripper's reach.
    4. Score the remaining pairs by Ferrari-Canny radius (parallel-jaw
       form, see module docstring).
    5. Pick the best.  If none pass, return a fallback pose at the
       centroid (low confidence).

    Returns a :class:`GraspPose` compatible with the PCA planner's
    output, so downstream callers (dom_env.py, pick_mink.py) need no
    modification to switch planners.
    """

    def __init__(self, params: Optional[AntipodalParams] = None):
        self.p = params or AntipodalParams()
        self._rng = np.random.default_rng(self.p.rng_seed)

    def _ferrari_canny_q(self, p1: np.ndarray, p2: np.ndarray,
                         n1: np.ndarray, n2: np.ndarray,
                         mu: float) -> float:
        """Parallel-jaw quality metric.  Larger = better grasp."""
        line = p2 - p1
        d = float(np.linalg.norm(line))
        if d < 1e-9:
            return -1.0
        line_hat = line / d
        # Friction cone half-angle
        theta_f = float(np.arctan(mu))
        cos_tf = float(np.cos(theta_f))
        sin_tf = float(np.sin(theta_f))

        # Antipodal alignment: how aligned is the line with each normal?
        align1 = float(np.dot(-line_hat, n1))    # at p1, normal points outward
        align2 = float(np.dot(line_hat, n2))     # at p2

        if align1 < cos_tf or align2 < cos_tf:
            return -1.0  # outside friction cone — reject

        # Quality = how deep inside the friction cone we are
        return sin_tf * min(align1, align2)

    def plan(self, vertices: np.ndarray) -> GraspPose:
        if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] < 12:
            raise ValueError(
                f"Need a (N>=12, 3) vertex cloud; got shape {vertices.shape}"
            )

        centroid = vertices.mean(axis=0)
        n_v = vertices.shape[0]
        mu = self.p.friction_coefficient

        # Sample candidate pairs
        idx_a = self._rng.integers(0, n_v, size=self.p.n_samples)
        idx_b = self._rng.integers(0, n_v, size=self.p.n_samples)

        best_q = -1.0
        best: Optional[Tuple[np.ndarray, np.ndarray, np.ndarray]] = None
        n_eval = 0

        for i, j in zip(idx_a, idx_b):
            if i == j:
                continue
            p1 = vertices[i]
            p2 = vertices[j]
            d = float(np.linalg.norm(p2 - p1))
            if not (self.p.min_finger_width <= d <= self.p.max_finger_width):
                continue
            n1 = _estimate_normal(p1, vertices)
            n2 = _estimate_normal(p2, vertices)
            q = self._ferrari_canny_q(p1, p2, n1, n2, mu)
            n_eval += 1
            if q > best_q:
                best_q = q
                best = (p1, p2, p2 - p1)

        if best is None:
            # Fallback: top-down grasp at centroid
            return GraspPose(
                position=centroid + np.array([0.0, 0.0, self.p.hover_offset_z]),
                rotation=(mink.SO3.from_y_radians(np.pi)
                          @ mink.SO3.from_z_radians(np.pi / 2.0)),
                yaw=0.0,
                short_axis=np.array([1.0, 0.0, 0.0]),
                width_estimate=self.p.max_finger_width,
                confidence=0.0,
            )

        p1, p2, line = best
        midpoint = 0.5 * (p1 + p2)
        line_xy = np.array([line[0], line[1], 0.0])
        line_xy_n = float(np.linalg.norm(line_xy))
        if line_xy_n < 1e-6:
            # purely vertical pair — shouldn't happen given finger geometry
            yaw = 0.0
            short_axis = np.array([1.0, 0.0, 0.0])
        else:
            line_xy /= line_xy_n
            yaw = float(np.arctan2(line_xy[1], line_xy[0]))
            short_axis = line_xy

        # Confidence ≈ Q / max-possible-Q (Q peaks at sin(45°) ≈ 0.707 for μ=1)
        max_q = float(np.sin(np.arctan(mu)))
        confidence = float(np.clip(best_q / max_q, 0.0, 1.0)) if max_q > 0 else 0.0

        rotation = (mink.SO3.from_y_radians(np.pi)
                    @ mink.SO3.from_z_radians(yaw + np.pi / 2.0))

        return GraspPose(
            position=midpoint + np.array([0.0, 0.0, self.p.hover_offset_z]),
            rotation=rotation,
            yaw=yaw,
            short_axis=short_axis,
            width_estimate=float(np.linalg.norm(line)),
            confidence=confidence,
        )


# ---------------------------------------------------------------------------
# CLI sanity check
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    rng = np.random.default_rng(0)
    n = 400
    # X-elongated, Y-narrow, Z-flat ellipsoid (chips-bag-like)
    xs = rng.uniform(-0.06, 0.06, n)
    ys = rng.uniform(-0.025, 0.025, n)
    zs = rng.uniform(-0.01, 0.01, n)
    cloud = np.column_stack([xs, ys, zs]) + np.array([0.3, 0.0, 0.10])

    planner = AntipodalGraspPlanner(AntipodalParams(n_samples=500, rng_seed=0))
    pose = planner.plan(cloud)
    print(f"position    = {pose.position}")
    print(f"yaw         = {np.degrees(pose.yaw):+.1f}° "
          f"(expect ±90° — short axis is Y)")
    print(f"width est.  = {pose.width_estimate * 1000:.1f} mm")
    print(f"confidence  = {pose.confidence:.2f}")
