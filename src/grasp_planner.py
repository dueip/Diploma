"""
grasp_planner.py
================

Geometry-based grasp pose selection for deformable objects.

The original code grabbed the *highest vertex* of the flex object and
approached it with a fixed end-effector orientation.  That works for
objects whose top is also a sensible grasp point (the chips bag lying
flat) but fails on rolls, bananas, plush toys, anything whose top happens
to be a poor handle.

This module implements a principal-component-based heuristic that
generalises across object shapes.  Given the current vertex cloud of a
flex object it returns:

    - a target Cartesian position for the gripper centre,
    - a target orientation aligned so that the fingers close along the
      object's short axis (the direction of smallest extent),
    - optionally an opening width in metres.

Conceptually:

    1. Compute the mean μ of the vertex positions (the centroid).
    2. Compute the covariance matrix and its eigendecomposition.
    3. The eigenvector with the *smallest* eigenvalue points along the
       object's short axis — this is the natural direction for the
       fingers to close.
    4. The eigenvector with the *largest* eigenvalue points along the
       long axis — the gripper approaches roughly perpendicular to it
       so the fingers straddle the object.

The output rotation is always a "top-down" approach (gripper Z-axis points
down), but the yaw is chosen by PCA.  Picking arbitrary 6-DoF orientations
is a separate problem and out of scope here — see the discussion at the
top of the project README.

This is a classical heuristic with well-known limitations:

* It assumes a roughly graspable shape with at least mild anisotropy.
  Spherical or cubic objects get degenerate eigendecompositions; the
  fallback in that case is the unmodified top-down grasp.
* It uses only geometry; it does not consider mass distribution, friction
  or surface normals.

These limitations are acceptable for the "skill-chaining" RL setup in
this project: the planner picks a sensible *initial* approach, the RL
policy refines force and micro-position during the actual grasp.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

import mink


# ---------------------------------------------------------------------------
# Output container
# ---------------------------------------------------------------------------

@dataclass
class GraspPose:
    """One candidate pose for the gripper to assume before closing.

    Attributes
    ----------
    position : (3,) ndarray
        Final grasp position — where the gripper should be when the
        fingers begin to close.  For an object lying flat, this is at
        the height of the object's *centroid* (so the fingers straddle
        the object), not above it.
    hover_position : (3,) ndarray
        Pre-grasp hover position, well above ``position``.  The state
        machine should fly here first (with open gripper), then descend
        slowly to ``position`` before closing.  Splitting these two
        prevents the EE from crushing flat objects on first contact.
    rotation : mink.SO3
        Desired gripper orientation.  Always top-down here (Z-axis points
        toward the object).
    yaw : float
        The yaw angle (rotation about world Z) chosen by the planner,
        in radians.  Useful for logging and for RL action enrichment.
    short_axis : (3,) ndarray
        World-frame unit vector along which the fingers will close.
    width_estimate : float
        Estimated object diameter along the short axis, in metres.
        The gripper opening should be at least this wide.
    object_height : float
        Vertical extent (Z-range) of the vertex cloud.  The state
        machine uses this to decide how far to descend during the
        approach.
    confidence : float
        A 0–1 score indicating how trustworthy the planner thinks its
        choice is.  Low confidence ≈ degenerate eigendecomposition
        (e.g. spherical object); the RL policy may want to compensate
        with extra exploration.
    """
    position: np.ndarray
    rotation: "mink.SO3"
    yaw: float
    short_axis: np.ndarray
    width_estimate: float
    confidence: float
    hover_position: np.ndarray = None  # type: ignore[assignment]
    object_height: float = 0.05

    def __post_init__(self):
        # If only `position` was provided (legacy callers), generate
        # `hover_position` 8 cm above it so old code paths keep working.
        if self.hover_position is None:
            self.hover_position = self.position + np.array([0.0, 0.0, 0.08])


# ---------------------------------------------------------------------------
# Planner
# ---------------------------------------------------------------------------

class PCAGraspPlanner:
    """Pick a grasp pose from a vertex cloud using PCA on object geometry.

    Parameters
    ----------
    hover_offset_z :
        Vertical offset added to the centroid when computing the
        *hover* position (the high pre-grasp pose).  Positive = approach
        from above.
    finger_offset_above_centroid :
        Vertical offset added to the centroid when computing the *grasp*
        position (the height where the fingers begin to close).  Positive
        values keep the pads above the object equator — good for flat
        objects on a table where dropping below the centroid would put
        the pads through the table top.
    safety_margin :
        Extra width (m) added to the estimated short-axis diameter when
        recommending a finger opening, to absorb tracking error.
    min_anisotropy :
        Minimum ratio between the smallest and largest singular value
        below which the planner reports low confidence (the object is
        "too round" for the heuristic to be informative).
    """

    def __init__(
        self,
        hover_offset_z: float = 0.08,
        finger_offset_above_centroid: float = 0.015,
        safety_margin: float = 0.01,
        min_anisotropy: float = 0.40,
    ):
        self.hover_offset_z = hover_offset_z
        self.finger_offset_above_centroid = finger_offset_above_centroid
        self.safety_margin = safety_margin
        self.min_anisotropy = min_anisotropy

    # ---- public API -------------------------------------------------------

    def plan(self, vertices: np.ndarray) -> GraspPose:
        """Plan a grasp from a (N, 3) vertex array.

        The array is assumed to be in world coordinates.  Returns a
        GraspPose; degenerate cases fall back to a default top-down grasp
        with confidence < 1.
        """
        if vertices.ndim != 2 or vertices.shape[1] != 3 or vertices.shape[0] < 4:
            raise ValueError(
                f"Need a (N>=4, 3) vertex cloud; got shape {vertices.shape}"
            )

        centroid = vertices.mean(axis=0)
        centered = vertices - centroid

        # Eigendecomposition of the covariance matrix; we use SVD on the
        # centered matrix because it is more numerically stable.
        # `s` are singular values in decreasing order; `vh` rows are the
        # right singular vectors (axes of the cloud, ordered long → short).
        try:
            _u, s, vh = np.linalg.svd(centered, full_matrices=False)
        except np.linalg.LinAlgError:
            return self._fallback_pose(centroid)

        if s[0] <= 1e-9:
            # Degenerate cloud (all points coincide)
            return self._fallback_pose(centroid)

        long_axis = vh[0]                 # largest extent
        mid_axis = vh[1]                  # middle extent
        short_axis = vh[2]                # smallest extent

        # Anisotropy ratio (1 = perfect sphere, 0 = perfectly flat).
        # We use s[2]/s[0]; large value = object is round; small = elongated.
        anisotropy = float(s[2] / s[0])
        confidence = float(np.clip(1.0 - anisotropy, 0.0, 1.0))

        # When the object is too round, fall back to a default approach
        # but still return what we computed (lets the caller log the
        # confidence).
        if anisotropy > (1.0 - self.min_anisotropy):
            short_axis = np.array([1.0, 0.0, 0.0])
            mid_axis = np.array([0.0, 1.0, 0.0])
            long_axis = np.array([0.0, 0.0, 1.0])
            confidence *= 0.5

        # The fingers can only close in the horizontal plane (the gripper
        # approaches top-down).  Choose, between the three PCA axes, the
        # one whose horizontal projection is most informative about the
        # object's narrow direction.  Order of preference:
        #   1. PCA-short  if it has appreciable horizontal component;
        #   2. PCA-mid    next (handles the common "object lies flat" case
        #                 where PCA-short = world Z);
        #   3. perpendicular to PCA-long as a last resort.
        def _xy(v):
            xy = np.array([v[0], v[1], 0.0])
            return xy, float(np.linalg.norm(xy))

        # Threshold: any axis whose horizontal length is < 30% of the
        # original 3D vector length is "too vertical" to be useful.
        TOO_VERTICAL = 0.3

        short_xy, short_n = _xy(short_axis)
        if short_n >= TOO_VERTICAL:
            short_axis_xy = short_xy / short_n
        else:
            mid_xy, mid_n = _xy(mid_axis)
            if mid_n >= TOO_VERTICAL:
                short_axis_xy = mid_xy / mid_n
                confidence *= 0.85   # mid axis is less informative than short
            else:
                # Both PCA-short and PCA-mid are vertical (very unusual).
                # Use a perpendicular to PCA-long projected to XY.
                in_plane = np.array([long_axis[1], -long_axis[0], 0.0])
                ip_n = np.linalg.norm(in_plane)
                short_axis_xy = (in_plane / ip_n if ip_n > 1e-6
                                 else np.array([1.0, 0.0, 0.0]))
                confidence *= 0.6

        # Yaw is the angle of the short axis in the XY plane.
        yaw = float(np.arctan2(short_axis_xy[1], short_axis_xy[0]))

        # Width estimate = projection extent along short axis.
        projections = centered @ short_axis_xy
        width = float(projections.max() - projections.min()) + self.safety_margin

        # Object's vertical extent — used by the state machine to decide
        # how far to descend.
        object_height = float(vertices[:, 2].max() - vertices[:, 2].min())

        # Two-stage approach geometry:
        #   * hover_position: well above the object — safe to fly to with
        #     the current arm IK at moderate gain;
        #   * position (the actual grasp pose): at the height of the
        #     object's centroid Z, plus a small "finger offset" so the
        #     finger pads end up alongside the object, not above it.
        #
        # For a flat object lying on the table, this puts the gripper
        # mid-height of the object — fingers wrap around its sides
        # rather than pressing down through its top.  For a tall object,
        # this puts the gripper near the equator of the cloud.
        grasp_z = float(centroid[2] + self.finger_offset_above_centroid)
        grasp_position = np.array([centroid[0], centroid[1], grasp_z])
        hover_position = grasp_position + np.array([0.0, 0.0, self.hover_offset_z])

        # Rotation: gripper Z down (so palm faces the object), gripper X
        # aligned with the short axis (so the fingers close along it).
        rotation = (mink.SO3.from_y_radians(np.pi)
                    @ mink.SO3.from_z_radians(yaw + np.pi / 2.0))

        return GraspPose(
            position=grasp_position,
            hover_position=hover_position,
            rotation=rotation,
            yaw=yaw,
            short_axis=short_axis_xy,
            width_estimate=width,
            object_height=object_height,
            confidence=confidence,
        )

    # ---- internals --------------------------------------------------------

    def _fallback_pose(self, centroid: np.ndarray) -> GraspPose:
        """Default top-down approach when PCA is uninformative."""
        grasp_position = centroid + np.array([0.0, 0.0, 0.005])
        hover_position = grasp_position + np.array([0.0, 0.0, self.hover_offset_z])
        return GraspPose(
            position=grasp_position,
            hover_position=hover_position,
            rotation=(mink.SO3.from_y_radians(np.pi)
                      @ mink.SO3.from_z_radians(np.pi / 2.0)),
            yaw=0.0,
            short_axis=np.array([1.0, 0.0, 0.0]),
            width_estimate=0.06,
            object_height=0.05,
            confidence=0.0,
        )


# ---------------------------------------------------------------------------
# Quick demo / debugging
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    # Sanity check: a horizontal ellipsoid 0.10 × 0.04 × 0.03 along (x, y, z)
    rng = np.random.default_rng(0)
    n = 200
    xs = rng.uniform(-0.05, 0.05, n)
    ys = rng.uniform(-0.02, 0.02, n)
    zs = rng.uniform(-0.015, 0.015, n)
    cloud = np.column_stack([xs, ys, zs])
    cloud += np.array([0.3, 0.0, 0.10])  # offset to a typical scene location

    planner = PCAGraspPlanner()
    pose = planner.plan(cloud)
    print(f"position    = {pose.position}")
    print(f"yaw         = {np.degrees(pose.yaw):+.1f}°")
    print(f"short axis  = {pose.short_axis}")
    print(f"width est.  = {pose.width_estimate * 1000:.1f} mm")
    print(f"confidence  = {pose.confidence:.2f}")
    print()
    print("Expected:  short axis along Y (the 0.04-wide direction),")
    print("           yaw close to 90° (or -90°).")
