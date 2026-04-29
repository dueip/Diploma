"""
compression_monitor.py
======================

Quantitative monitoring of deformable-object compression in MuJoCo.

The implementation adapts the deformation, strain-energy and damage-detection
metrics proposed in DefGraspSim [Huang et al., RA-L 2022] to MuJoCo's `flex`
representation of deformable bodies (used by the chips bag in this project).

Three metrics are produced per simulation step:

* `volume_loss`       — global compression (relative loss of convex-hull volume).
* `max_local_strain`  — worst local sinking of any vertex toward the centroid.
* `strain_energy`     — sum of squared edge-length deviations, weighted by
                        the flex elasticity (proxy for elastic potential energy).

The user supplies the *name* of the flex (e.g. "pack" in chipsmodel.xml) and
two damage thresholds; everything else is resolved automatically from the model.

Usage
-----
    monitor = CompressionMonitor(model, "pack",
                                 crush_threshold=0.20,
                                 strain_threshold=0.40)
    mujoco.mj_forward(model, data)         # populate flexvert_xpos
    monitor.reset(data)                    # capture rest state
    ...
    metrics = monitor.step(data)           # call every physics step
    if metrics["is_crushed"]:
        ...
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional

import numpy as np
import mujoco

try:
    from scipy.spatial import ConvexHull
    _HAS_SCIPY = True
except Exception:  # pragma: no cover
    _HAS_SCIPY = False


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _flex_id(model: mujoco.MjModel, name: str) -> int:
    """Resolve flex id by name, raising a clear error if absent."""
    flex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, name)
    if flex_id >= 0:
        return flex_id
    names = [
        mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_FLEX, i) or f"<flex {i}>"
        for i in range(model.nflex)
    ]
    raise ValueError(
        f"Flex '{name}' not found in model. Available flexes: {names}"
    )


def _vertex_slice(model: mujoco.MjModel, flex_id: int) -> slice:
    """Index range into data.flexvert_xpos belonging to one flex."""
    start = int(model.flex_vertadr[flex_id])
    count = int(model.flex_vertnum[flex_id])
    return slice(start, start + count)


def _edge_slice(model: mujoco.MjModel, flex_id: int) -> Optional[slice]:
    """Index range into model.flex_edge belonging to one flex (if defined)."""
    if not hasattr(model, "flex_edgeadr") or model.flex_edgeadr.size == 0:
        return None
    start = int(model.flex_edgeadr[flex_id])
    count = int(model.flex_edgenum[flex_id])
    if count <= 0:
        return None
    return slice(start, start + count)


def _convex_volume(points: np.ndarray) -> float:
    """Convex-hull volume; falls back to bounding-box volume on failure."""
    if _HAS_SCIPY and points.shape[0] >= 4:
        try:
            return float(ConvexHull(points).volume)
        except Exception:
            pass
    mn, mx = points.min(axis=0), points.max(axis=0)
    return float(np.prod(np.maximum(mx - mn, 1e-9)))


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

@dataclass
class CompressionThresholds:
    """Per-object damage thresholds. Calibrate empirically (see thesis 2.6.4)."""
    crush_volume_loss: float = 0.20    # τ_volume
    crush_local_strain: float = 0.40   # τ_strain
    crush_strain_energy: float = 1.5   # τ_energy (units depend on flex stiffness)


class CompressionMonitor:
    """
    Tracks elastic deformation of one MuJoCo flex object.

    Parameters
    ----------
    model :
        Compiled MuJoCo model.
    flex_name :
        Name attribute of the `<flexcomp>` (e.g. "pack").
    thresholds :
        Damage thresholds; defaults are conservative for a chips-bag-like
        flex with Young's modulus ~1e3 Pa.
    edge_stiffness :
        Spring constant used in the strain-energy proxy. If None, a value
        derived from the flex's Young's modulus is used (plausible
        approximation, not a continuum-mechanics solution).
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        flex_name: str,
        thresholds: Optional[CompressionThresholds] = None,
        edge_stiffness: Optional[float] = None,
    ):
        self.model = model
        self.flex_name = flex_name
        self.flex_id = _flex_id(model, flex_name)
        self.vert_slice = _vertex_slice(model, self.flex_id)
        self.edge_slice = _edge_slice(model, self.flex_id)
        self.thresholds = thresholds or CompressionThresholds()

        # Default edge stiffness: rough derivation from Young's modulus.
        # Note: this is a proxy, not a calibrated continuum model.
        if edge_stiffness is None:
            # young modulus is stored per flex
            E = float(model.flex_young[self.flex_id]) if hasattr(model, "flex_young") else 1e3
            edge_stiffness = max(E * 1e-3, 1.0)
        self.edge_stiffness = float(edge_stiffness)

        # rest-state buffers (populated by reset())
        self._rest_pos: Optional[np.ndarray] = None
        self._rest_centroid: Optional[np.ndarray] = None
        self._rest_radii: Optional[np.ndarray] = None
        self._rest_volume: Optional[float] = None
        self._rest_edge_lengths: Optional[np.ndarray] = None
        self._edge_pairs: Optional[np.ndarray] = None  # (M, 2) int

    # ---- helpers ----------------------------------------------------------

    def _read_positions(self, data: mujoco.MjData) -> np.ndarray:
        return data.flexvert_xpos[self.vert_slice].copy()

    def _read_edge_pairs(self) -> Optional[np.ndarray]:
        if self.edge_slice is None or not hasattr(self.model, "flex_edge"):
            return None
        edges = self.model.flex_edge[self.edge_slice]
        if edges.size == 0:
            return None
        # edges are global vertex indices; convert to local
        edges = np.asarray(edges, dtype=np.int64).reshape(-1, 2)
        edges = edges - self.vert_slice.start
        return edges

    def _edge_lengths(self, positions: np.ndarray) -> Optional[np.ndarray]:
        if self._edge_pairs is None:
            return None
        diffs = positions[self._edge_pairs[:, 0]] - positions[self._edge_pairs[:, 1]]
        return np.linalg.norm(diffs, axis=1)

    # ---- public API -------------------------------------------------------

    def reset(self, data: mujoco.MjData) -> None:
        """Capture current configuration as the rest (undeformed) state.

        Must be called *after* mj_forward so flexvert_xpos is up to date.
        """
        rest = self._read_positions(data)
        if rest.size == 0:
            raise RuntimeError(
                "flexvert_xpos is empty for flex "
                f"'{self.flex_name}'. Did you call mj_forward first?"
            )
        self._rest_pos = rest
        self._rest_centroid = rest.mean(axis=0)
        self._rest_radii = np.linalg.norm(rest - self._rest_centroid, axis=1)
        self._rest_volume = _convex_volume(rest)

        self._edge_pairs = self._read_edge_pairs()
        self._rest_edge_lengths = self._edge_lengths(rest)

    def step(self, data: mujoco.MjData) -> Dict[str, float]:
        """Compute all metrics for the current physics state.

        Returns a dict containing:
            volume_loss, mean_local_strain, max_local_strain,
            strain_energy, is_crushed (bool)
        """
        if self._rest_pos is None:
            raise RuntimeError("CompressionMonitor.reset() was not called")

        cur = self._read_positions(data)
        cur_centroid = cur.mean(axis=0)
        cur_radii = np.linalg.norm(cur - cur_centroid, axis=1)

        # --- global ---
        cur_volume = _convex_volume(cur)
        volume_loss = max(0.0, 1.0 - cur_volume / max(self._rest_volume, 1e-12))

        # --- local radial strain ---
        strain = np.clip(
            1.0 - cur_radii / (self._rest_radii + 1e-9), 0.0, None
        )
        mean_local_strain = float(strain.mean())
        max_local_strain = float(strain.max())

        # --- strain energy proxy ---
        strain_energy = 0.0
        cur_edges = self._edge_lengths(cur)
        if cur_edges is not None and self._rest_edge_lengths is not None:
            delta = cur_edges - self._rest_edge_lengths
            strain_energy = 0.5 * self.edge_stiffness * float((delta ** 2).sum())

        # --- damage flag (any single criterion triggers it) ---
        t = self.thresholds
        is_crushed = bool(
            volume_loss > t.crush_volume_loss
            or max_local_strain > t.crush_local_strain
            or strain_energy > t.crush_strain_energy
        )

        return {
            "volume_loss": float(volume_loss),
            "mean_local_strain": mean_local_strain,
            "max_local_strain": max_local_strain,
            "strain_energy": float(strain_energy),
            "is_crushed": is_crushed,
        }

    # ---- diagnostics ------------------------------------------------------

    @property
    def num_vertices(self) -> int:
        return int(self.model.flex_vertnum[self.flex_id])

    @property
    def num_edges(self) -> int:
        return 0 if self._edge_pairs is None else int(self._edge_pairs.shape[0])

    def describe(self) -> str:
        return (
            f"CompressionMonitor(flex='{self.flex_name}', "
            f"vertices={self.num_vertices}, edges={self.num_edges}, "
            f"rest_volume={self._rest_volume:.4e}, "
            f"k_edge={self.edge_stiffness:.2f})"
        )
