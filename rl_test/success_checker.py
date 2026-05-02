"""
success_checker.py
==================

Composite success criterion for the deformable-object pick-and-place task.

Following Section 2.6.2 of the thesis, an episode succeeds iff *all four*
binary subcomponents are satisfied:

    success = reached  AND  intact  AND  lifted  AND  held

* ``reached`` — object centroid is within `target_radius` of `target_xy_z`.
* ``intact`` — no compression metric exceeded its damage threshold during the
  whole episode (sticky flag).
* ``lifted`` — object centroid was at least `min_lift_height` above the table
  at some point during the episode (sticky flag).
* ``held``   — finger pads remained in contact with the object for at least
  `hold_steps` consecutive physics steps while ``reached`` was true.

The decomposition makes failure modes diagnosable: when running 200 episodes
and only 45 succeed, we can split the 155 failures by which subcomponent went
false (see thesis Section 2.9 — Analysis).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional

import numpy as np

from compression_monitor import CompressionMonitor
from force_sensing import GripForceSensor


@dataclass
class SuccessConfig:
    target_xyz: np.ndarray = field(
        default_factory=lambda: np.array([0.5, 0.5, 0.50])
    )
    target_radius: float = 0.10        # m, allowed XY radius around target
    min_lift_height: float = 0.50      # m, world-frame Z to count as "lifted"
    hold_steps: int = 20               # physics steps of continuous contact required
    contact_force_threshold: float = 0.1  # N, below which we ignore micro-contacts


@dataclass
class SuccessReport:
    success: bool
    reached: bool
    intact: bool
    lifted: bool
    held: bool
    in_contact: bool
    object_xyz: np.ndarray
    dist_to_target_xy: float
    height: float


class SuccessChecker:
    """Stateful success monitor; call `update(...)` every physics step."""

    def __init__(
        self,
        compression: CompressionMonitor,
        force_sensor: GripForceSensor,
        config: Optional[SuccessConfig] = None,
    ):
        self.compression = compression
        self.force_sensor = force_sensor
        self.cfg = config or SuccessConfig()

        # sticky-bit episode state
        self._lifted_once = False
        self._intact = True
        self._consecutive_hold = 0

    # ---- helpers ----------------------------------------------------------

    def _object_centroid(self, data) -> np.ndarray:
        # Same definition as CompressionMonitor: mean of flex vertices.
        return data.flexvert_xpos[self.compression.vert_slice].mean(axis=0)

    # ---- public API -------------------------------------------------------

    def reset(self) -> None:
        self._lifted_once = False
        self._intact = True
        self._consecutive_hold = 0

    def update(self, data, compression_metrics: Dict[str, float]) -> SuccessReport:
        cfg = self.cfg
        obj = self._object_centroid(data)

        dist_xy = float(np.linalg.norm(obj[:2] - cfg.target_xyz[:2]))
        reached = dist_xy < cfg.target_radius

        # Sticky lifted: once true, stays true for the rest of the episode.
        if obj[2] > cfg.min_lift_height:
            self._lifted_once = True

        # Sticky intact: once damaged, stays damaged.
        if compression_metrics.get("is_crushed", False):
            self._intact = False

        # Held — need continuous contact while in target zone.
        contact = self.force_sensor.measure(data)
        in_contact = contact.total_force > cfg.contact_force_threshold
        if reached and in_contact:
            self._consecutive_hold += 1
        else:
            # quick reset on contact loss; allows transient micro-slips
            self._consecutive_hold = max(0, self._consecutive_hold - 2)
        held = self._consecutive_hold >= cfg.hold_steps

        success = reached and self._intact and self._lifted_once and held

        return SuccessReport(
            success=success,
            reached=reached,
            intact=self._intact,
            lifted=self._lifted_once,
            held=held,
            in_contact=in_contact,
            object_xyz=obj,
            dist_to_target_xy=dist_xy,
            height=float(obj[2]),
        )
