"""
success_checker.py
==================

Composite success criterion for the deformable-object pick-and-place task.

An episode succeeds only after the object has really been placed:

    success = reached AND intact AND lifted AND placed AND released AND stable

* ``reached`` is true when the object centroid is inside the target XY radius.
* ``intact`` is a sticky flag that turns false after crush/damage.
* ``lifted`` is a sticky flag that proves the object was lifted earlier.
* ``placed`` is true when the object bottom is back at table height.
* ``released`` is true when gripper-object force has dropped near zero.
* ``stable``/``held`` is true after the placed, released object stays nearly
  motionless for ``hold_steps`` consecutive physics steps.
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
    target_radius: float = 0.10
    min_lift_height: float = 0.50
    hold_steps: int = 20
    contact_force_threshold: float = 0.1
    table_top_z: float = 0.12
    placement_height_margin: float = 0.015
    stable_linear_speed: float = 0.01
    release_force_threshold: float = 0.5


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
    placed: bool = False
    stable: bool = False
    released: bool = False
    object_speed: float = 0.0
    bottom_height: float = 0.0


class SuccessChecker:
    """Stateful success monitor; call ``update(...)`` every physics step."""

    def __init__(
        self,
        compression: CompressionMonitor,
        force_sensor: GripForceSensor,
        config: Optional[SuccessConfig] = None,
    ):
        self.compression = compression
        self.force_sensor = force_sensor
        self.cfg = config or SuccessConfig()

        self._lifted_once = False
        self._intact = True
        self._consecutive_hold = 0
        self._prev_obj: Optional[np.ndarray] = None
        self._prev_time: Optional[float] = None

    def _object_vertices(self, data) -> np.ndarray:
        return data.flexvert_xpos[self.compression.vert_slice]

    def _object_centroid(self, data) -> np.ndarray:
        return self._object_vertices(data).mean(axis=0)

    def _object_bottom_z(self, data) -> float:
        return float(self._object_vertices(data)[:, 2].min())

    def reset(self) -> None:
        self._lifted_once = False
        self._intact = True
        self._consecutive_hold = 0
        self._prev_obj = None
        self._prev_time = None

    def update(self, data, compression_metrics: Dict[str, float]) -> SuccessReport:
        cfg = self.cfg
        obj = self._object_centroid(data)
        bottom_z = self._object_bottom_z(data)

        dist_xy = float(np.linalg.norm(obj[:2] - cfg.target_xyz[:2]))
        reached = dist_xy < cfg.target_radius

        if obj[2] > cfg.min_lift_height:
            self._lifted_once = True

        if compression_metrics.get("is_crushed", False):
            self._intact = False

        if self._prev_obj is None:
            object_speed = 0.0
        else:
            prev_time = float(data.time) if self._prev_time is None else self._prev_time
            dt = max(float(data.time) - float(prev_time), 1e-9)
            object_speed = float(np.linalg.norm(obj - self._prev_obj) / dt)
        self._prev_obj = obj.copy()
        self._prev_time = float(data.time)

        contact = self.force_sensor.measure(data)
        in_contact = contact.total_force > cfg.contact_force_threshold
        released = contact.total_force <= cfg.release_force_threshold

        placed = (
            reached
            and bottom_z <= cfg.table_top_z + cfg.placement_height_margin
            and obj[2] >= cfg.table_top_z - cfg.placement_height_margin
        )
        stable_now = object_speed <= cfg.stable_linear_speed

        if placed and released and stable_now:
            self._consecutive_hold += 1
        else:
            self._consecutive_hold = max(0, self._consecutive_hold - 2)
        stable = self._consecutive_hold >= cfg.hold_steps
        held = stable

        success = (
            reached and self._intact and self._lifted_once
            and placed and released and stable
        )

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
            placed=placed,
            stable=stable,
            released=released,
            object_speed=object_speed,
            bottom_height=bottom_z,
        )
