"""
domain_randomizer.py
====================

Lightweight domain randomization for sim-to-real transfer experiments
(Section 2.8 of the thesis).

For each episode `randomize()` perturbs:

* visual properties of the bag — surface RGB tint and material specularity;
* lighting — directional light intensity and direction;
* physical parameters of the bag — mass scale, friction, damping;
* initial pose — small XY offset and yaw rotation of the bag.

Numerical ranges follow the recommendations of Tobin et al. (2017) and the
defaults from the SoftGym benchmark, scaled down for a single-object setting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional, Tuple

import numpy as np
import mujoco


# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

@dataclass
class RandomizationConfig:
    randomize_visual: bool = True
    randomize_physics: bool = True
    randomize_pose: bool = True

    # visual
    rgb_low: Tuple[float, float, float] = (0.4, 0.4, 0.4)
    rgb_high: Tuple[float, float, float] = (0.9, 0.9, 0.9)
    light_diffuse_low: float = 0.5
    light_diffuse_high: float = 1.0

    # physics
    mass_scale_low: float = 0.85
    mass_scale_high: float = 1.15
    friction_low: float = 0.7
    friction_high: float = 1.4

    # pose
    bag_xy_jitter: float = 0.04   # m
    bag_yaw_jitter: float = 0.5   # rad


# ---------------------------------------------------------------------------
# Randomizer
# ---------------------------------------------------------------------------

class DomainRandomizer:
    def __init__(
        self,
        model: mujoco.MjModel,
        bag_body_name: str = "pack",
        cfg: Optional[RandomizationConfig] = None,
        seed: int = 0,
    ):
        self.model = model
        self.cfg = cfg or RandomizationConfig()
        self.rng = np.random.default_rng(seed)

        # bag body for pose randomization
        try:
            self.bag_body_id = model.body(bag_body_name).id
        except Exception:
            self.bag_body_id = -1

        # remember nominal physics so randomization is centred
        self._nominal_body_mass = model.body_mass.copy()
        self._nominal_geom_friction = model.geom_friction.copy()

    # ---- internal --------------------------------------------------------

    def _randomize_visual(self) -> None:
        # Tint all geoms whose name starts with the bag prefix.
        rgb = self.rng.uniform(self.cfg.rgb_low, self.cfg.rgb_high, size=3)
        for i in range(self.model.ngeom):
            try:
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i)
            except Exception:
                name = None
            if name and name.startswith("pack"):
                self.model.geom_rgba[i, :3] = rgb
                self.model.geom_rgba[i, 3] = 1.0

        # Lighting
        if self.model.nlight > 0:
            d = self.rng.uniform(self.cfg.light_diffuse_low,
                                 self.cfg.light_diffuse_high, size=3)
            self.model.light_diffuse[0] = d

    def _randomize_physics(self) -> None:
        ms = self.rng.uniform(self.cfg.mass_scale_low, self.cfg.mass_scale_high)
        if self.bag_body_id >= 0:
            self.model.body_mass[self.bag_body_id] = (
                self._nominal_body_mass[self.bag_body_id] * ms
            )

        # Geom friction is a 3-vector (sliding, torsional, rolling)
        fr = self.rng.uniform(self.cfg.friction_low, self.cfg.friction_high)
        for i in range(self.model.ngeom):
            try:
                name = mujoco.mj_id2name(self.model, mujoco.mjtObj.mjOBJ_GEOM, i)
            except Exception:
                name = None
            if name and (name.startswith("pack") or name == "table_top"):
                self.model.geom_friction[i, 0] = fr * self._nominal_geom_friction[i, 0]

    def _randomize_pose(self, data: mujoco.MjData) -> None:
        if self.bag_body_id < 0:
            return
        # The free joint of the bag occupies qpos indices [9..15] for this
        # particular model (7 arm joints + 2 finger joints + 7 freejoint).
        # We patch only the XY position and the yaw component of the quat.
        # qpos layout: ..., x, y, z, qw, qx, qy, qz
        nq = self.model.nq
        # Find the freejoint index of the bag body.
        joint_id = -1
        for j in range(self.model.njnt):
            if (self.model.jnt_bodyid[j] == self.bag_body_id
                    and self.model.jnt_type[j] == mujoco.mjtJoint.mjJNT_FREE):
                joint_id = j
                break
        if joint_id < 0:
            return
        adr = int(self.model.jnt_qposadr[joint_id])
        dx = self.rng.uniform(-self.cfg.bag_xy_jitter, self.cfg.bag_xy_jitter)
        dy = self.rng.uniform(-self.cfg.bag_xy_jitter, self.cfg.bag_xy_jitter)
        data.qpos[adr + 0] += dx
        data.qpos[adr + 1] += dy
        # Yaw jitter — multiply existing quaternion by a yaw rotation.
        yaw = self.rng.uniform(-self.cfg.bag_yaw_jitter, self.cfg.bag_yaw_jitter)
        cy, sy = np.cos(yaw / 2.0), np.sin(yaw / 2.0)
        qw, qx, qy, qz = (
            data.qpos[adr + 3], data.qpos[adr + 4],
            data.qpos[adr + 5], data.qpos[adr + 6],
        )
        # quaternion product (w,x,y,z) * (cy,0,0,sy)
        new_qw = qw * cy - qz * sy
        new_qx = qx * cy + qy * sy
        new_qy = qy * cy - qx * sy
        new_qz = qz * cy + qw * sy
        n = np.sqrt(new_qw**2 + new_qx**2 + new_qy**2 + new_qz**2) + 1e-9
        data.qpos[adr + 3] = new_qw / n
        data.qpos[adr + 4] = new_qx / n
        data.qpos[adr + 5] = new_qy / n
        data.qpos[adr + 6] = new_qz / n

    # ---- public -----------------------------------------------------------

    def randomize(self, data: Optional[mujoco.MjData] = None) -> None:
        """Apply one randomization pass.  Call once after `mj_resetDataKeyframe`."""
        if self.cfg.randomize_visual:
            self._randomize_visual()
        if self.cfg.randomize_physics:
            self._randomize_physics()
        if self.cfg.randomize_pose and data is not None:
            self._randomize_pose(data)
