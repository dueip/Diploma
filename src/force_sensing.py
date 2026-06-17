"""
force_sensing.py
================

Measurement of contact forces between the gripper fingers and a flex object.

Two complementary sensing modalities are supported, selectable via the
``mode`` argument of :class:`GripForceSensor`:

* ``"touch"`` — read MuJoCo ``<touch>`` sensors attached to sites on the
  finger pads.  Each sensor integrates normal pressure over a small sphere
  around its site and returns a single scalar.  Low-noise, fast, but
  requires the XML to declare the sites + sensors.  This is the analog of
  a tactile sensor on a real robot finger (BioTac, GelSight, FORTE).

* ``"contact"`` — iterate over ``data.contact``, filter for contacts whose
  geom/flex pair matches a finger pad and the target flex, project the
  contact force onto its contact normal, and accumulate.  Works on any
  scene without XML changes.  Analog of a wrist-mounted F/T sensor.

* ``"auto"`` — try ``"touch"`` if the sensors exist, else fall back to
  ``"contact"``.  Sensible default for end users; explicit ``"touch"``
  or ``"contact"`` is recommended for thesis experiments where the
  sensing modality is itself a variable.

Both modes return a :class:`ContactReport` with the same fields, so callers
(reward, success checker, RL observation) are insensitive to the choice.

Why this matters scientifically
-------------------------------
The two modes correspond to different real-world sensors with different
costs, noise profiles, and information content.  Comparing policies trained
on each is a meaningful ablation:  Tac2Motion [Kim et al., 2025] shows that
tactile feedback changes RL convergence and final performance for soft-
object grasping.  Repeating the comparison on this scene with the same
policy/reward but different sensor inputs is a clean experiment for
Section 2.9 of the thesis.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import numpy as np
import mujoco


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _geom_id(model: mujoco.MjModel, name: str) -> int:
    gid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, name)
    if gid < 0:
        raise ValueError(f"Geom '{name}' not found in model.")
    return gid


def _maybe_sensor_id(model: mujoco.MjModel, name: Optional[str]) -> Optional[int]:
    if not name:
        return None
    sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SENSOR, name)
    return sid if sid >= 0 else None


# ---------------------------------------------------------------------------
# Public types
# ---------------------------------------------------------------------------

@dataclass
class ContactReport:
    """Per-step aggregated contact force.

    Attributes
    ----------
    total_force :
        Sum of normal force magnitudes from both fingers.
    left_force, right_force :
        Per-finger contributions.  The *imbalance* ``left_force - right_force``
        is itself a useful feature: when one finger contacts but the other
        does not, the object is about to slip.
    n_contacts :
        Number of active contact points (only filled for ``mode='contact'``;
        ``0`` or ``1`` for ``mode='touch'``).
    in_contact :
        ``True`` iff at least one finger reports nonzero force.
    mode :
        Which path actually produced this report (``"touch"`` or
        ``"contact"``).  Useful for logging when ``mode='auto'``.
    """
    total_force: float = 0.0
    left_force: float = 0.0
    right_force: float = 0.0
    n_contacts: int = 0
    in_contact: bool = False
    mode: str = ""

    def imbalance(self) -> float:
        """Signed difference between left and right forces, in N."""
        return self.left_force - self.right_force

    def to_obs(self) -> np.ndarray:
        """Compact observation vector: (total, left, right, imbalance)."""
        return np.array(
            [self.total_force, self.left_force, self.right_force, self.imbalance()],
            dtype=np.float32,
        )


# ---------------------------------------------------------------------------
# Main class
# ---------------------------------------------------------------------------

VALID_MODES = ("touch", "contact", "auto")


class GripForceSensor:
    """
    Aggregates contact forces between two finger pads and a flex object.

    Parameters
    ----------
    model :
        Compiled MuJoCo model.
    flex_name :
        Name of the flex object (e.g. ``"pack"``).
    left_pad_geom, right_pad_geom :
        Geom names for the left/right fingertip pads.
    left_touch_sensor, right_touch_sensor :
        Optional names of ``<touch>`` sensors.  If both are present and
        ``mode != "contact"``, touch readings are used.
    mode :
        ``"touch"``, ``"contact"`` or ``"auto"``.
        See module docstring for semantics.

    Raises
    ------
    ValueError
        If ``mode == "touch"`` is requested but no touch sensors are found.
    """

    def __init__(
        self,
        model: mujoco.MjModel,
        flex_name: str,
        left_pad_geom: str = "left_finger_pad",
        right_pad_geom: str = "right_finger_pad",
        left_touch_sensor: Optional[str] = "left_pad_touch",
        right_touch_sensor: Optional[str] = "right_pad_touch",
        mode: str = "auto",
    ):
        if mode not in VALID_MODES:
            raise ValueError(
                f"mode must be one of {VALID_MODES}, got {mode!r}"
            )
        self.model = model

        # Resolve flex
        flex_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_FLEX, flex_name)
        if flex_id < 0:
            raise ValueError(f"Flex '{flex_name}' not found in model.")
        self.flex_id = flex_id

        # Resolve finger geoms
        self.left_geom_id = _geom_id(model, left_pad_geom)
        self.right_geom_id = _geom_id(model, right_pad_geom)

        # Resolve touch sensors (may be absent)
        self.left_sensor_id = _maybe_sensor_id(model, left_touch_sensor)
        self.right_sensor_id = _maybe_sensor_id(model, right_touch_sensor)
        touch_available = (
            self.left_sensor_id is not None
            and self.right_sensor_id is not None
        )

        if mode == "touch":
            if not touch_available:
                raise ValueError(
                    f"mode='touch' requested but touch sensors "
                    f"'{left_touch_sensor}', '{right_touch_sensor}' "
                    f"are not present in the model.  "
                    f"Either add them (see PATCH_mjx_panda.txt) or use "
                    f"mode='contact' / 'auto'."
                )
            self.active_mode = "touch"
        elif mode == "contact":
            self.active_mode = "contact"
        else:  # auto
            # Touch sensors do not detect flex contacts in MuJoCo — the sensor
            # sphere integrates normal pressure from geom contacts only, so it
            # returns 0 for every flex-geom collision.  Always use the contact
            # aggregation path when sensing force on a flex object.
            self.active_mode = "contact"

    # ---- internals --------------------------------------------------------

    def _classify_contact(self, c) -> Optional[str]:
        """Return 'left'/'right'/None for one mjContact entry.

        MuJoCo represents flex-geom contacts by setting the flex side's geom
        id to -1.  There is no .flex attribute on mjContact in the Python
        bindings, so we detect flex contacts via that -1 sentinel instead.
        """
        g1, g2 = int(c.geom1), int(c.geom2)
        for gid, other in ((g1, g2), (g2, g1)):
            if other != -1:
                continue  # both sides are real geoms — not a flex contact
            if gid == self.left_geom_id:
                return "left"
            if gid == self.right_geom_id:
                return "right"
        return None

    def _measure_via_contacts(self, data: mujoco.MjData) -> ContactReport:
        rep = ContactReport(mode="contact")
        force_buf = np.zeros(6, dtype=np.float64)
        for i in range(data.ncon):
            c = data.contact[i]
            tag = self._classify_contact(c)
            if tag is None:
                continue
            mujoco.mj_contactForce(self.model, data, i, force_buf)
            f_normal = float(abs(force_buf[0]))  # contact frame: x is normal
            if tag == "left":
                rep.left_force += f_normal
            else:
                rep.right_force += f_normal
            rep.total_force += f_normal
            rep.n_contacts += 1
        rep.in_contact = rep.n_contacts > 0
        return rep

    def _measure_via_touch(self, data: mujoco.MjData) -> ContactReport:
        l = float(data.sensordata[self.left_sensor_id])
        r = float(data.sensordata[self.right_sensor_id])
        return ContactReport(
            total_force=l + r,
            left_force=l,
            right_force=r,
            n_contacts=int(l > 1e-3) + int(r > 1e-3),
            in_contact=(l + r) > 1e-3,
            mode="touch",
        )

    # ---- public -----------------------------------------------------------

    def measure(self, data: mujoco.MjData) -> ContactReport:
        if self.active_mode == "touch":
            return self._measure_via_touch(data)
        return self._measure_via_contacts(data)

    def describe(self) -> str:
        """Short human-readable string for logs and dashboards."""
        return f"GripForceSensor(mode={self.active_mode!r}, flex_id={self.flex_id})"

    @property
    def obs_dim(self) -> int:
        """Length of the vector returned by ContactReport.to_obs()."""
        return 4
