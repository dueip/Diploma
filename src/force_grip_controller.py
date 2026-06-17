"""
force_grip_controller.py
========================

Adaptive force-controlled gripper for the existing position-actuator
architecture in `mjx_panda.xml`.

Why this approach
-----------------
The Panda XML uses a position actuator on `finger_joint1` with very high
proportional gain (`kp ≈ 20000`).  Sending a fixed close target (`ctrl = 0`)
makes the regulator drive the fingers shut with whatever torque the actuator
can produce; against a deformable object this corresponds to "crush until the
object's internal stress balances the actuator's force capacity".

Replacing the position actuator with a `general` torque-controlled actuator
would invalidate the existing equality joint constraint that couples the two
fingers and would require sweeping XML edits.  Instead we keep the position
actuator and *modulate its setpoint* online based on the current measured
contact force:

    while measured_force < target - tol:    setpoint -= dx
    while measured_force > target + tol:    setpoint += dx
    otherwise:                              hold setpoint

This realises a soft force-feedback loop on top of the position actuator and
is the standard trick for adaptive grasping in MuJoCo when actuator types
cannot be changed easily (see e.g. Tac2Motion, Kim et al., 2025; FORTE,
Liu et al., 2025).

The controller exposes an interface compatible with the existing
`GripperController`, so it is a drop-in replacement.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional


# ---------------------------------------------------------------------------
# Defaults
# ---------------------------------------------------------------------------

GRIP_OPEN = 0.04         # finger fully open (m)
GRIP_CLOSED = 0.0        # finger fully closed (m)


@dataclass
class ForceGripParams:
    target_force: float = 4.0     # N — desired total grip force
    force_tolerance: float = 1.5  # N — dead zone around target
    close_speed: float = 0.20     # m/s — setpoint shrink rate when below target
    open_speed: float = 0.30      # m/s — setpoint expand rate when above target
    settle_time: float = 0.15     # s — how long the smoothed force must stay near target
    physics_dt: float = 0.005     # s — must match model.opt.timestep
    initial_pre_close_speed: float = 0.30  # m/s before first contact
    open_release_speed: float = 1.0        # m/s during release phase
    force_smooth_alpha: float = 0.6        # EMA smoothing (0=instant, 1=frozen)


class AdaptiveForceGripController:
    """
    Closes the gripper until measured contact force reaches `target_force`,
    then holds.

    The controller has two distinct modes:

    * `Approach`: no contact yet → ramp the setpoint inward at
      ``initial_pre_close_speed`` to build up first contact quickly.
    * `Regulate`: contact established → adjust setpoint based on force error.

    Use it the same way as the original GripperController:

        ctrl = grip.update(measured_force=force_sensor.measure(data).total_force)
        data.ctrl[7] = ctrl
    """

    def __init__(self, params: Optional[ForceGripParams] = None):
        self.p = params or ForceGripParams()
        self.ctrl = GRIP_OPEN
        self._settle_steps_target = max(1, round(self.p.settle_time / self.p.physics_dt))
        self._settle_count = 0
        self._closed_once = False    # have we ever made contact?
        self._smoothed_force = 0.0

    def _smooth(self, raw: float) -> float:
        a = self.p.force_smooth_alpha
        self._smoothed_force = a * self._smoothed_force + (1.0 - a) * float(raw)
        return self._smoothed_force

    # ---- main API ---------------------------------------------------------

    def update(self, measured_force: float) -> float:
        """Advance one physics step and return new actuator setpoint."""
        dt = self.p.physics_dt
        f = self._smooth(measured_force)

        if f < 1e-3 and not self._closed_once:
            # Phase 1: pre-contact close-in.
            step = self.p.initial_pre_close_speed * dt
            self.ctrl = max(self.ctrl - step, GRIP_CLOSED)
        else:
            self._closed_once = True
            error = self.p.target_force - f
            if error > self.p.force_tolerance:
                # too soft — close further
                step = self.p.close_speed * dt
                self.ctrl = max(self.ctrl - step, GRIP_CLOSED)
            elif error < -self.p.force_tolerance:
                # over-squeezing — back off slightly
                step = self.p.open_speed * dt
                self.ctrl = min(self.ctrl + step, GRIP_OPEN)
            # else: in dead zone, hold

        return self.ctrl

    def is_settled(self, measured_force: float) -> bool:
        """True once smoothed force has stayed within the dead zone for `settle_time`."""
        if abs(self._smoothed_force - self.p.target_force) <= self.p.force_tolerance:
            self._settle_count += 1
        else:
            self._settle_count = 0
        return self._settle_count >= self._settle_steps_target

    def step_open(self) -> bool:
        """Open the gripper. Returns True once fully open."""
        step = self.p.open_release_speed * self.p.physics_dt
        self.ctrl = min(GRIP_OPEN, self.ctrl + step)
        return self.ctrl >= GRIP_OPEN - 1e-3

    def reset(self) -> None:
        self.ctrl = GRIP_OPEN
        self._settle_count = 0
        self._closed_once = False

    # ---- compatibility shims (so the controller is drop-in) --------------

    @property
    def open_val(self) -> float:
        return GRIP_OPEN

    @property
    def closed_val(self) -> float:
        return GRIP_CLOSED


# ---------------------------------------------------------------------------
# Backwards-compatible position controller (kept for baseline experiments)
# ---------------------------------------------------------------------------

class FixedPositionGripController:
    """
    The original 'crush-by-position' controller, kept here for sweep
    experiments (raise target_force from 0 to high values and plot success
    rate vs force — see Section 2.5 of the thesis).
    """

    def __init__(
        self,
        physics_dt: float = 0.005,
        close_rate: float = 0.25,
        open_val: float = GRIP_OPEN,
        closed_val: float = GRIP_CLOSED,
        settle_time: float = 0.3,
    ):
        self._speed = close_rate * physics_dt
        self._settle_goal = max(1, round(settle_time / physics_dt))
        self._open = open_val
        self._closed = closed_val
        self.ctrl = open_val
        self._settle_count = 0

    def update(self, measured_force: float = 0.0) -> float:
        # ignores force; just drives setpoint to closed_val
        self.ctrl = max(self.ctrl - self._speed, self._closed)
        if self.ctrl <= self._closed:
            self._settle_count += 1
        return self.ctrl

    def is_settled(self, measured_force: float = 0.0) -> bool:
        return self._settle_count >= self._settle_goal

    def step_open(self, rate_multiplier: float = 5.0) -> bool:
        self.ctrl = min(self._open, self.ctrl + self._speed * rate_multiplier)
        return self.ctrl >= self._open - 1e-3

    def reset(self) -> None:
        self.ctrl = self._open
        self._settle_count = 0

    @property
    def open_val(self) -> float:
        return self._open

    @property
    def closed_val(self) -> float:
        return self._closed
