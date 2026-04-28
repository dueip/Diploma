import mujoco
import mujoco.viewer
import numpy as np
import mink
import time

_XML = "mink/examples/franka_emika_panda/chipsmodel.xml"

SLEEP_DT = 0.000001

# IK step — intentionally larger than physics dt so position actuators
# close the gap quickly each step (faster arm response).
IK_DT          = 0.01
APPROACH_STEPS = 300    # IK steps to decay position error to 1%

# Gripper
GRIP_OPEN        = 0.04
GRIP_CLOSED      = 0.0
GRIP_CLOSE_RATE  = 0.25  # m/s
GRIP_SETTLE_TIME = 0.3   # s — hold fully closed before lifting

LIFT_Z = 0.65  # safe carry height above table (~0.42 m table top)


# ---------------------------------------------------------------------------
# Arm IK controller
# ---------------------------------------------------------------------------

class ArmIKController:
    """Wraps mink IK for a single end-effector site."""

    def __init__(self, model, data, configuration, site_name,
                 ik_dt=IK_DT, approach_steps=APPROACH_STEPS):
        self.model         = model
        self.data          = data
        self.configuration = configuration
        self.site_id       = model.site(site_name).id
        self.ik_dt         = ik_dt

        gain = 1.0 - 0.01 ** (1.0 / approach_steps)
        self.task = mink.FrameTask(
            frame_name=site_name,
            frame_type="site",
            position_cost=1.0,
            orientation_cost=1.0,
            gain=gain,
        )

    @property
    def ee_pos(self):
        return self.data.site_xpos[self.site_id].copy()

    def set_gain(self, gain):
        self.task.gain = gain

    def move_to(self, pos, R):
        """Execute one IK step toward (pos, R). Call once per physics step."""
        self.configuration.q[:7] = self.data.qpos[:7]
        self.task.set_target(mink.SE3.from_rotation_and_translation(R, pos))
        vel = mink.solve_ik(self.configuration, [self.task], self.ik_dt,
                            "daqp", damping=1e-3)
        self.configuration.integrate_inplace(vel, self.ik_dt)
        self.data.ctrl[:7] = self.configuration.q[:7]


# ---------------------------------------------------------------------------
# Gripper controller
# ---------------------------------------------------------------------------

class GripperController:
    """Manages gripper open/close, including settle wait after closing."""

    def __init__(self, open_val=GRIP_OPEN, closed_val=GRIP_CLOSED,
                 close_rate=GRIP_CLOSE_RATE, settle_time=GRIP_SETTLE_TIME,
                 physics_dt=0.002):
        self.open_val     = open_val
        self.closed_val   = closed_val
        self._speed       = close_rate * physics_dt
        self._settle_goal = max(1, round(settle_time / physics_dt))
        self.ctrl         = open_val
        self._settle_count = 0

    def step_close(self):
        """Advance close by one step. Returns True when closed and settled."""
        self.ctrl = max(self.ctrl - self._speed, self.closed_val)
        if self.ctrl <= self.closed_val:
            self._settle_count += 1
        return self._settle_count >= self._settle_goal

    def step_open(self, rate_multiplier=5.0):
        """Advance open by one step. Returns True when fully open."""
        self.ctrl = min(self.open_val, self.ctrl + self._speed * rate_multiplier)
        return self.ctrl >= self.open_val - 0.001

    def reset(self):
        self.ctrl = self.open_val
        self._settle_count = 0


# ---------------------------------------------------------------------------
# Pick-and-place state machine
# ---------------------------------------------------------------------------

class PickAndPlaceTask:
    """
    Phases (in order):
        APPROACH → GRIP → LIFT → MOVE → LOWER → RELEASE → RETREAT

    Override individual phase methods to customise behaviour without
    rewriting the whole state machine.
    """

    APPROACH = "approach"
    GRIP     = "grip"
    LIFT     = "lift"
    MOVE     = "move"
    LOWER    = "lower"
    RELEASE  = "release"
    RETREAT  = "retreat"

    def __init__(self, arm: ArmIKController, gripper: GripperController,
                 model, data, table_geom_name="table_top", lift_z=LIFT_Z):
        self.arm      = arm
        self.gripper  = gripper
        self.model    = model
        self.data     = data
        self.table_id = model.geom(table_geom_name).id
        self.lift_z   = lift_z
        self.phase    = self.APPROACH

        # Gripper pointing straight down, rotated 90° around Z.
        self.R_carry = (mink.SO3.from_y_radians(np.pi)
                        @ mink.SO3.from_z_radians(np.pi / 2))

    # -- helpers ------------------------------------------------------------

    def _bag_top(self):
        verts = self.data.flexvert_xpos
        return verts[verts[:, 2].argmax()].copy()

    def _table_top_z(self):
        pos    = self.data.geom_xpos[self.table_id]
        half_z = self.model.geom_size[self.table_id][2]
        return pos[2] + half_z

    def _table_xy(self):
        return self.data.geom_xpos[self.table_id][:2].copy()

    # -- phase handlers -----------------------------------------------------

    def phase_approach(self):
        ee  = self.arm.ee_pos
        top = self._bag_top()
        self.arm.move_to(top, self.R_carry)
        if np.linalg.norm(ee - top) < 0.07:
            return self.GRIP
        return self.APPROACH

    def phase_grip(self):
        if self.gripper.step_close():
            self.arm.set_gain(0.5)
            return self.LIFT
        return self.GRIP

    def phase_lift(self):
        ee     = self.arm.ee_pos
        target = np.array([ee[0], ee[1], self.lift_z])
        self.arm.move_to(target, self.R_carry)
        if ee[2] >= self.lift_z - 0.05:
            return self.MOVE
        return self.LIFT

    def phase_move(self):
        ee     = self.arm.ee_pos
        xy     = self._table_xy()
        target = np.array([xy[0], xy[1], self.lift_z])
        self.arm.move_to(target, self.R_carry)
        if np.linalg.norm(ee[:2] - xy) < 0.08:
            return self.LOWER
        return self.MOVE

    def phase_lower(self):
        ee        = self.arm.ee_pos
        xy        = self._table_xy()
        table_top = self._table_top_z()
        bag_bot   = self.data.flexvert_xpos[:, 2].min()
        # Raise/lower EE so bag bottom lands 2 cm above table surface.
        target_z  = (table_top + 0.02) - (bag_bot - ee[2])
        target    = np.array([xy[0], xy[1], target_z])
        self.arm.move_to(target, self.R_carry)
        if np.linalg.norm(ee - target) < 0.05:
            return self.RELEASE
        return self.LOWER

    def phase_release(self):
        if self.gripper.step_open():
            return self.RETREAT
        return self.RELEASE

    def phase_retreat(self):
        self.gripper.ctrl = self.gripper.open_val
        xy     = self._table_xy()
        target = np.array([xy[0], xy[1], self.lift_z])
        self.arm.move_to(target, self.R_carry)
        return self.RETREAT

    # -- main step ----------------------------------------------------------

    _DISPATCH = {
        APPROACH: phase_approach,
        GRIP:     phase_grip,
        LIFT:     phase_lift,
        MOVE:     phase_move,
        LOWER:    phase_lower,
        RELEASE:  phase_release,
        RETREAT:  phase_retreat,
    }

    def step(self):
        """Execute one control step. Returns the current phase name."""
        self.phase = self._DISPATCH[self.phase](self)
        return self.phase


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------

def main():
    model         = mujoco.MjModel.from_xml_path(_XML)
    data          = mujoco.MjData(model)
    configuration = mink.Configuration(model)

    arm     = ArmIKController(model, data, configuration, "attachment_site")
    gripper = GripperController(physics_dt=model.opt.timestep)
    task    = PickAndPlaceTask(arm, gripper, model, data, "table_top")

    with mujoco.viewer.launch_passive(
        model=model, data=data, show_left_ui=True, show_right_ui=False
    ) as viewer:
        mujoco.mjv_defaultFreeCamera(model, viewer.cam)

        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        mujoco.mj_forward(model, data)
        configuration.update_from_keyframe("home")

        while viewer.is_running():
            task.step()
            data.ctrl[7] = gripper.ctrl
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(SLEEP_DT)


if __name__ == "__main__":
    main()
