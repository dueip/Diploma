from pathlib import Path

import mujoco
import mujoco.viewer
import numpy as np

import mink
import time

_XML = "mink/examples/franka_emika_panda/chipsmodel.xml"

# IK parameters
SOLVER = "daqp"
POS_THRESHOLD = 1e-2
ORI_THRESHOLD = 1e-2
APPROACH_TIMEOUT = 3.0
IK_DT = 0.01
DT = 0.000001
MAX_ITERS = 20

# mjx_panda.xml actuator8: ctrlrange="0 0.04" (0=closed, 0.04=open)
GRIP_OPEN = 0.04
GRIP_CLOSED = 0.0
GRIP_SPEED = 0.0005

PHASE_APPROACH = "approach"
PHASE_GRIP = "grip"


def converge_ik(configuration, task, dt, solver, pos_threshold, ori_threshold, max_iters):
    for _ in range(max_iters):
        vel = mink.solve_ik(configuration, [task], dt, solver, damping=1e-3)
        configuration.integrate_inplace(vel, dt)
        err = task.compute_error(configuration)
        if np.linalg.norm(err[:3]) <= pos_threshold and np.linalg.norm(err[3:]) <= ori_threshold:
            return True
    return False


def main():
    model = mujoco.MjModel.from_xml_path(_XML)
    data = mujoco.MjData(model)
    configuration = mink.Configuration(model)

    end_effector_task = mink.FrameTask(
        frame_name="attachment_site",
        frame_type="site",
        position_cost=1.0,
        orientation_cost=1.0,
        lm_damping=1.0,
    )

    with mujoco.viewer.launch_passive(
        model=model, data=data, show_left_ui=False, show_right_ui=False
    ) as viewer:
        mujoco.mjv_defaultFreeCamera(model, viewer.cam)

        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        mujoco.mj_forward(model, data)
        mujoco.mj_step(model, data)

        phase = PHASE_APPROACH
        grip_ctrl = GRIP_OPEN
        approach_start = time.time()

        while viewer.is_running():
            pack_pos = data.flexvert_xpos.mean(axis=0)
            end_effector_task.set_target(mink.SE3.from_rotation_and_translation(
                mink.SO3.from_y_radians(np.pi), pack_pos + np.array([0, 0, 0.2])))

            converged = converge_ik(
                configuration, end_effector_task,
                IK_DT, SOLVER, POS_THRESHOLD, ORI_THRESHOLD, MAX_ITERS,
            )
            timed_out = (time.time() - approach_start) > APPROACH_TIMEOUT

            if phase == PHASE_APPROACH and (converged or timed_out):
                phase = PHASE_GRIP

            if phase == PHASE_GRIP:
                grip_ctrl = max(grip_ctrl - GRIP_SPEED, GRIP_CLOSED)

            data.ctrl[:7] = configuration.q[:7]
            data.ctrl[7] = grip_ctrl

            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(DT)


if __name__ == "__main__":
    main()
