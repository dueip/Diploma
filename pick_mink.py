import mujoco
import mujoco.viewer
import numpy as np
import mink
import time

_XML = "mink/examples/franka_emika_panda/chipsmodel.xml"

# Simulation
SIM_DT = 0.01        # must match model timestep
SLEEP_DT = 0.000001

# Approach: converge over ~3 simulated seconds (300 steps at 0.01s/step)
APPROACH_STEPS = 300
GAIN = 1.0 - 0.01 ** (1.0 / APPROACH_STEPS)  # error decays to 1% over APPROACH_STEPS

# Gripper — mjx_panda.xml actuator8: ctrlrange="0 0.04"
GRIP_OPEN   = 0.04
GRIP_CLOSED = 0.0
GRIP_SPEED  = 0.0005

PHASE_APPROACH = "approach"
PHASE_GRIP     = "grip"
PHASE_MOVE = "move"
PHASE_RELEASE = "release"

LIFT_HEIGHT = 0.25
MOVE_SPEED = 0.02

PLACE_TARGET = np.array([0.5, 0.5, 0.4]) 

object_init_center = None


def compute_principal_frame(verts):
    center = verts.mean(axis=0)

    X = verts - center
    cov = np.cov(X.T)

    eigvals, eigvecs = np.linalg.eigh(cov)

    # smallest eigenvector = thin axis (good for grasping narrow side)
    principal_axis = eigvecs[:, np.argmin(eigvals)]

    # build orthonormal frame
    z = principal_axis / np.linalg.norm(principal_axis)

    tmp = np.array([0, 0, 1.0])
    if abs(np.dot(z, tmp)) > 0.9:
        tmp = np.array([0, 1.0, 0])

    x = np.cross(tmp, z)
    x = x / np.linalg.norm(x)

    y = np.cross(z, x)

    R = np.column_stack([x, y, z])
    return R, center

def main():
    model = mujoco.MjModel.from_xml_path(_XML)
    data  = mujoco.MjData(model)
    configuration = mink.Configuration(model)

    task = mink.FrameTask(
        frame_name="attachment_site",
        frame_type="site",
        position_cost=1.0,
        orientation_cost=1.0,
        gain=GAIN,
    )

    with mujoco.viewer.launch_passive(
        model=model, data=data, show_left_ui=True, show_right_ui=False
    ) as viewer:
        mujoco.mjv_defaultFreeCamera(model, viewer.cam)

        # Reset physics and sync mink configuration from keyframe
        mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
        mujoco.mj_forward(model, data)
        configuration.update_from_keyframe("home")

        phase        = PHASE_APPROACH
        grip_ctrl    = GRIP_OPEN
        step_counter = 0

        while viewer.is_running():
            # Sync IK config from physical arm every step
            configuration.q[:7] = data.qpos[:7]

            verts = data.flexvert_xpos
            top = verts[verts[:, 2].argmax()]
            target_pos = top 
            verts = data.flexvert_xpos
            R, center = compute_principal_frame(verts)

            z = R[:, 2]  # thin axis

            ref = np.array([0, 0, 1.0])
            if abs(np.dot(z, ref)) > 0.9:
                ref = np.array([0, 1.0, 0])

            x = np.cross(ref, z)
            x = x / np.linalg.norm(x)

            y = np.cross(z, x)

            R = np.column_stack([x, y, z])
            grasp_so3 = mink.SO3.from_matrix(R)

            table_z = model.geom("table_top").id
            PLACE_TARGET = data.geom_xpos[table_z] + np.array([0, 0, LIFT_HEIGHT])
            
            #pack_pos   = data.flexvert_xpos.mean(axis=0)
            #pack_pos = data.flexvert_xpos[data.flexvert_xpos[:,2].argmax()]
            #target_pos = pack_pos

            if phase == PHASE_APPROACH:
                R_base = mink.SO3.from_y_radians(np.pi)
                R_fix = mink.SO3.from_z_radians(np.pi / 2)
                R = R_base @ R_fix
                task.set_target(mink.SE3.from_rotation_and_translation(
                   R, target_pos))

                vel = mink.solve_ik(configuration, [task], SIM_DT, "daqp", damping=1e-3)
                configuration.integrate_inplace(vel, SIM_DT)
                data.ctrl[:7] = configuration.q[:7]

                step_counter += 1
                dist = np.linalg.norm(data.site_xpos[0] - target_pos)
                vel = np.linalg.norm(data.qvel[:7])
                if dist < 0.09:
                    phase = PHASE_GRIP

            elif phase == PHASE_GRIP:
                grip_ctrl = max(grip_ctrl - GRIP_SPEED, GRIP_CLOSED)
                if grip_ctrl <= 0.01:
                    object_init_center = data.flexvert_xpos.mean(axis=0)
                    phase = PHASE_MOVE

            
            elif phase == PHASE_MOVE:
                grip_ctrl = GRIP_CLOSED

                # current object center (for carry stability if needed)
                verts = data.flexvert_xpos
                center = verts.mean(axis=0)

                table_id = model.geom("table_top").id
                table_pos = data.geom_xpos[table_id]
                table_size = model.geom_size[table_id]

                # STEP 1: hover above table first (IMPORTANT)
                hover_target = np.array([
                    table_pos[0],
                    table_pos[1],
                    table_pos[2] + table_size[2] + 0.15   # high clearance
                ])

                # STEP 2: final placement target (low)
                place_target = np.array([
                    table_pos[0],
                    table_pos[1],
                    table_pos[2] + table_size[2] + 0.03
                ])

                # simple 2-stage motion
                if step_counter < 10000:
                    target = hover_target
                else:
                    target = place_target

                R = mink.SO3.from_y_radians(np.pi) @ mink.SO3.from_z_radians(np.pi / 2)

                task.set_target(
                    mink.SE3.from_rotation_and_translation(R, target)
                )

                vel = mink.solve_ik(configuration, [task], SIM_DT, "daqp", damping=1e-3)
                configuration.integrate_inplace(vel, SIM_DT)
                data.ctrl[:7] = configuration.q[:7]

                step_counter += 1
                if np.linalg.norm(data.site_xpos[0] - PLACE_TARGET) < 0.05:
                    phase = PHASE_RELEASE
            elif phase == PHASE_RELEASE:
                grip_ctrl = min(GRIP_OPEN, grip_ctrl + GRIP_SPEED)

            data.ctrl[7] = grip_ctrl
            mujoco.mj_step(model, data)
            viewer.sync()
            time.sleep(SLEEP_DT)


if __name__ == "__main__":
    main()
