"""Solve tool positions and approach angles for the SO-101 MuJoCo model."""

import mujoco
import numpy as np


ARM_JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
DOWN = np.array([0.0, 0.0, -1.0])


def solve_hover(model, target, seed_deg, max_position_error_mm=1.0, tool_axis=DOWN):
    data = mujoco.MjData(model)
    joints = [model.joint(name) for name in ARM_JOINTS]
    qpos = [int(joint.qposadr[0]) for joint in joints]
    dofs = [int(joint.dofadr[0]) for joint in joints]
    lower, upper = model.jnt_range[[joint.id for joint in joints]].T
    data.qpos[qpos] = np.clip(np.deg2rad(seed_deg), lower, upper)
    tip = data.site("gripperframe")
    gripper = data.body("gripper")
    jac_pos = np.zeros((3, model.nv))
    jac_rot = np.zeros_like(jac_pos)

    for iteration in range(161):
        mujoco.mj_forward(model, data)
        # The jaws extend along the gripper body's negative Z axis.
        axis = -gripper.xmat.reshape(3, 3)[:, 2]
        position_error = target - tip.xpos
        tilt = np.rad2deg(np.arccos(np.clip(axis @ tool_axis, -1.0, 1.0)))
        error_mm = np.linalg.norm(position_error) * 1000
        tolerance = max_position_error_mm if iteration == 160 else 1.0
        if error_mm <= tolerance and tilt <= 2:
            return {
                "hover_deg": dict(zip(ARM_JOINTS, np.rad2deg(data.qpos[qpos]).tolist())),
                "position_error_mm": float(error_mm),
                "tilt_from_vertical_deg": float(tilt),
            }

        mujoco.mj_jacSite(model, data, jac_pos, jac_rot, tip.id)
        axis_jacobian = np.cross(jac_rot[:, dofs].T, axis).T
        orientation_weight = 0.075
        jacobian = np.vstack((jac_pos[:, dofs], orientation_weight * axis_jacobian))
        error = np.concatenate((position_error, orientation_weight * (tool_axis - axis)))
        regularized = jacobian.T @ jacobian + 1e-4 * np.eye(len(joints))
        step = np.linalg.solve(regularized, jacobian.T @ error)
        max_step = np.deg2rad(10)
        step *= max_step / max(max_step, np.max(np.abs(step)))
        data.qpos[qpos] = np.clip(data.qpos[qpos] + step, lower, upper)

    raise ValueError(f"No hover solution from this seed ({error_mm:.1f} mm, {tilt:.1f}° residual).")
