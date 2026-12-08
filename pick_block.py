"""Move a powered SO-101 around a tabletop grasp and capture wrist feedback."""

from contextlib import contextmanager
from pathlib import Path
import sys
import time
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

from preview_pick import ARM_JOINTS, solve_hover
from run_hover import connect_holding_follower


MODEL = Path(".cache/so101-model/so101_new_calib.xml")
TABLE_Z_M = -0.0024
MIN_TIP_HEIGHT_MM = 9.0
ARM_SPEED = 65
GRASP_TORQUE_LIMIT = 450
GRASP_CONTACT_LOAD = 120
EMPTY_CLOSE_PERCENT = 22


def load_model(path, bowl=None):
    root = ET.parse(path).getroot()
    compiler = root.find("compiler")
    compiler.set("meshdir", str((path.parent / compiler.get("meshdir", "assets")).resolve()))
    world = root.find("worldbody")
    ET.SubElement(
        world, "geom",
        name="table", type="plane", size="1 1 .01", pos=f"0 0 {TABLE_Z_M}",
    )
    if bowl is not None:
        x, y = np.asarray(bowl["center_tool_mm"]) / 1000
        half_height = bowl["rim_mm"] / 2000
        radius = (bowl["radius_mm"] + 9) / 1000
        ET.SubElement(
            world, "geom", name="bowl_clearance", type="cylinder",
            size=f"{radius} {half_height}", pos=f"{x} {y} {TABLE_Z_M + half_height}",
        )
    return mujoco.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))


@contextmanager
def powered_follower(port):
    robot = SO101Follower(SO101FollowerConfig(port=port, id="so101_follower", disable_torque_on_disconnect=False))
    bus = robot.bus
    connect_holding_follower(bus)
    try:
        yield robot
    except (Exception, KeyboardInterrupt):
        try:
            moving = bus.sync_read("Moving", normalize=False, num_retry=2)
            if any(moving.values()):
                observation = robot.get_observation()
                robot.send_action({f"{name}.pos": observation[f"{name}.pos"] for name in ARM_JOINTS})
        except Exception as hold_error:
            print(f"Could not confirm the arm stopped: {hold_error}", file=sys.stderr, flush=True)
        raise
    finally:
        robot.disconnect()


def set_model_pose(model, data, joints, gripper):
    jaw = -10 + 1.1 * gripper
    data.qpos[:] = np.deg2rad(np.r_[joints, jaw])
    mujoco.mj_forward(model, data)
    return data.site("gripperframe").xpos.copy() * 1000


def measured_pose(robot, model, data):
    observation = robot.get_observation()
    joints = np.array([observation[f"{name}.pos"] for name in ARM_JOINTS])
    gripper = observation["gripper.pos"]
    return joints, gripper, set_model_pose(model, data, joints, gripper)


# The folded elbow rests the forearm against the shoulder casting. That one
# modeled touch is benign up to FOLD_TOUCH_MM (8.9 mm measured at a folded
# rest; deeper folds co-occur with table or multi-link contacts that still
# reject). Every other contact deeper than 1 mm rejects the move.
FOLD_TOUCH_BODIES = frozenset({"shoulder", "lower_arm"})
FOLD_TOUCH_MM = 12.0


def check_pose(model, data, joints, gripper):
    point = set_model_pose(model, data, joints, gripper)
    if point[2] < MIN_TIP_HEIGHT_MM - 0.5:
        raise RuntimeError("The fingers would approach the table too closely.")
    for contact in data.contact:
        if contact.dist >= -0.001:
            continue
        bodies = {
            model.body(model.geom_bodyid[geom]).name for geom in contact.geom
        }
        if bodies == FOLD_TOUCH_BODIES and -contact.dist * 1000 <= FOLD_TOUCH_MM:
            continue
        raise RuntimeError("The arm model predicts contact along the move.")
    return point


def move_tool(robot, model, target):
    bus = robot.bus
    data = mujoco.MjData(model)
    joints, gripper, beginning = measured_pose(robot, model, data)
    if not np.isfinite(target).all() or target[2] < MIN_TIP_HEIGHT_MM:
        raise ValueError("The requested tool position is invalid or too low.")
    steps = max(1, int(np.ceil(np.linalg.norm(target - beginning) / 8)))
    saved_speeds = bus.sync_read("Goal_Velocity", list(ARM_JOINTS), normalize=False, num_retry=2)
    starting_load = bus.sync_read("Present_Load", list(ARM_JOINTS), normalize=False, num_retry=2)
    bus.sync_write("Goal_Velocity", dict.fromkeys(ARM_JOINTS, ARM_SPEED), normalize=False, num_retry=1)
    try:
        for index in range(1, steps + 1):
            waypoint = beginning + (target - beginning) * index / steps
            joints, gripper, observed = measured_pose(robot, model, data)
            solver_tolerance = 3.5 if waypoint[2] > 45 else 1.0
            solution = solve_hover(model, waypoint / 1000, joints, max_position_error_mm=solver_tolerance)
            desired = np.array([solution["hover_deg"][name] for name in ARM_JOINTS])
            desired[-1] = joints[-1]
            prior = bus.sync_read("Goal_Position", num_retry=2)
            bias = np.clip(np.array([prior[name] for name in ARM_JOINTS]) - joints, -8, 8)
            actual = joints
            for _ in range(5):
                command = desired + bias
                if np.max(np.abs(command - actual)) > 12:
                    raise RuntimeError("This Cartesian waypoint requires too large a joint move.")
                for amount in np.linspace(0, 1, 32):
                    check_pose(model, data, actual + (command - actual) * amount, gripper)
                robot.send_action({f"{name}.pos": command[i] for i, name in enumerate(ARM_JOINTS)})
                deadline = time.monotonic() + 1.3
                while True:
                    time.sleep(0.12)
                    actual, gripper, reached = measured_pose(robot, model, data)
                    check_pose(model, data, actual, gripper)
                    if target[2] < beginning[2] and reached[2] < 40:
                        loads = bus.sync_read("Present_Load", list(ARM_JOINTS), normalize=False, num_retry=2)
                        if any(abs(value) > max(380, abs(starting_load[name]) + 180)
                               for name, value in loads.items()):
                            robot.send_action({f"{name}.pos": actual[i] for i, name in enumerate(ARM_JOINTS)})
                            raise RuntimeError("A joint met unexpected resistance during the descent.")
                    error = np.linalg.norm(reached - waypoint)
                    if error <= 2.5 or time.monotonic() >= deadline:
                        break
                if error <= 2.5:
                    break
                bias = np.clip(bias + 0.8 * (desired - actual), -8, 8)
            tolerance = 4.5 if index == steps else 5.5
            if error > tolerance or (error > 2.5 and np.linalg.norm(reached - observed) < 1):
                raise RuntimeError(
                    f"Stopped {error:.1f} mm from the tool waypoint at {reached.round(1).tolist()} mm."
                )
            print(f"Tool at {reached.round(1).tolist()} mm", flush=True)
    finally:
        bus.sync_write("Goal_Velocity", saved_speeds, normalize=False, num_retry=1)
    return reached


def move_gripper(robot, percent, gentle=False):
    if not 0 <= percent <= 100:
        raise ValueError("Gripper position is a percentage from 0 to 100.")
    bus = robot.bus
    name = "gripper"
    old_speed = bus.read("Goal_Velocity", name, normalize=False, num_retry=2)
    bus.write("Goal_Velocity", name, 100, normalize=False, num_retry=2)
    try:
        if gentle:
            bus.write("Torque_Limit", name, GRASP_TORQUE_LIMIT, normalize=False, num_retry=2)
        robot.send_action({"gripper.pos": percent})
        for _ in range(50):
            time.sleep(0.1)
            position = robot.get_observation()["gripper.pos"]
            load = bus.read("Present_Load", name, normalize=False, num_retry=2)
            if gentle and abs(load) >= GRASP_CONTACT_LOAD:
                # Hold near the contact position. A fully closed goal trips overload.
                robot.send_action({"gripper.pos": max(percent, position - 0.9)})
                break
            if abs(position - percent) <= 1:
                break
        print(f"Gripper {position:.1f}%, load register {load}.", flush=True)
    finally:
        bus.write("Goal_Velocity", name, old_speed, normalize=False, num_retry=2)
    return position, load
