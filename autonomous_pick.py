"""Select and grasp a reachable tabletop cube using the two cameras."""

import time

import cv2
import mujoco
import numpy as np

from detect_blocks import OVERHEAD_CAMERA, capture_frame, detect_block_instances
from pick_block import (
    EMPTY_CLOSE_PERCENT, GRASP_CONTACT_LOAD, check_pose, measured_pose,
    move_gripper, move_tool,
)
from preview_pick import ARM_JOINTS, solve_hover
from run_hover import move_segment
from wrist_align import WRIST_CAMERA, block_feature, correction_mm


def projected_position(transform, pixel):
    point = np.asarray(pixel, dtype=float).reshape(1, 1, 2)
    return cv2.perspectiveTransform(point, transform)[0, 0]


def block_catalog(frame, calibration, reference):
    if list(frame.shape[:2][::-1]) != calibration["frame_size_px"]:
        raise ValueError("The overhead frame size differs from the saved calibration.")
    transform = np.asarray(calibration["pixel_to_plane_mm"], dtype=float)
    polygon = np.asarray([row[:2] for row in calibration["fit"]], dtype=np.float32)
    old_projection = projected_position(transform, reference["overhead_px"])
    reference_tool = np.asarray(reference["tool_xy_mm"], dtype=float)
    catalog = []
    for index, block in enumerate(detect_block_instances(frame), 1):
        pixel = block["center_px"]
        right, forward = projected_position(transform, pixel) - old_projection
        tool = reference_tool + [forward, -right]
        reason = None
        if cv2.pointPolygonTest(polygon, tuple(pixel), False) < 0:
            reason = "outside camera calibration"
        elif block["touching"]:
            reason = "touching or ambiguous"
        catalog.append({"index": index, "pixel": pixel, "tool_mm": tool.tolist(), "reason": reason})
    for entry in catalog:
        if entry["reason"] is not None:
            continue
        distances = [
            np.linalg.norm(np.asarray(entry["tool_mm"]) - other["tool_mm"])
            for other in catalog if other is not entry
        ]
        if distances and min(distances) < 42:
            entry["reason"] = "insufficient clearance from another cube"
    return catalog


def choose_block(frame, calibration, reference, target_index=None, target_pixel=None):
    catalog = block_catalog(frame, calibration, reference)
    if target_index is not None or target_pixel is not None:
        if target_pixel is None:
            target = next((entry for entry in catalog if entry["index"] == target_index), None)
        else:
            target = min(catalog, key=lambda entry: np.linalg.norm(np.subtract(entry["pixel"], target_pixel)),
                         default=None)
            if target is not None and np.linalg.norm(np.subtract(target["pixel"], target_pixel)) > 18:
                target = None
        if target is None or target["reason"] is not None:
            reason = target["reason"] if target else "not visible near the requested location"
            raise RuntimeError(f"The selected cube is unavailable: {reason}.")
    else:
        candidates = [entry for entry in catalog if entry["reason"] is None]
        if not candidates:
            raise RuntimeError("No cube with sufficient clearance is visible in the calibrated camera view.")
        reference_tool = np.asarray(reference["tool_xy_mm"], dtype=float)
        target = min(candidates, key=lambda entry: np.linalg.norm(entry["tool_mm"] - reference_tool))
    return target["pixel"], np.asarray(target["tool_mm"])


def camera_frame(device, path):
    frame = capture_frame(device)
    if not cv2.imwrite(str(path), frame):
        raise OSError(f"Could not save {path}.")
    return frame


def square_jaws(robot, model, angle):
    data = mujoco.MjData(model)
    joints, gripper, _ = measured_pose(robot, model, data)
    new = joints.copy()
    new[-1] -= np.clip(angle, -12, 12)
    low, high = np.rad2deg(model.jnt_range[model.joint("wrist_roll").id])
    if not low <= new[-1] <= high:
        raise RuntimeError("Squaring the jaws would exceed wrist travel.")
    for amount in np.linspace(0, 1, 20):
        check_pose(model, data, joints + amount * (new - joints), gripper)
    bus = robot.bus
    speed = bus.read("Goal_Velocity", "wrist_roll", normalize=False, num_retry=2)
    bus.write("Goal_Velocity", "wrist_roll", 70, normalize=False, num_retry=2)
    try:
        robot.send_action({"wrist_roll.pos": new[-1]})
        for _ in range(25):
            time.sleep(.1)
            if abs(robot.get_observation()["wrist_roll.pos"] - new[-1]) < 2.5:
                return
        raise RuntimeError("Wrist roll did not settle.")
    finally:
        bus.write("Goal_Velocity", "wrist_roll", speed, normalize=False, num_retry=2)


def align_at_hover(robot, model, reference, output):
    aim = np.asarray(reference["hover_aim_px"], dtype=float)
    response = reference["image_response_px_per_mm"]
    for attempt in range(7):
        image = camera_frame(WRIST_CAMERA, output / f"align-{attempt}.jpg")
        center, angle = block_feature(image)
        error = center - aim
        print(f"Wrist offset {error.round(1).tolist()} px, face angle {angle:.1f}°.", flush=True)
        if attempt == 6:
            if abs(angle) > 12 or np.linalg.norm(error) > 16:
                raise RuntimeError("The wrist correction did not converge.")
        if abs(angle) > 12:
            square_jaws(robot, model, angle)
            continue
        if np.linalg.norm(error) <= 16:
            return
        _, _, point = measured_pose(robot, model, mujoco.MjData(model))
        shift = correction_mm(response, center, aim)
        move_tool(robot, model, point + np.r_[shift, 0])


def held_patch(frame):
    # This region is above the jaw tips in this wrist camera mounting.
    patch = cv2.cvtColor(frame[235:320, 240:400], cv2.COLOR_BGR2GRAY)
    if np.count_nonzero(patch > 145) < 2500:
        raise RuntimeError("The wrist camera has no visible cube above the jaws.")
    return patch


def move_to_pickup_hover(robot, model, target_xy):
    data = mujoco.MjData(model)
    joints, gripper, point = measured_pose(robot, model, data)
    target = np.r_[target_xy, 40.0]
    axis = data.body("gripper").xmat.reshape(3, 3)[:, 2]
    if point[2] < 75 and axis[2] >= np.cos(np.deg2rad(10)):
        move_tool(robot, model, target)
        return
    solution = solve_hover(model, target / 1000, joints, max_position_error_mm=3)
    goal = np.array([solution["hover_deg"][name] for name in ARM_JOINTS])
    goal[-1] = joints[-1]
    for fraction in np.linspace(0, 1, 100):
        point = check_pose(model, data, joints + fraction * (goal - joints), gripper)
        if point[2] < 34:
            raise RuntimeError("The approach would descend below pickup hover height.")
    bus = robot.bus
    saved = bus.sync_read("Goal_Velocity", list(ARM_JOINTS), normalize=False, num_retry=2)
    bus.sync_write("Goal_Velocity", dict.fromkeys(ARM_JOINTS, 70), normalize=False, num_retry=1)
    try:
        move_segment(robot, dict(zip(ARM_JOINTS, joints)), dict(zip(ARM_JOINTS, goal)), settle_limit=5)
    finally:
        bus.sync_write("Goal_Velocity", saved, normalize=False, num_retry=1)


def approach(robot, model, target_xy, reference, output):
    move_gripper(robot, 39)
    move_to_pickup_hover(robot, model, target_xy)
    align_at_hover(robot, model, reference, output)
    _, _, point = measured_pose(robot, model, mujoco.MjData(model))
    move_tool(robot, model, np.r_[point[:2], reference["grasp_height_mm"]])


def grasp_and_verify(robot, model, reference, output):
    _, opening, point = measured_pose(robot, model, mujoco.MjData(model))
    if not 9 <= point[2] <= 18 or opening < 32:
        raise RuntimeError("Grasping requires open jaws at the tested grasp height.")
    aim = np.asarray(reference["grasp_aim_px"])
    for attempt in range(3):
        frame = camera_frame(WRIST_CAMERA, output / f"before-close-{attempt}.jpg")
        center, angle = block_feature(frame)
        error = center - aim
        # The y window stays tight: grasps near the old 24 px edge held the
        # cube off-center and jammed on lift-out (mo9h3oqg pick-01, -21.8 px),
        # while corrected grasps near -10 px lift cleanly (v89ny_to pick-01).
        if np.all(np.abs(error) <= [18, 16]) and abs(angle) <= 12:
            break
        if attempt == 2:
            raise RuntimeError(f"Cube outside the tested grasp window: {error.round(1).tolist()} px.")
        _, _, point = measured_pose(robot, model, mujoco.MjData(model))
        move_tool(robot, model, np.r_[point[:2], 40.0])
        if abs(angle) > 12:
            # The descent can rotate the view past the tested jaw angle (or the
            # cube was brushed on the way down). Square at hover height, where
            # the jaws are clear, then descend and measure again.
            print(f"Squaring the jaws by {angle:.1f}° before rechecking the grasp.", flush=True)
            square_jaws(robot, model, angle)
            _, _, point = measured_pose(robot, model, mujoco.MjData(model))
            move_tool(robot, model, np.r_[point[:2], reference["grasp_height_mm"]])
            continue
        shift = correction_mm(reference["image_response_px_per_mm"], center, aim)
        print(f"Rechecking the grasp after a {shift.round(1).tolist()} mm wrist correction.", flush=True)
        move_tool(robot, model, np.r_[point[:2] + shift, 40.0])
        move_tool(robot, model, np.r_[point[:2] + shift, reference["grasp_height_mm"]])
    position, load = move_gripper(robot, 8, gentle=True)
    if position < EMPTY_CLOSE_PERCENT + 2 or abs(load) < GRASP_CONTACT_LOAD:
        raise RuntimeError("The jaws closed without a usable contact.")

    _, _, point = measured_pose(robot, model, mujoco.MjData(model))
    move_tool(robot, model, np.r_[point[:2], 39.0])
    first = held_patch(camera_frame(WRIST_CAMERA, output / "lift.jpg"))
    _, _, point = measured_pose(robot, model, mujoco.MjData(model))
    move_tool(robot, model, point + [0, -12, 4])
    second = held_patch(camera_frame(WRIST_CAMERA, output / "carry.jpg"))
    similarity = cv2.matchTemplate(second, first, cv2.TM_CCOEFF_NORMED)[0, 0]
    if similarity < 0.75:
        raise RuntimeError(f"The cube did not stay in the same place in the wrist view ({similarity:.2f}).")
    camera_frame(OVERHEAD_CAMERA, output / "carry-overhead.jpg")
    print(f"Pickup verified across the lift and sideways move ({similarity:.2f} wrist-image match).", flush=True)
