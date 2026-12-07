"""Locate the gray bowl in the overhead image and release a held cube inside."""

import argparse
import json
from pathlib import Path
import time

import cv2
import mujoco
import numpy as np

from detect_blocks import OVERHEAD_CAMERA, capture_frame, detect_blocks
from pick_block import MODEL, check_pose, load_model, measured_pose, move_gripper, powered_follower
from preview_pick import ARM_JOINTS, solve_hover
from run_hover import DEFAULT_PORT, move_segment
from wrist_align import WRIST_CAMERA


def pixel_to_height(calibration, height_mm):
    """Lift the calibrated homography using a centered pinhole camera estimate."""
    width, height = calibration["frame_size_px"]
    homography = np.linalg.inv(calibration["pixel_to_plane_mm"])
    center = np.array([[1, 0, -width / 2], [0, 1, -height / 2], [0, 0, 1]])
    a, b = (center @ homography).T[:2]
    denominator = a[2]**2 - b[2]**2
    if abs(denominator) < 1e-12:
        raise ValueError("The tabletop calibration cannot estimate camera tilt.")
    f2 = -(a[:2] @ a[:2] - b[:2] @ b[:2]) / denominator
    if not (.4 * width)**2 < f2 < (2 * width)**2:
        raise ValueError("The tabletop calibration gives an implausible focal length.")
    f = np.sqrt(f2)
    intrinsic = np.array([[f, 0, width / 2], [0, f, height / 2], [0, 0, 1]])
    r = np.linalg.solve(intrinsic, homography)
    scale = (np.linalg.norm(r[:, 0]) + np.linalg.norm(r[:, 1])) / 2
    normal = np.cross(r[:, 0], r[:, 1])
    normal /= np.linalg.norm(normal)
    if normal[2] >= 0 or -normal @ r[:, 2] / scale <= 2 * height_mm:
        raise ValueError("The elevated-plane projection is inconsistent with the overhead view.")
    homography[:, 2] += intrinsic @ normal * scale * height_mm
    return np.linalg.inv(homography)


def project(transform, point):
    return cv2.perspectiveTransform(np.asarray([[point]], dtype=float), transform)[0, 0]


def detect_bowl(frame, calibration, rim_mm, pivot):
    height, width = frame.shape[:2]
    if [width, height] != calibration["frame_size_px"]:
        raise ValueError("The overhead frame size differs from the saved calibration.")
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 8, 24)
    bright = cv2.dilate((gray > 100).astype(np.uint8), np.ones((11, 11), np.uint8))
    edges[bright != 0] = 0
    # Search the left tray area, allowing the rim to be partly offscreen.
    edges[:int(height * .29)] = 0
    edges[int(height * .54):] = 0
    edges[:, int(width * .28):] = 0
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    transform = pixel_to_height(calibration, rim_mm)
    fits = []
    for contour in sorted(contours, key=len, reverse=True)[:12]:
        _, _, span, depth = cv2.boundingRect(contour)
        if span < width * .10 or depth < height * .05:
            continue
        points = cv2.perspectiveTransform(contour.astype(float), transform).reshape(-1, 2)
        x, y, offset = np.linalg.lstsq(
            np.column_stack((2 * points, np.ones(len(points)))),
            (points * points).sum(axis=1), rcond=None,
        )[0]
        radius2 = offset + x*x + y*y
        if not 65**2 <= radius2 <= 145**2:
            continue
        radius = np.sqrt(radius2)
        residuals = abs(np.linalg.norm(points - [x, y], axis=1) - radius)
        if np.quantile(residuals, .9) < 3:
            fits.append((np.array([x, y]), radius))
    if not fits:
        raise RuntimeError("Could not locate a sufficiently clear gray bowl rim.")
    center, _ = fits[0]
    concentric = [fit for fit in fits if np.linalg.norm(fit[0] - center) < 22]
    center = np.median([fit[0] for fit in concentric], axis=0)
    radius = min(fit[1] for fit in concentric)
    return {"center_tool_mm": [float(pivot[0] + center[1]), float(pivot[1] - center[0])],
            "radius_mm": float(radius), "rim_mm": rim_mm}


def locate_bowl(frame, calibration, rim_mm, pivot, reference_frame=None):
    try:
        return detect_bowl(frame, calibration, rim_mm, pivot)
    except RuntimeError:
        if reference_frame is None:
            raise
    bowl = detect_bowl(reference_frame, calibration, rim_mm, pivot)
    h, w = frame.shape[:2]
    x, y = int(w * .01), int(h * .32)
    template = cv2.cvtColor(reference_frame[y:int(h*.41), x:int(w*.15)], cv2.COLOR_BGR2GRAY)
    y0 = y - 8
    search = cv2.cvtColor(frame[y0:int(h*.41)+8, :int(w*.15)+12], cv2.COLOR_BGR2GRAY)
    _, score, _, location = cv2.minMaxLoc(cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED))
    offset = np.array([location[0] - x, location[1] + y0 - y])
    if score < .73 or np.linalg.norm(offset) > 8:
        raise RuntimeError("The current image does not confirm the bowl rim near its reference.")
    transform = pixel_to_height(calibration, rim_mm)
    bx, by = bowl["center_tool_mm"]
    pixel = project(np.linalg.inv(transform), [pivot[1] - by, bx - pivot[0]]) + offset
    right, forward = project(transform, pixel)
    bowl["center_tool_mm"] = [float(pivot[0] + forward), float(pivot[1] - right)]
    return bowl


def safe_path(model, bowl, poses, gripper):
    data = mujoco.MjData(model)
    center = np.asarray(bowl["center_tool_mm"])
    for start, end in zip(poses, poses[1:]):
        count = max(2, int(np.ceil(np.max(abs(end - start)) / 2)))
        for amount in np.linspace(0, 1, count):
            try:
                point = check_pose(model, data, start + amount * (end - start), gripper)
            except RuntimeError:
                return False
            near_bowl = np.linalg.norm(point[:2] - center) < bowl["radius_mm"] + 25
            if near_bowl and point[2] < bowl["rim_mm"] + 25:
                return False
    return True


def leave_bowl(robot, model_path, bowl, target_xy):
    model = load_model(model_path, bowl)
    data = mujoco.MjData(model)
    q, gripper, point = measured_pose(robot, model, data)
    center = np.asarray(bowl["center_tool_mm"])
    if np.linalg.norm(point[:2] - center) >= bowl["radius_mm"] + 25:
        return
    target = solve_hover(model, np.r_[target_xy, 40] / 1000, q, max_position_error_mm=3)
    heading = target["hover_deg"]["shoulder_pan"]
    for step in (12, 18, 24):
        raised = q.copy()
        raised[1] -= step
        swing = raised.copy()
        swing[0] = heading
        try:
            heights = [check_pose(model, data, q + t * (raised - q), gripper)[2]
                       for t in np.linspace(0, 1, 35)]
        except RuntimeError:
            continue
        if min(heights) >= point[2] - 2 and safe_path(model, bowl, [raised, swing], gripper):
            break
    else:
        raise RuntimeError("Could not find a clear route away from the bowl.")
    bus = robot.bus
    speeds = bus.sync_read("Goal_Velocity", list(ARM_JOINTS), normalize=False, num_retry=2)
    bus.sync_write("Goal_Velocity", dict.fromkeys(ARM_JOINTS, 70), normalize=False, num_retry=1)
    try:
        move_segment(robot, dict(zip(ARM_JOINTS, q)), dict(zip(ARM_JOINTS, raised)), settle_limit=5)
        actual, gripper, point = measured_pose(robot, model, data)
        ending = actual.copy()
        ending[0] = heading
        if not safe_path(model, bowl, [actual, ending], gripper):
            raise RuntimeError("The measured lift is too low to swing away from the rim.")
        move_segment(robot, dict(zip(ARM_JOINTS, actual)), dict(zip(ARM_JOINTS, ending)), settle_limit=5)
    finally:
        bus.sync_write("Goal_Velocity", speeds, normalize=False, num_retry=1)


def plan_drop(model, bowl, start, gripper, start_mm, pivot, calibration):
    center = np.asarray(bowl["center_tool_mm"])
    radial = center - pivot
    radial /= np.linalg.norm(radial)
    tangent = np.array([-radial[1], radial[0]])
    to_pixel = np.linalg.inv(pixel_to_height(calibration, 16))
    staging = start_mm[:2] - pivot
    staging /= np.linalg.norm(staging)
    vias = [[]]
    for distance in (155, 185):
        for z in (100, 120):
            point = np.r_[pivot + staging * distance, z]
            try:
                via = solve_hover(model, point / 1000, start, max_position_error_mm=3)
                vias.append([np.array(list(via["hover_deg"].values()))])
            except ValueError:
                continue
    for inset in (33, 42, 55):
        for side in (0, -22, 22):
            xy = center - radial * (bowl["radius_mm"] - inset) + tangent * side
            if np.linalg.norm(xy - center) > bowl["radius_mm"] - 30:
                continue
            visible = project(to_pixel, [pivot[1] - xy[1], xy[0] - pivot[0]])
            if not 18 <= visible[0] <= calibration["frame_size_px"][0] - 18:
                continue
            for tilt in (50, 65, 40):
                theta = np.deg2rad(tilt)
                axis = np.r_[np.sin(theta) * radial, -np.cos(theta)]
                point = np.r_[xy, bowl["rim_mm"] + 38]
                for via in vias:
                    seed = via[-1] if via else start
                    try:
                        solution = solve_hover(model, point / 1000, seed, 3.5, axis)
                    except ValueError:
                        continue
                    goal = np.array(list(solution["hover_deg"].values()))
                    if safe_path(model, bowl, [start, *via, goal], gripper):
                        return [*via, goal]
                    if not via:
                        # Find an elevated posture, then swing above the rim.
                        for joint in (1, 2, 3):
                            for step in (-24, -35, 24, 35):
                                raised = start.copy()
                                raised[joint] += step
                                swing = raised.copy()
                                swing[0] = goal[0]
                                limits = np.rad2deg(model.jnt_range[:5])
                                if not np.all((limits[:, 0] <= raised) & (raised <= limits[:, 1])):
                                    continue
                                if safe_path(model, bowl, [start, raised, swing, goal], gripper):
                                    return [raised, swing, goal]
    raise RuntimeError("No collision-checked drop pose reaches inside the detected bowl.")


def save_frame(camera, path):
    image = capture_frame(camera)
    if not cv2.imwrite(str(path), image):
        raise OSError(f"Could not save {path}.")
    return image


def inside_candidates(image, calibration, bowl, pivot):
    transform = pixel_to_height(calibration, 16)
    candidates = []
    for entry in detect_blocks(image, min_brightness=160):
        pixel = entry["center_px"]
        right, forward = project(transform, pixel)
        point = [pivot[0] + forward, pivot[1] - right]
        if np.linalg.norm(np.asarray(point) - bowl["center_tool_mm"]) <= bowl["radius_mm"] - 9:
            candidates.append(np.asarray(pixel))
    return candidates


def new_cube_inside(before, after, calibration, bowl, pivot):
    """Detect the newly visible face of a cube even when the near rim hides part of it."""
    gray0 = cv2.cvtColor(before, cv2.COLOR_BGR2GRAY).astype(np.int16)
    gray1 = cv2.cvtColor(after, cv2.COLOR_BGR2GRAY).astype(np.int16)
    mask = ((gray1 > 120) & (gray1 - gray0 > 28)).astype(np.uint8)
    _, _, stats, centers = cv2.connectedComponentsWithStats(mask)
    transform = pixel_to_height(calibration, 16)
    for (_, _, w, h, area), center in zip(stats[1:], centers[1:]):
        if not 110 <= area <= 5000 or min(w, h) < 6:
            continue
        right, forward = project(transform, center)
        point = np.array([pivot[0] + forward, pivot[1] - right])
        if np.linalg.norm(point - bowl["center_tool_mm"]) < bowl["radius_mm"] - 12:
            return center
    return None


def wrist_opening(frame):
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(cv2.GaussianBlur(gray, (5, 5), 0), 12, 33)
    bright = cv2.dilate((gray > 145).astype(np.uint8), np.ones((9, 9), np.uint8))
    edges[bright != 0] = 0
    h, w = gray.shape
    edges[:int(h * .06)] = 0
    edges[int(h * .875):] = 0
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_NONE)
    for contour in sorted(contours, key=len, reverse=True):
        _, _, span, depth = cv2.boundingRect(contour)
        if span < .52 * w or depth < .32 * h:
            continue
        center, axes, angle = cv2.fitEllipse(contour)
        if .45 * h < min(axes) <= max(axes) < 1.6 * w:
            return center, axes, angle
    raise RuntimeError("The wrist camera cannot confirm a bowl opening under the jaws.")


def inside_ellipse(pixel, ellipse, fraction=.86):
    center, axes, angle = ellipse
    radians = np.deg2rad(angle)
    rotation = np.array([[np.cos(radians), -np.sin(radians)], [np.sin(radians), np.cos(radians)]])
    local = (np.asarray(pixel) - center) @ rotation
    return np.linalg.norm(local / (np.asarray(axes) * .5)) <= fraction


def release_over_bowl(robot, point, image, calibration, bowl, pivot, output):
    wrist = save_frame(WRIST_CAMERA, output / "over-bowl.jpg")
    ellipse = wrist_opening(wrist)
    patch = np.s_[235:320, 240:400]
    held = cv2.cvtColor(wrist[patch], cv2.COLOR_BGR2GRAY) > 145
    if np.count_nonzero(held) < 2500:
        raise RuntimeError("The wrist camera cannot see the held cube before release.")
    ys, xs = np.nonzero(held)
    cube = [xs.mean() + 240, ys.mean() + 235]
    distance = np.linalg.norm(np.asarray(bowl["center_tool_mm"]) - point[:2])
    if (distance > bowl["radius_mm"] - 22 or point[2] < bowl["rim_mm"] + 8
            or not inside_ellipse(cube, ellipse, .68)):
        raise RuntimeError("The measured gripper and held cube are outside the bowl opening.")
    print(f"Visual release confirmed at {point.round(1).tolist()} mm.", flush=True)
    move_gripper(robot, 48)
    time.sleep(.5)
    after_wrist = save_frame(WRIST_CAMERA, output / "after-release.jpg")
    after = save_frame(OVERHEAD_CAMERA, output / "landing-overhead.jpg")
    before_candidates = inside_candidates(image, calibration, bowl, pivot)
    landed = [p for p in inside_candidates(after, calibration, bowl, pivot)
              if all(np.linalg.norm(p - old) > 16 for old in before_candidates)]
    if not landed:
        partial = new_cube_inside(image, after, calibration, bowl, pivot)
        if partial is not None:
            landed.append(partial)
    wrist_landed = [
        block["center_px"] for block in detect_blocks(after_wrist, min_brightness=160)
        if inside_ellipse(block["center_px"], ellipse) and np.linalg.norm(np.asarray(block["center_px"]) - cube) > 18
    ]
    if not landed and not wrist_landed:
        raise RuntimeError("Released over the bowl; the cameras did not verify a new cube inside it.")
    view, pixel = ("overhead", landed[0]) if landed else ("wrist", wrist_landed[0])
    print(f"Drop verified inside the bowl in the {view} camera at {np.round(pixel, 1).tolist()} px.", flush=True)


def drop_held(robot, model_path, calibration, rim_mm, output, approach_only=False, reference_frame=None):
    output.mkdir(parents=True, exist_ok=True)
    pivot = load_model(model_path).body("shoulder").pos[:2] * 1000
    image = save_frame(OVERHEAD_CAMERA, output / "before-overhead.jpg")
    bowl = locate_bowl(image, calibration, rim_mm, pivot, reference_frame)
    print(f"Detected bowl: {json.dumps(bowl)}", flush=True)
    model = load_model(model_path, bowl)
    q, gripper, point = measured_pose(robot, model, mujoco.MjData(model))
    if not 24 < gripper < 37:
        raise RuntimeError("The jaws do not appear to be holding a cube.")
    poses = plan_drop(model, bowl, q, gripper, point, pivot, calibration)
    print(f"Planned {len(poses)} bowl approach segment(s).", flush=True)
    bus = robot.bus
    speeds = bus.sync_read("Goal_Velocity", list(ARM_JOINTS), normalize=False, num_retry=2)
    bus.sync_write("Goal_Velocity", dict.fromkeys(ARM_JOINTS, 70), normalize=False, num_retry=1)
    try:
        last = q
        for goal in poses:
            move_segment(robot, dict(zip(ARM_JOINTS, last)), dict(zip(ARM_JOINTS, goal)), settle_limit=5)
            last, _, point = measured_pose(robot, model, mujoco.MjData(model))
        if approach_only:
            wrist = save_frame(WRIST_CAMERA, output / "over-bowl.jpg")
            wrist_opening(wrist)
            print(f"At the bowl: {point.round(1).tolist()} mm.", flush=True)
            return
        release_over_bowl(robot, point, image, calibration, bowl, pivot, output)
    finally:
        bus.sync_write("Goal_Velocity", speeds, normalize=False, num_retry=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--calibration", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--rim-mm", type=float, required=True)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--port", default=DEFAULT_PORT)
    parser.add_argument("--execute", action="store_true")
    stage = parser.add_mutually_exclusive_group()
    stage.add_argument("--approach-only", action="store_true")
    stage.add_argument("--release-held", action="store_true")
    args = parser.parse_args()
    try:
        if not 30 <= args.rim_mm <= 130:
            raise ValueError("Rim height is outside the supported bench range.")
        calibration = json.loads(args.calibration.read_text())
        args.output.mkdir(parents=True, exist_ok=True)
        if args.execute:
            with powered_follower(args.port) as robot:
                if args.release_held:
                    model = load_model(args.model)
                    pivot = model.body("shoulder").pos[:2] * 1000
                    _, _, point = measured_pose(robot, model, mujoco.MjData(model))
                    image = save_frame(OVERHEAD_CAMERA, args.output / "before-release-overhead.jpg")
                    bowl = detect_bowl(image, calibration, args.rim_mm, pivot)
                    release_over_bowl(robot, point, image, calibration, bowl, pivot, args.output)
                else:
                    drop_held(robot, args.model, calibration, args.rim_mm, args.output, args.approach_only)
        else:
            model = load_model(args.model)
            image = save_frame(OVERHEAD_CAMERA, args.output / "before-overhead.jpg")
            pivot = model.body("shoulder").pos[:2] * 1000
            print(json.dumps(detect_bowl(image, calibration, args.rim_mm, pivot)))
    except (OSError, ValueError, KeyError, RuntimeError) as error:
        parser.exit(1, f"Bowl drop stopped: {error}\n")


if __name__ == "__main__":
    main()
