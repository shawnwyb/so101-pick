"""Operate the SO-101 cube picker from a command shell."""

import argparse
import json
from pathlib import Path
from tempfile import mkdtemp
import time

import cv2
import mujoco
import numpy as np
from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

from autonomous_pick import approach, block_catalog, camera_frame, choose_block, grasp_and_verify
from bowl_drop import drop_held, leave_bowl, locate_bowl, safe_path
from detect_blocks import OVERHEAD_CAMERA
from pick_block import MODEL, check_pose, load_model, measured_pose, move_tool, powered_follower, set_model_pose
from preview_pick import ARM_JOINTS
from run_hover import DEFAULT_PORT, joint_positions, move_segment


ROOT = Path(__file__).resolve().parent
SETUP = ROOT / ".cache" / "robot-cli"
# Lift clear before sweeping. Keep the powered fold short of the elbow stop.
LIFTED_FOLD_DEG = np.array([3.0, -93.0, 85.0, 53.0, 80.0])
# Parked high enough that normal settle error stays clear of the table and
# contact limits. The previous 68° wrist fold settled into model-invalid
# poses (tool ~10 mm), blocking the next pick's fold validation.
REST_JOINTS_DEG = np.array([3.0, -90.0, 82.0, 60.0, 80.0])
REST_TOLERANCE_DEG = 5.0
EXIT_NOTICE = "CLI closed. Motor torque is unchanged."
HELP = """scan        List visible cubes and their pickup status
pick [ID]   Pick one cube, verify the drop, and return to rest
all         Rescan and pick until no reachable cubes remain, then rest
rest        Lower to the folded position
wake supported     Enable torque at the supported fold and lift clear
release supported  Turn torque off after you support the arm
help        Show commands
quit        Exit with motor torque unchanged"""


def move_fold(robot, model, bowl, goal):
    data = mujoco.MjData(model)
    q, gripper, point = measured_pose(robot, model, data)
    if not safe_path(model, bowl, [q, goal], gripper):
        raise RuntimeError("Could not plan a clear route for the fold.")
    if np.max(np.abs(q - goal)) <= REST_TOLERANCE_DEG:
        return point
    bus = robot.bus
    speeds = bus.sync_read("Goal_Velocity", list(ARM_JOINTS), normalize=False, num_retry=2)
    bus.sync_write("Goal_Velocity", dict.fromkeys(ARM_JOINTS, 70), normalize=False, num_retry=1)
    try:
        move_segment(
            robot, dict(zip(ARM_JOINTS, q)), dict(zip(ARM_JOINTS, goal)),
            settle_limit=REST_TOLERANCE_DEG,
        )
    finally:
        bus.sync_write("Goal_Velocity", speeds, normalize=False, num_retry=1)
    q, gripper, point = measured_pose(robot, model, data)
    if not safe_path(model, bowl, [q, q], gripper):
        raise RuntimeError("The measured fold has insufficient clearance.")
    return point


def rest(robot, model_path, bowl):
    model = load_model(model_path, bowl)
    data = mujoco.MjData(model)
    q, gripper, point = measured_pose(robot, model, data)
    if np.max(np.abs(q - REST_JOINTS_DEG)) > REST_TOLERANCE_DEG:
        rest_xy = set_model_pose(model, data, LIFTED_FOLD_DEG, gripper)[:2]
        leave_bowl(robot, model_path, bowl, rest_xy)
        q, gripper, point = measured_pose(robot, model, data)
        if point[2] < 38 and np.max(np.abs(q - LIFTED_FOLD_DEG)) > REST_TOLERANCE_DEG:
            move_tool(robot, model, np.r_[point[:2], 47.0])
        move_fold(robot, model, bowl, LIFTED_FOLD_DEG)
    point = move_fold(robot, model, bowl, REST_JOINTS_DEG)
    print(f"At folded rest with torque on. Tool height {point[2]:.1f} mm.")


def wake_target(model, start, gripper):
    """Lift away from the folded end stop before moving across the table."""
    data = mujoco.MjData(model)
    goal = start.copy()
    goal[2] = min(start[2], 82.0)
    goal[3] = min(start[3], LIFTED_FOLD_DEG[3])
    prior_overlap = np.inf
    prior_height = -np.inf
    for fraction in np.linspace(0, 1, 80):
        height = set_model_pose(model, data, start + fraction * (goal - start), gripper)[2]
        overlap = 0.0
        for contact in data.contact:
            if contact.dist >= -0.001:
                continue
            bodies = {
                model.body(model.geom_bodyid[geom]).name for geom in contact.geom
            }
            if bodies != {"shoulder", "lower_arm"}:
                raise RuntimeError("The folded lift would hit another part of the arm or bench.")
            overlap = max(overlap, -contact.dist)
        if overlap > prior_overlap + .00005 or height < prior_height - .2:
            raise RuntimeError("The folded lift would increase interference or lower the wrist.")
        prior_overlap, prior_height = overlap, height
    if prior_overlap or prior_height < 38:
        raise RuntimeError("The arm cannot clear the folded pose from here.")
    return goal


class Bench:
    def __init__(self, args):
        self.args = args
        self.last_scan = None
        self.calibration = json.loads(args.calibration.read_text())
        self.reference = json.loads(args.reference.read_text())
        self.bowl_reference = cv2.imread(str(args.bowl_reference))
        if self.bowl_reference is None:
            raise ValueError(f"Could not read bowl reference {args.bowl_reference}.")
        self.model = load_model(args.model)
        self.pivot = self.model.body("shoulder").pos[:2] * 1000
        args.output.mkdir(parents=True, exist_ok=True)
        self.output = Path(mkdtemp(prefix="session-", dir=args.output))
        self.run = 0

    def snapshot(self, path):
        return camera_frame(OVERHEAD_CAMERA, path)

    def bowl(self, frame):
        return locate_bowl(
            frame, self.calibration, self.args.rim_mm, self.pivot, self.bowl_reference,
        )

    def catalog(self, frame):
        return block_catalog(frame, self.calibration, self.reference)

    def scan(self):
        self.last_scan = self.catalog(self.snapshot(self.output / "scan.jpg"))
        if not self.last_scan:
            print("No cubes visible.")
        for item in self.last_scan:
            print(f'{item["index"]:2}  {item["pixel"]}  {item["reason"] or "available"}')

    def rest(self):
        bowl = self.bowl(self.snapshot(self.output / "before-rest.jpg"))
        with powered_follower(self.args.port) as robot:
            rest(robot, self.args.model, bowl)
        self.last_scan = None

    def release(self):
        with powered_follower(self.args.port) as robot:
            bus = robot.bus
            bus.sync_write("Torque_Enable", dict.fromkeys(bus.motors, 0), normalize=False, num_retry=1)
            torque = bus.sync_read("Torque_Enable", normalize=False, num_retry=2)
            if set(torque) != set(bus.motors) or any(torque.values()):
                raise RuntimeError("Could not confirm torque was released on every joint.")
        print("Torque is off on all six joints.")

    def wake(self):
        robot = SO101Follower(
            SO101FollowerConfig(port=self.args.port, id="so101_follower", disable_torque_on_disconnect=False)
        )
        bus = robot.bus
        try:
            bus.connect(handshake=False)
            bus.set_baudrate(1_000_000)
            torque = set(bus.sync_read("Torque_Enable", normalize=False, num_retry=2).values())
            if torque == {1}:
                print("Torque is already on.")
                return
            if torque != {0} or not bus.is_calibrated:
                raise RuntimeError("Wake requires all motors off and matching calibration.")
            raw = bus.sync_read("Present_Position", normalize=False, num_retry=2)
            time.sleep(.25)
            if bus.sync_read("Present_Position", normalize=False, num_retry=2) != raw:
                raise RuntimeError("The arm is moving. Leave it stationary on its support.")
            start, gripper, _ = measured_pose(robot, self.model, mujoco.MjData(self.model))
            folded = [REST_JOINTS_DEG]
            manual_path = SETUP / "manual-rest.json"
            if manual_path.is_file():
                manual = json.loads(manual_path.read_text())["joints"]
                folded.append(np.array([manual[name] for name in ARM_JOINTS]))
            if all(np.max(np.abs(start - pose)) > REST_TOLERANCE_DEG for pose in folded):
                raise RuntimeError("Wake requires the arm to be in its supported folded position.")
            goal = wake_target(self.model, start, gripper)
            bus.sync_write("Goal_Position", raw, normalize=False, num_retry=1)
            if bus.sync_read("Goal_Position", normalize=False, num_retry=2) != raw:
                raise RuntimeError("Could not preload the current joint positions.")
        finally:
            if bus.is_connected:
                bus.disconnect(disable_torque=False)

        try:
            robot.connect(calibrate=False)
            actual = joint_positions(robot)
            if max(abs(actual[name] - start[i]) for i, name in enumerate(ARM_JOINTS)) > 2:
                raise RuntimeError("The arm shifted during wake.")
            speeds = bus.sync_read("Goal_Velocity", list(ARM_JOINTS), normalize=False, num_retry=2)
            bus.sync_write("Goal_Velocity", dict.fromkeys(ARM_JOINTS, 60), normalize=False, num_retry=1)
            try:
                move_segment(robot, actual, dict(zip(ARM_JOINTS, goal)), settle_limit=5)
            finally:
                bus.sync_write("Goal_Velocity", speeds, normalize=False, num_retry=1)
            joints, jaw, height = measured_pose(robot, self.model, mujoco.MjData(self.model))
            check_pose(self.model, mujoco.MjData(self.model), joints, jaw)
            if height[2] < 34:
                raise RuntimeError("The arm did not lift clear of its support.")
            print("Torque is on and the arm is ready.")
        finally:
            if robot.is_connected:
                robot.disconnect()
        self.last_scan = None

    def pickup(self, robot, frame, pixel, target, output):
        bowl = self.bowl(frame)
        joints, _, _ = measured_pose(robot, self.model, mujoco.MjData(self.model))
        if np.max(np.abs(joints - REST_JOINTS_DEG)) <= REST_TOLERANCE_DEG:
            move_fold(robot, load_model(self.args.model, bowl), bowl, LIFTED_FOLD_DEG)
        leave_bowl(robot, self.args.model, bowl, target)
        print(f"Picking cube at {pixel} px.", flush=True)
        approach(robot, self.model, target, self.reference, output)
        grasp_and_verify(robot, self.model, self.reference, output)
        drop_held(
            robot, self.args.model, self.calibration, self.args.rim_mm, output / "bowl",
            reference_frame=self.bowl_reference,
        )

    def pick(self, number=None, repeat=False):
        if number is not None and self.last_scan is not None:
            selected = next((item for item in self.last_scan if item["index"] == number), None)
            if selected is None or selected["reason"]:
                raise ValueError(f"Cube {number} is unavailable in the last scan.")
        else:
            selected = None
        self.last_scan = None
        completed = []
        with powered_follower(self.args.port) as robot:
            while True:
                self.run += 1
                output = self.output / f"pick-{self.run:02}"
                output.mkdir()
                frame = self.snapshot(output / "selection.jpg")
                if repeat and not any(item["reason"] is None for item in self.catalog(frame)):
                    print(f"No reachable cubes remain. Deposited {len(completed)}.")
                    break
                pixel, target = choose_block(
                    frame, self.calibration, self.reference,
                    target_index=number if selected is None else None,
                    target_pixel=selected["pixel"] if selected else None,
                )
                if any(np.linalg.norm(np.subtract(pixel, previous)) < 18 for previous in completed):
                    raise RuntimeError("A previously picked target is still visible at the same location.")
                self.pickup(robot, frame, pixel, target, output)
                completed.append(pixel)
                if not repeat:
                    break
            bowl = self.bowl(self.snapshot(self.output / "before-rest.jpg"))
            rest(robot, self.args.model, bowl)

    def command(self, words):
        if not words:
            return True
        command, *values = words
        if command == "pick" and len(values) <= 1:
            number = int(values[0]) if values else None
            if number is not None and number < 1:
                raise ValueError("Use a positive cube ID from scan.")
            self.pick(number)
        elif command in ("wake", "release"):
            if values != ["supported"]:
                raise ValueError(f"Support the arm, clear your hands, then enter {command} supported.")
            if command == "wake":
                self.wake()
            else:
                self.release()
        elif values:
            raise ValueError("Use help to see command syntax.")
        elif command == "scan":
            self.scan()
        elif command == "all":
            self.pick(repeat=True)
        elif command == "rest":
            self.rest()
        elif command == "help":
            print(HELP)
        elif command in ("quit", "exit"):
            return False
        else:
            raise ValueError(f"Unknown command {command!r}. Use help.")
        return True


def main():
    parser = argparse.ArgumentParser(description=__doc__, epilog=HELP, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--calibration", type=Path, default=SETUP / "table.json")
    parser.add_argument("--reference", type=Path, default=SETUP / "pickup.json")
    parser.add_argument("--bowl-reference", type=Path, default=SETUP / "bowl.jpg")
    parser.add_argument("--rim-mm", type=float, default=76.2)
    parser.add_argument("--model", type=Path, default=ROOT / MODEL)
    parser.add_argument("--port", default=DEFAULT_PORT)
    parser.add_argument("--output", type=Path, default=ROOT / "outputs" / "robot-cli")
    parser.add_argument("command", nargs="*", help="Run one command and exit")
    args = parser.parse_args()
    if not 30 <= args.rim_mm <= 130:
        parser.error("Rim height is outside the supported bench range.")
    errors = (OSError, KeyError, RuntimeError, ValueError)
    try:
        bench = Bench(args)
        if args.command:
            if not bench.command(args.command):
                print(EXIT_NOTICE)
            return
    except errors as error:
        parser.exit(1, f"Stopped: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130, "\nInterrupted. Torque remains on during motion.\n")
    print(f"SO-101 command shell. Type help for commands. Images saved in {bench.output}.")
    while True:
        try:
            if not bench.command(input("so101> ").split()):
                print(EXIT_NOTICE)
                return
        except EOFError:
            print(EXIT_NOTICE)
            return
        except KeyboardInterrupt:
            print("\nInterrupted. Torque remains on.")
            return
        except errors as error:
            print(f"Stopped: {error}")


if __name__ == "__main__":
    main()
