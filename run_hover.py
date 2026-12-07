"""Feedback-paced joint motion for the SO-101 follower."""

import math
import time


DEFAULT_PORT = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5C82108970-if00"
JOINTS = ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")
TRACKING_LIMIT_DEG = 4.0
START_LIMIT_DEG = 1.0
HOLD_LIMIT_DEG = 8.0
SETTLE_LIMIT_DEG = 2.0
WAYPOINT_SPACING_DEG = 6.0
WAYPOINT_TOLERANCE_DEG = 6.0
MAX_COMMAND_LEAD_DEG = WAYPOINT_SPACING_DEG + WAYPOINT_TOLERANCE_DEG
GOAL_SPEED_TICKS_PER_SECOND = 75
WAYPOINT_TIMEOUT_SECONDS = 3.0


def tracking_error(actual, expected):
    return max(abs(actual[name] - target) for name, target in expected.items())


def joint_positions(robot):
    observation = robot.get_observation()
    return {name: observation[f"{name}.pos"] for name in JOINTS}


def move_segment(robot, start, goal, settle_limit=SETTLE_LIMIT_DEG):
    steps = max(1, math.ceil(tracking_error(start, goal) / WAYPOINT_SPACING_DEG))
    actual = start
    for index in range(1, steps + 1):
        fraction = index / steps
        position = {name: start[name] + fraction * (goal[name] - start[name]) for name in JOINTS}
        initial_error = tracking_error(actual, position)
        if initial_error > MAX_COMMAND_LEAD_DEG + 1e-6:
            raise RuntimeError(f"Next waypoint is {initial_error:.1f}° from the measured pose.")

        # Send the absolute waypoint as in the LeRobot tutorial. Firmware limits speed.
        sent = robot.send_action({f"{name}.pos": value for name, value in position.items()})
        target = {name: sent[f"{name}.pos"] for name in JOINTS}
        tolerance = settle_limit if index == steps else WAYPOINT_TOLERANCE_DEG
        deadline = time.monotonic() + WAYPOINT_TIMEOUT_SECONDS
        while True:
            actual = joint_positions(robot)
            error = tracking_error(actual, target)
            if error <= tolerance:
                break
            if error > initial_error + TRACKING_LIMIT_DEG or time.monotonic() >= deadline:
                joint = max(JOINTS, key=lambda name: abs(actual[name] - target[name]))
                raise RuntimeError(
                    f"{joint} stopped {error:.1f}° from its target "
                    f"({actual[joint]:.1f}° measured, {target[joint]:.1f}° sent)."
                )
            time.sleep(0.1)



def prepare_start(bus, expected):
    # Avoid re-running follower setup while an already configured arm is holding.
    reuse_connection = False
    try:
        bus.connect(handshake=False)
        bus.set_baudrate(1_000_000)
        if not bus.is_calibrated:
            raise RuntimeError("Follower calibration differs from its motor registers.")
        actual = bus.sync_read("Present_Position", num_retry=2)
        if tracking_error(actual, expected) > START_LIMIT_DEG:
            raise RuntimeError("The arm has moved since this path was checked.")
        torque = set(bus.sync_read("Torque_Enable", normalize=False, num_retry=2).values())
        if torque not in ({0}, {1}):
            raise RuntimeError("The motors disagree on whether torque is enabled.")
        if any(bus.sync_read("Operating_Mode", normalize=False, num_retry=2).values()):
            raise RuntimeError("A motor is outside position mode.")
        if torque == {1}:
            goal = bus.sync_read("Goal_Position", num_retry=2)
            moving = bus.sync_read("Moving", normalize=False, num_retry=2)
            if any(moving.values()) or tracking_error(actual, goal) > HOLD_LIMIT_DEG:
                raise RuntimeError("The arm must settle at its hold position before restarting.")
            acceleration = bus.sync_read("Acceleration", normalize=False, num_retry=2)
            if set(acceleration.values()) != {254}:
                raise RuntimeError("The powered follower has not completed normal motor setup.")
            reuse_connection = True
            return

        # Preload hold targets before a cold follower connection enables torque.
        raw = bus.sync_read("Present_Position", normalize=False, num_retry=2)
        bus.sync_write("Goal_Position", raw, normalize=False, num_retry=1)
        if bus.sync_read("Goal_Position", normalize=False, num_retry=2) != raw:
            raise RuntimeError("Could not preload the current positions.")
    finally:
        if bus.is_connected and not reuse_connection:
            bus.disconnect(disable_torque=False)
