#!/usr/bin/env python3

from aloha.robot_utils import (
    sleep_arms_local,
    disable_gravity_compensation,
    load_yaml_file,
)
import argparse
import math
from interbotix_common_modules.common_robot.robot import (
    create_interbotix_global_node,
    robot_shutdown,
    robot_startup,
)
from interbotix_xs_modules.xs_robot.arm import InterbotixManipulatorXS
from pathlib import Path
from typing import Dict, Sequence


# Must mirror robot_utils.sleep_arms_local(); that helper hardcodes this pose.
SLEEP_POSE_LOCAL = [0.0, -2.049999952316284, 1.7000000476837158, 0.0, 1.0, 0.0]


def validate_sleep_motion(name, current, targets, lower, upper):
    """Reject unsafe commands before torque changes, but clamp the sleep pose.

    sleep_arms_local() hardcodes [0, -2.05, 1.70, 0, 1.0, 0]. On the vx300s the
    shoulder lower limit is -1.8515 and the elbow upper limit is 1.6045, so the
    servo firmware has always clamped those two joints at the limit. Clamp the
    target explicitly and warn instead of aborting the whole shutdown.
    """
    if not (len(current) == len(lower) == len(upper) == 6):
        raise RuntimeError(f'{name}: incomplete six-joint feedback or limits; no sleep motion sent')
    if any(
        not math.isfinite(float(q)) or q < lo - 0.02 or q > hi + 0.02
        for q, lo, hi in zip(current, lower, upper)
    ):
        raise RuntimeError(f'{name}: current outside configured joint limits: {current}; no sleep motion sent')
    clamped = []
    for positions in targets:
        if len(positions) != 6 or any(not math.isfinite(float(q)) for q in positions):
            raise RuntimeError(f'{name}: target not a finite six-joint pose: {positions}; no sleep motion sent')
        fixed = [min(max(float(q), float(lo)), float(hi)) for q, lo, hi in zip(positions, lower, upper)]
        if any(abs(f - q) > 1e-9 for f, q in zip(fixed, positions)):
            print(f'{name}: WARNING configured target {list(positions)} exceeds motor limits; clamped to {fixed}')
        clamped.append(fixed)
    return clamped


def main() -> None:
    """
    Main function to parse command-line arguments, initialize robot configurations,
    and send selected robots to their sleep positions.
    """
    # Parse command-line arguments
    argparser = argparse.ArgumentParser(
        prog='sleep',
        description='Sends arms to their sleep poses',
    )
    argparser.add_argument(
        '-a', '--all',
        help='If set, also sleeps leader arms',
        action='store_true',
        default=False,
    )
    argparser.add_argument(
        '-r', '--robot',
        required=True,
        help='Specify the robot configuration to use: aloha_solo, aloha_stationary, or aloha_mobile.'
    )
    args = argparser.parse_args()

    # Load robot configuration
    robot_base = args.robot

    base_path = Path('/root/interbotix_ws/src/aloha/config')

    config = load_yaml_file('robot', robot_base, base_path).get('robot', {})

    # Calculate time step for movement based on FPS from config
    dt = 1 / config.get('fps', 50)

    # Create a global ROS node
    node = create_interbotix_global_node('aloha')

    # Dictionary to store robots
    robots: Dict[str, InterbotixManipulatorXS] = {}

    # Initialize leader arms
    for leader in config.get('leader_arms', []):
        print(f"Initializing leader arm: {leader['name']}")
        robots[leader['name']] = InterbotixManipulatorXS(
            robot_model=leader['model'],
            robot_name=leader['name'],
            node=node,
            iterative_update_fk=False,
        )

    # Initialize follower arms
    for follower in config.get('follower_arms', []):
        print(f"Initializing follower arm: {follower['name']}")
        robots[follower['name']] = InterbotixManipulatorXS(
            robot_model=follower['model'],
            robot_name=follower['name'],
            node=node,
            iterative_update_fk=False,
        )

    # Perform robot startup actions
    robot_startup(node)

    # Determine which bots to put to sleep (all if '--all' flag is set, else only followers)
    bots_to_sleep: Sequence[InterbotixManipulatorXS] = (
        list(robots.values()) if args.all else [
            bot for name, bot in robots.items() if 'follower' in name]
    )

    # Validate all selected arms before changing torque or publishing movement.
    for bot in bots_to_sleep:
        info = bot.arm.group_info
        validated = validate_sleep_motion(
            bot.robot_name, bot.arm.get_joint_positions(),
            [[0.0, -0.96, 1.16, 0.0, -0.3, 0.0], SLEEP_POSE_LOCAL],
            list(info.joint_lower_limits), list(info.joint_upper_limits))
        print(f'{bot.robot_name}: sleep target {SLEEP_POSE_LOCAL}')
        if validated[1] != SLEEP_POSE_LOCAL:
            print(f'{bot.robot_name}: NOTE the arm stops at the motor limit, not at the requested pose')

    for name, bot in robots.items():
        if args.all and 'leader' in name:
            disable_gravity_compensation(bot)

    # Do not energize grippers: the old remembered close target belongs to
    # the dual-GelSight setup and can press the remaining pad.
    for bot in bots_to_sleep:
        bot.core.robot_torque_enable('single', 'gripper', False)
        bot.core.robot_torque_enable('group', 'arm', True)

    # Move selected bots to their sleep positions
    sleep_arms_local(bots_to_sleep, home_first=True, dt=dt)

    # Perform robot shutdown actions
    robot_shutdown(node)


if __name__ == "__main__":
    main()
