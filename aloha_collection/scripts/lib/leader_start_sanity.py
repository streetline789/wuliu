"""Read-only joint feedback check before the ALOHA opening ceremony."""

import math


JOINT_NAMES = (
    "waist", "shoulder", "elbow", "forearm_roll", "wrist_angle", "wrist_rotate"
)
MAX_ABSOLUTE_ARM_RAD = 6.5
MAX_ABSOLUTE_GRIPPER_RAD = 4.0
MAX_START_GAP_RAD = 1.25


def verify_start_feedback(robots, start_arm_pose):
    """Reject invalid or unexpectedly distant feedback before motor commands.

    The allowed gap includes the existing sleep-to-start shoulder movement
    (about 1.09 rad). It is an operational gate, not a calibrated joint limit.
    """
    target = [float(value) for value in start_arm_pose]
    if len(target) != len(JOINT_NAMES):
        raise RuntimeError("启动姿态预检未通过：起点关节数不是 6，未发送复位动作。")

    for name, bot in robots.items():
        raw = bot.arm.get_joint_positions()
        try:
            actual = [float(value) for value in raw]
        except (TypeError, ValueError) as exc:
            raise RuntimeError(
                f"启动姿态预检未通过：{name} 关节反馈无法读取，未发送复位动作。"
            ) from exc
        if len(actual) != len(JOINT_NAMES):
            raise RuntimeError(
                f"启动姿态预检未通过：{name} 关节数 {len(actual)}，未发送复位动作。"
            )
        for joint_name, position, goal in zip(JOINT_NAMES, actual, target):
            if not math.isfinite(position) or abs(position) > MAX_ABSOLUTE_ARM_RAD:
                raise RuntimeError(
                    f"启动姿态预检未通过：{name}/{joint_name} 反馈 {position:.3f} rad "
                    f"超出合理范围，未发送复位动作。"
                )
            gap = abs(position - goal)
            if gap > MAX_START_GAP_RAD:
                raise RuntimeError(
                    f"启动姿态预检未通过：{name}/{joint_name} 距起点 {gap:.3f} rad "
                    f"超过 {MAX_START_GAP_RAD:.2f} rad，未发送复位动作。"
                )
        gripper = float(bot.gripper.get_gripper_position())
        if not math.isfinite(gripper) or abs(gripper) > MAX_ABSOLUTE_GRIPPER_RAD:
            raise RuntimeError(
                f"启动姿态预检未通过：{name}/gripper 反馈 {gripper:.3f} rad "
                f"超出合理范围，未发送复位动作。"
            )

    print("[启动姿态预检] 四臂关节反馈在合理范围内。", flush=True)
