"""Explicit, bounded operator-controlled release of ALOHA leader motor torque."""

import select
import sys


def offer_leader_torque_release(leader_bots, torque_off_fn, input_fn=input,
                                timeout_s=10):
    """Release each leader separately only when its arm is supported.

    This must run while the robot ROS service is still available. The operator
    supports one leader and places it in its cradle before
    confirming release of the other. Unconfirmed leaders retain their state.
    A missing or broken terminal input never blocks episode saving indefinitely.
    """
    released = []
    for name, confirmation in (("leader_left", "RELEASE_LEFT"),
                               ("leader_right", "RELEASE_RIGHT")):
        bot = leader_bots.get(name)
        if bot is None:
            continue
        print(f"[遥臂力矩] {name} 的实际力矩状态未验证。", flush=True)
        print(f"[遥臂力矩] 请扶稳 {name}；释放后放入支架，再处理另一只遥臂。", flush=True)
        try:
            if input_fn is input:
                print(f"[遥臂力矩] {timeout_s} 秒内输入 {confirmation} 并回车才会释放；"
                      "无输入将跳过。", flush=True)
                readable, _, _ = select.select([sys.stdin], [], [], timeout_s)
                if not readable:
                    print("[遥臂力矩] 输入超时；未发送释放命令。", flush=True)
                    break
            answer = input_fn(
                f"[遥臂力矩] 输入 {confirmation} 仅释放 {name}；直接回车保持现状: "
            ).strip()
        except (EOFError, KeyboardInterrupt, OSError, ValueError):
            print("\n[遥臂力矩] 未收到确认，余下遥臂保持现状。", flush=True)
            break
        if answer != confirmation:
            print(f"[遥臂力矩] {name} 保持现状。", flush=True)
            continue
        torque_off_fn(bot)
        print(f"[遥臂力矩] 已向 {name} 发出关闭力矩命令；请扶稳并观察。", flush=True)
        released.append(name)
    print("[遥臂力矩] 若仍有明显阻力或发热，应关闭对应机械臂电源。", flush=True)
    return released
