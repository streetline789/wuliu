"""Small, dependency-free gripper command guard for teleop and recording."""

import math


# At 30 Hz this bounds each command change to 0.15 rad. Slew from the
# previous command, not measured feedback, so servo tracking error does
# not prevent the command from reaching its requested position.
MAX_GRIPPER_SPEED_RAD_S = 4.5


def slew_toward(desired: float, observed: float, max_change: float) -> float:
    """Bound one commanded step using the current measured position."""
    if not all(math.isfinite(x) for x in (desired, observed, max_change)):
        raise ValueError("Gripper target or feedback is not finite")
    if max_change <= 0:
        raise ValueError("Gripper step limit must be positive")
    return max(observed - max_change, min(observed + max_change, desired))
