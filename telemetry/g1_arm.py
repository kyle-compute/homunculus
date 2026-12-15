"""G1 arm vocabulary shared by the offline simulator and the tracked command wrapper."""
import math
import re

from homunculus.models import HandPostureGoal, ToolPoseDelta, ToolPoseGoal
from homunculus.smooth import JointSmoothGoal

SIDES = ("right", "left", "both")
AXES = {"reach": (0, 1), "retract": (0, -1), "lift": (2, 1), "lower": (2, -1),
        "inward": (1, -1), "outward": (1, 1)}
JOINTS = {"roll": ("wrist_roll", 1), "bend": ("elbow", -1), "straighten": ("elbow", 1)}
POSTURES = {"open": "open", "close": "closed"}
LENGTH = {"mm": .001, "cm": .01, "m": 1}
ANGLE = {"deg": math.pi / 180, "rad": 1}


def quantity(word, units, *, signed=False):
    match = re.fullmatch(r"([+-]?(?:[0-9]+(?:\.[0-9]+)?|\.[0-9]+))([a-z]*)", word)
    if not match or match[2] not in units:
        if signed and word == "0":
            return 0.0
        raise ValueError(f"Expected a number with units ({', '.join(units)}), got {word!r}")
    value = float(match[1]) * units[match[2]]
    if not math.isfinite(value) or (not signed and value <= 0):
        raise ValueError(f"Invalid amount {word!r}. Use a positive distance or bend angle.")
    return value


def plan(side, words, *, simulation):
    """Parse the whole plan before dispatch. Each entry represents one finite goal."""
    if side not in SIDES or not words:
        raise ValueError("Choose right, left or both and supply an action")
    result = []
    hand = "both_hands" if side == "both" else side + "_hand"
    while words:
        verb = words[0]
        count = 3 if verb == "move" else int(verb in AXES or verb in JOINTS or verb == "shape")
        if len(words) <= count:
            raise ValueError(f"{verb} needs {count} argument(s)")
        args = words[1:count+1]
        label = " ".join(words[:count+1])
        words = words[count+1:]
        if side == "both" and verb not in ("ready", "reach", "retract", "lift", "lower", "move"):
            raise ValueError("Paired goals translate both tools together. Choose one side for this action.")
        if verb in JOINTS:
            joint, sign = JOINTS[verb]
            angle = sign * quantity(args[0], ANGLE, signed=verb == "roll")
            if not angle:
                raise ValueError("Choose a nonzero angle")
            action = JointSmoothGoal(profile="joints.smooth/1", target=side + "_arm",
                                     delta_positions={f"{side}_{joint}_joint": angle})
        elif verb in POSTURES or verb == "shape":
            posture = args[0] if verb == "shape" else POSTURES[verb]
            if not re.fullmatch(r"[a-z][a-z0-9_]*", posture):
                raise ValueError("Expected a named hand posture")
            action = HandPostureGoal(profile="hand.posture/1", target=hand, posture=posture)
        else:
            if verb == "ready":
                if not simulation or result:
                    raise ValueError("ready is only for the first move of a fresh simulation")
                delta = [.07, 0, .05]
            elif verb == "move":
                delta = [quantity(x, LENGTH, signed=True) for x in args]
                if not any(delta):
                    raise ValueError("Choose a nonzero displacement")
            elif verb in AXES:
                axis, sign = AXES[verb]
                if axis == 1 and side == "right":
                    sign *= -1
                delta = [0.0, 0.0, 0.0]
                delta[axis] = sign * quantity(args[0], LENGTH)
            else:
                raise ValueError(f"Unknown arm action {verb!r}")
            action = ToolPoseGoal(profile="tool.pose.linear/1", target=hand,
                                  frame_id="world" if simulation else "torso_link",
                                  delta_pose=ToolPoseDelta(position_m=delta))
        result.append((label, action))
    return result


def tracked_goal(words):
    """Translate one explicit tracked step without creating a client or dispatching it."""
    if len(words) < 3 or words[-1] not in ("--dry-run", "--wait"):
        raise ValueError("Expected SIDE ACTION [AMOUNT] followed by --dry-run or --wait")
    actions = plan(words[0], words[1:-1], simulation=False)
    if len(actions) != 1:
        raise ValueError("Use batch --dry-run or batch --async for a sequence. --wait is for a single goal.")
    _, action = actions[0]
    target = ["--on", action.target]
    if isinstance(action, ToolPoseGoal):
        args = ["pose", *target, "--frame", action.frame_id, "--delta",
                *map(str, action.delta_pose.position_m)]
    elif isinstance(action, JointSmoothGoal):
        name, delta = next(iter(action.delta_positions.items()))
        args = ["joints", *target, name + ("+=" if delta > 0 else "-=") + str(abs(delta))]
    else:
        args = ["hand", *target, action.posture]
    return ["goal", *args, words[-1]]
