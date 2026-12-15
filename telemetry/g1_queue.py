"""Compile tracked G1 requests into finite Homunculus actions. No robot I/O."""
import argparse
import math
import shlex

from homunculus.models import BaseVelocityGoal, HandPostureGoal, ToolPoseDelta, ToolPoseGoal
from homunculus.smooth import JointSmoothGoal
from g1_arm import plan


def number(raw):
    value = float(raw)
    if not math.isfinite(value):
        raise ValueError("Expected a finite number")
    return value


def parse_goal(words):
    """Only accept motion fields. Session, ordering and execution flags belong to the batch."""
    parser = argparse.ArgumentParser(prog="goal", allow_abbrev=False)
    commands = parser.add_subparsers(dest="kind", required=True)
    move = commands.add_parser("move", allow_abbrev=False)
    base = commands.add_parser("base", allow_abbrev=False)
    for p in (move, base):
        p.add_argument("--forward", type=number, default=0.)
        p.add_argument("--left", type=number, default=0.)
    move.add_argument("--turn", type=number, default=0.)
    move.add_argument("--speed", type=number)
    move.add_argument("--yaw-rate", type=number)
    base.add_argument("--duration", type=number, required=True)
    base.add_argument("--yaw", type=number, default=0.)
    hand = commands.add_parser("hand", allow_abbrev=False)
    hand.add_argument("--on", choices=("left_hand", "right_hand"), required=True)
    hand.add_argument("posture")
    pose = commands.add_parser("pose", allow_abbrev=False)
    pose.add_argument("--on", choices=("left_hand", "right_hand", "both_hands"), required=True)
    pose.add_argument("--frame", choices=["torso_link"], default="torso_link")
    pose.add_argument("--speed", type=number)
    pose.add_argument("--delta", nargs=3, type=number)
    pose.add_argument("--orientation", nargs=4, type=number)
    pose.add_argument("position", nargs="*", type=number)
    joints = commands.add_parser("joints", allow_abbrev=False)
    joints.add_argument("--on", choices=("left_arm", "right_arm"), required=True)
    joints.add_argument("angles", nargs="+")
    a = parser.parse_args(words)
    if a.kind == "move":
        from homunculus.move import BaseMoveGoal
        if not (a.forward or a.left or a.turn):
            raise ValueError("Expected a distance or turn")
        return BaseMoveGoal(profile="base.planar_move/1", target="base", forward_m=a.forward, left_m=a.left,
                            turn_rad=math.radians(a.turn), speed_m_s=a.speed, yaw_rate_rad_s=a.yaw_rate)
    if a.kind == "base":
        return BaseVelocityGoal(profile="base.planar_velocity/1", target="base", forward_m_s=a.forward,
                                left_m_s=a.left, yaw_rate_rad_s=a.yaw, duration_s=a.duration)
    if a.kind == "hand":
        return HandPostureGoal(profile="hand.posture/1", target=a.on, posture=a.posture)
    if a.kind == "joints":
        absolute, relative = {}, {}
        for arg in a.angles:
            key, eq, value = arg.partition("=")
            name = key.rstrip("+-")
            if not eq or not name or name in absolute or name in relative:
                raise ValueError("Expected unique JOINT=ANGLE, JOINT+=ANGLE or JOINT-=ANGLE")
            if key == name:
                absolute[name] = number(value)
            elif key in (name + "+", name + "-"):
                relative[name] = number(value) * (-1 if key.endswith("-") else 1)
            else:
                raise ValueError("Invalid joint assignment")
        return JointSmoothGoal(profile="joints.smooth/1", target=a.on, positions=absolute, delta_positions=relative)
    if a.delta and not a.position and not a.orientation:
        return ToolPoseGoal(profile="tool.pose.linear/1", target=a.on, frame_id=a.frame,
                            delta_pose=ToolPoseDelta(position_m=a.delta), speed_m_s=a.speed)
    if len(a.position) == 3 and a.orientation and not a.delta:
        return ToolPoseGoal(profile="tool.pose.linear/1", target=a.on, frame_id=a.frame,
                            position_m=a.position, orientation_xyzw=a.orientation, speed_m_s=a.speed)
    raise ValueError("Use --delta X Y Z or absolute X Y Z with --orientation QX QY QZ QW")


def compile_commands(commands):
    """One planner call can submit goals and collect evidence without waiting.

    Readbacks are last so a camera result can never silently authorize later motion.
    """
    items, reads = [], []
    for command in commands:
        words = shlex.split(command)
        if words in (["observe-latest"], ["status"]) or (
                len(words) == 3 and words[:2] == ["goal", "inspect"]
                and (words[2] == "tail" or words[2].startswith("goal-"))):
            reads.append(words)
            continue
        if reads:
            raise ValueError("Readbacks end the batch. Plan the next motion after inspecting the result.")
        if words[:1] == ["arm"] and len(words) >= 3:
            for label, action in plan(words[1], words[2:], simulation=False):
                items.append((["arm", words[1], *label.split()], action))
        elif words[:1] == ["goal"]:
            items.append((words, parse_goal(words[1:])))
        else:
            raise ValueError("Expected a quoted goal or arm command")
    if not items and not reads:
        raise ValueError("Empty batch")
    return items, reads
