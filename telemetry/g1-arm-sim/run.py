"""G1 arm practice in an in-process MuJoCo world. No network or robot client.

From the workspace root: .venv/bin/python telemetry/g1-arm-sim/run.py
"""
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
from homunculus_g1.backend import G1Backend
from homunculus.journal import Journal
from homunculus.models import (
    TERMINAL_GOAL_STATES, GoalSubmit, HandPostureGoal, ServiceLimits, SessionOpen,
    ToolPoseDelta, ToolPoseGoal,
)
from homunculus.runtime import Principal, Runtime
from homunculus.smooth import JointSmoothGoal
from homunculus.studio_host import ManualClock

OUT = Path(__file__).resolve().parent
SIDES = ("left", "right")


def reach(side, x, y, z):
    return ToolPoseGoal(profile="tool.pose.linear/1", target=side + "_hand" if side != "both" else "both_hands",
                        frame_id="world", delta_pose=ToolPoseDelta(position_m=[x, y, z]), speed_m_s=0.10)


def fingers(side, posture):
    return HandPostureGoal(profile="hand.posture/1", target=side + "_hand", posture=posture)


def joint(name, angle):
    return JointSmoothGoal(profile="joints.smooth/1", target="right_arm",
                           positions={"right_" + name + "_joint": angle})


TRIALS = {
    "placement": [
        ("Right hand forward and up", reach("right", .07, 0, .05)),
        ("Left hand forward and up", reach("left", .07, 0, .05)),
        ("Lift both hands together", reach("both", 0, 0, .05)),
        ("Curl the right fingers", fingers("right", "closed")),
        ("Curl the left fingers", fingers("left", "closed")),
        ("Open the right hand", fingers("right", "open")),
        ("Open the left hand", fingers("left", "open")),
    ],
    "joints": [
        ("Swing the upper arm forward", joint("shoulder_pitch", -.55)),
        ("Bend the elbow", joint("elbow", .30)),
        ("Roll the wrist", joint("wrist_roll", .75)),
        ("Return the wrist", joint("wrist_roll", 0.0)),
        ("Return the elbow", joint("elbow", .85)),
        ("Lower the arm", joint("shoulder_pitch", .35)),
    ],
}


def sample(rt):
    obs = rt.observe().samples
    if not all(s.valid for s in obs.values()) or obs["base"].values["fallen"]:
        raise RuntimeError("Invalid measurement or fall")
    return {name: s.values for name, s in obs.items()}


def trial(name, actions, directory, *, output=OUT, pipeline=False):
    clock = ManualClock()
    backend = G1Backend(clock, clock_mode="stepped")
    with backend, Journal(directory / (name + ".sqlite"), "sim-boot") as journal:
        rt = Runtime("g1", backend, journal, boot_id="sim-boot", clock=clock, limits=ServiceLimits())
        rt.tick()
        client = Principal("arm-practice")
        context = rt.describe().context_id
        session = rt.open_session(client, SessionOpen(request_id="session", context_id=context, lifetime_wall_s=3600))
        frames, results = [], []

        def advance():
            clock.advance(rt.period_s)
            rt.tick()
            frames.append(backend._data.qpos.copy())

        for _ in range(round(.8 / rt.period_s)):
            advance()
        submitted = []
        # The original comparison trials deliberately settle between isolated moves.
        # For command sequences keep a rolling window of native successor goals.
        window = min(3, rt.describe().limits.max_queued_goals + 1) if pipeline else 1
        for i, (title, action) in enumerate(actions):
            before = sample(rt)
            start = len(frames)
            while len(submitted) < min(len(actions), i + window):
                k = len(submitted)
                parent = submitted[-1].goal_id if submitted and pipeline else None
                submitted.append(rt.submit_goal(client, GoalSubmit(
                    request_id=f"sim-{k}", session_id=session.session_id, context_id=context,
                    action=actions[k][1], after_goal_id=parent, max_wall_s=60.0)))
            g = submitted[i]
            for _ in range(round(10 / rt.period_s)):
                advance()
                g = rt.goal(g.goal_id)
                if g.state in TERMINAL_GOAL_STATES:
                    break
            terminal = len(frames)
            if not pipeline or i == len(actions)-1 or g.state != "succeeded":
                for _ in range(round(.65 / rt.period_s)):
                    advance()
            after = sample(rt)
            delta = {}
            for side in SIDES:
                def position(obs):
                    return np.array(obs[side + "_arm"]["tool"]["position_m"])
                delta[side] = ((position(after) - position(before)) * 1000).round(2).tolist()
            results.append(dict(title=title, action=action.model_dump(mode="json"), start=start, terminal=terminal,
                                goal_id=g.goal_id, accepted_ns=g.accepted_time_ns,
                                activated_ns=g.activated_time_ns, finished_ns=g.finished_time_ns,
                                end=len(frames), state=g.state, result=g.result.model_dump(mode="json") if g.result else None,
                                before=before, after=after, world_delta_mm=delta))
            stable = after["base"]["support"]["stable"]
            measured = "  ".join(f"{s} {delta[s]}" for s in SIDES
                                 if action.target == "both_hands" or action.target.startswith(s))
            if isinstance(action, HandPostureGoal):
                side = action.target.removesuffix("_hand")
                angle = after[action.target]["positions"][f"{side}_hand_middle_0_joint"]
                measured += f"  middle finger {angle:+.3f} rad"
            elif isinstance(action, ToolPoseGoal) and g.result:
                peak = g.result.measurements.get("peak_path_error_m")
                if peak is not None:
                    measured += f"  peak path error {1000*peak:.1f} mm"
            elif isinstance(action, JointSmoothGoal):
                angles = after[action.target]["positions"]
                measured += "  " + ", ".join(f"{k} {angles[k]:.3f} rad"
                                               for k in (action.positions or action.delta_positions))
            print(f"{title:<22} {g.state:<10} {measured}", flush=True)
            if g.state != "succeeded" or not stable:
                print(g.result.reason if g.result else "Goal not settled in time", g.result.detail if g.result else "")
                if not stable:
                    print("Base support unstable. Stopping simulation.")
                break
        np.savez_compressed(output / (name + ".npz"), qpos=frames, dt=rt.period_s)
        (output / (name + ".json")).write_text(json.dumps(results, indent=2) + "\n")
        return len(results) == len(actions) and all(
            row["state"] == "succeeded" and row["after"]["base"]["support"]["stable"] for row in results
        )


if __name__ == "__main__":
    with TemporaryDirectory() as tmp:
        passed = [trial(name, actions, Path(tmp)) for name, actions in TRIALS.items()]
        raise SystemExit(0 if all(passed) else 1)
