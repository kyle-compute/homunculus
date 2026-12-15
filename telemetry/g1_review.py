#!/usr/bin/env python3
"""Coding-agent reviewer tools. Read captured evidence, report, or request a stop.

No target store, robot client, shell execution, motion or resume interface.
"""

import argparse
import json
import os
import time
import uuid
from pathlib import Path

import g1_guard as guard


def snapshot(run, after=None, timeout=3):
    """Wait only for a newer capture, never for the current movement to finish."""
    deadline = time.monotonic() + timeout
    while True:
        frame = guard.read(run / "latest.json")
        if (
            not after
            or frame.get("observation_id") != after
            or time.monotonic() >= deadline
            or guard.state().get("latched")
            or guard.fault(run)
        ):
            break
        time.sleep(0.05)
    status = guard.read(run / "status.json")
    problem = guard.fault(run, status=status)
    pause = guard.state()
    if frame.get("file"):
        path = (run / frame["file"]).resolve()
        if not path.is_relative_to((run / "frames").resolve()):
            raise SystemExit("Frame outside the recording")
        frame["path"] = str(path)
        frame["age_s"] = round((time.time_ns() - frame["time_ns"]) / 1e9, 3)
    stamp = status.get("last_tick_ns")
    recording = {
        "state": status.get("state"),
        "ticks": status.get("ticks", 0),
        "tick_age_s": round((time.time_ns() - stamp) / 1e9, 3) if stamp else None,
        "gaps": status.get("gaps", 0),
        "hold": status.get("hold"),
    }
    return {
        "recording": recording,
        "frame": frame,
        "new": bool(frame.get("observation_id") and frame["observation_id"] != after),
        "active": status.get("active", []),
        "queued": status.get("queued", []),
        "base": status.get("base"),
        "intent": guard.read(run / "intent.json"),
        "reviewer": guard.read(run / "reviewer.json"),
        "fault": problem,
        "interlock": pause,
    }


def report(run, action, observation_id, reason):
    if action not in ("report", "stop") or not reason.strip():
        raise ValueError("Expected report or stop and the observed reason")
    entry = {"time_ns": time.time_ns(), "action": action, "observation_id": observation_id, "reason": reason}
    if action == "stop":
        # Publish before appending the audit log. No acknowledgement from the planner needed.
        entry["request_id"] = uuid.uuid4().hex
        guard.write(run / "reviewer-stop.json", entry)
    guard.write(run / "reviewer.json", entry)
    with (run / "steps.jsonl").open("a") as log:
        log.write(
            json.dumps({"wall_ns": entry["time_ns"], "note": f"Reviewer {action}: {reason}", "review": entry}) + "\n"
        )
    return entry


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    latest = sub.add_parser("latest")
    latest.add_argument("run", type=Path)
    latest.add_argument("--after", metavar="OBSERVATION_ID")
    for action in ("report", "stop"):
        p = sub.add_parser(action)
        p.add_argument("run", type=Path)
        p.add_argument("observation_id")
        p.add_argument("reason")
    args = parser.parse_args()
    run = args.run.resolve()
    os.umask(0o077)
    if args.action == "latest":
        print(json.dumps(snapshot(run, args.after)))
    else:
        print(json.dumps(report(run, args.action, args.observation_id, args.reason)))


if __name__ == "__main__":
    main()
