"""Independent liveness and fault checks. Only coding agents inspect the images."""
import sys
import time
from pathlib import Path

import g1_guard as guard
import g1_track as tracker


def cycle(run):
    # A reviewer can request a stop even while the planner is blocked in a tool.
    request = guard.read(run / "reviewer-stop.json")
    if request:
        tracker.trip_if_owned(run, "Coding agent: " + request["reason"])
        # A concern before the first submission still blocks the planner. With
        # no owned control session, only a newer idle reading can acknowledge it.
        status = guard.read(run / "status.json")
        if (not guard.state().get("latched") and guard.read(run / "session.json").get("state") != "active"
                and status.get("last_tick_ns", 0) > request["time_ns"] and status.get("settled")
                and not status.get("active") and not status.get("queued") and not status.get("fault")):
            pause = guard.latch(run, request["reason"], draining=True)
            guard.update_stop(pause, confirmed=True, confirmed_ns=time.time_ns(), draining=False)
            tracker.log(run / "steps.jsonl", note="Reviewer paused idle run", pause=pause)
        if guard.state().get("latched"):
            (run / "reviewer-stop.json").replace(run / "last-reviewer-stop.json")
    reason = guard.fault(run, check_monitor=False)
    guard.write(run / "guard.json", dict(time_ns=time.time_ns(), fault=reason))
    if reason:
        tracker.trip_if_owned(run, reason)


def supervise(run):
    try:
        while True:
            status = guard.read(run / "status.json")
            if status.get("state") in ("finishing", "finished", "failed") or (run / "finish").exists():
                break
            cycle(run)
            if not guard.fresh(status.get("last_tick_ns", status.get("start_ns", 0)), 15):
                raise RuntimeError("Recorder heartbeat lost")
            time.sleep(.05)
    finally:
        tracker.trip_if_owned(run, "Supervision ended")


if __name__ == "__main__":
    supervise(Path(sys.argv[1]).resolve())
