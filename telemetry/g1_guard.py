"""Local, cross-process interlock for the tracked G1. Contains no robot client."""
import fcntl
import json
import math
import os
import time
import uuid
from contextlib import contextmanager
from pathlib import Path

# Shared across recording directories. Starting a new run cannot clear a stop.
ROOT = Path(__file__).resolve().parent / ".g1-edu-control"
TICK_LIMIT = 1.5
FRAME_LIMIT = 2.5
GUARD_LIMIT = 1.0


def read(file):
    try:
        return json.loads(file.read_text())
    except FileNotFoundError:
        return {}


def write(file, value):
    temp = file.with_name(f".{file.name}.{uuid.uuid4().hex}")
    temp.write_text(json.dumps(value) + "\n")
    os.replace(temp, file)


@contextmanager
def locked():
    ROOT.mkdir(exist_ok=True, mode=0o700)
    with (ROOT / "lock").open("a") as stream:
        fcntl.flock(stream, fcntl.LOCK_EX)
        yield


def state():
    return read(ROOT / "state.json")


def latch(run, reason, *, draining=False):
    with locked():
        if draining and state().get("latched"):
            raise SystemExit("A pause or stop is already in effect.")
        data = dict(latched=True, id=uuid.uuid4().hex, run=str(run), reason=reason,
                    time_ns=time.time_ns(), confirmed=False, draining=draining)
        write(ROOT / "state.json", data)
        return data


def update_stop(stop, **fields):
    with locked():
        if state().get("id") == stop["id"]:
            stop.update(fields)
            write(ROOT / "state.json", stop)


def fresh(stamp, limit):
    return 0 <= time.time_ns() - stamp < limit * 1e9


def fault(run, *, check_monitor=True):
    status = read(run / "status.json")
    if status.get("state") != "recording" or (run / "finish").exists():
        return "recorder offline"
    if not status.get("ticks") or status.get("gaps") or not fresh(status.get("last_tick_ns", 0), TICK_LIMIT):
        return "stale or missing telemetry"
    if status.get("fault"):
        return status["fault"]
    frame = read(run / "latest.json")
    if (frame.get("error") or not fresh(frame.get("time_ns", 0), FRAME_LIMIT)
            or not frame.get("file") or not (run / frame["file"]).is_file()):
        return "head camera unavailable or stale"
    if frame.get("context_id") != status["context_id"]:
        return "camera context changed"
    if check_monitor:
        heartbeat = read(run / "guard.json")
        if not fresh(heartbeat.get("time_ns", 0), GUARD_LIMIT):
            return "watchdog offline"
        if heartbeat.get("fault"):
            return heartbeat["fault"]
    if (run / "reviewer-stop.json").exists():
        return "coding agent requested stop"
    return None


def admit(run, expected=None):
    current = state()
    if current.get("latched"):
        raise SystemExit(f"Stopped ({current['id']}): {current['reason']}")
    # A pre-stop planner must never continue after a later manual review.
    generation = current.get("id", "initial")
    if expected is not None and generation != expected:
        raise SystemExit("Plan predates stop. Replan from a fresh view.")
    problem = fault(run)
    if problem:
        raise SystemExit("Motion blocked: " + problem)
    return generation


def resume(run, stop_id, review, observation_id):
    if not review.strip():
        raise SystemExit("Record the operator review and clearance.")
    with locked():
        current = state()
        if not current.get("latched") or current["id"] != stop_id:
            raise SystemExit("Stop ID is no longer current.")
        if not current.get("confirmed"):
            raise SystemExit("Stop unconfirmed. Resolve and confirm the stop first.")
        problem = fault(run)
        if problem:
            raise SystemExit("Still blocked: " + problem)
        status = read(run / "status.json")
        receipt = read(run / "review-frame.json")
        if (receipt.get("stop_id") != stop_id or not observation_id
                or receipt.get("observation_id") != observation_id
                or receipt.get("context_id") != status["context_id"]
                or min(status["last_tick_ns"], receipt["time_ns"]) <= current["confirmed_ns"]):
            raise SystemExit("Inspect a new post-stop frame with observe-latest and supply its observation ID.")
        if not status.get("settled") or status.get("active") or status.get("queued"):
            raise SystemExit("Awaiting idle resources and measured standstill.")
        data = dict(latched=False, id=uuid.uuid4().hex, reviewed_stop=stop_id, review=review,
                    observation_id=observation_id,
                    time_ns=time.time_ns(), run=str(run))
        write(ROOT / "state.json", data)
        return data


def tick_fault(tick):
    for name in ("base", "left_arm", "right_arm", "left_hand", "right_hand"):
        sample = tick.samples.get(name)
        if sample is None or not sample.valid:
            return "invalid " + name + " measurement"
        age = (int(tick.host_time_ns) - int(sample.capture_time_ns)) / 1e9
        if age > TICK_LIMIT or age < -.1:
            return "stale " + name + " measurement"
    base = tick.samples["base"].values
    if base.get("fallen") is not False or base.get("mode_ready") is not True:
        return "base fallen or mode not ready"
    if not all(math.isfinite(v) for v in base["velocities"].values()):
        return "invalid base velocity"
    return None
