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
        data = {
            "latched": True,
            "id": uuid.uuid4().hex,
            "run": str(run),
            "reason": reason,
            "time_ns": time.time_ns(),
            "confirmed": False,
            "draining": draining,
        }
        write(ROOT / "state.json", data)
        return data


def update_stop(stop, **fields):
    with locked():
        if state().get("id") == stop["id"]:
            stop.update(fields)
            write(ROOT / "state.json", stop)


def fresh(stamp, limit):
    return 0 <= time.time_ns() - stamp < limit * 1e9


def fault(run, *, check_monitor=True, status=None):
    if status is None:
        status = read(run / "status.json")
    if status.get("state") != "recording" or (run / "finish").exists():
        return "recorder offline"
    if not status.get("ticks") or status.get("gaps") or not fresh(status.get("last_tick_ns", 0), TICK_LIMIT):
        return "stale or missing telemetry"
    if status.get("fault"):
        return status["fault"]
    frame = read(run / "latest.json")
    if (
        frame.get("error")
        or not fresh(frame.get("time_ns", 0), FRAME_LIMIT)
        or not frame.get("file")
        or not (run / frame["file"]).is_file()
    ):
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
    deadline = time.monotonic() + TICK_LIMIT
    if expected is None:
        expected = state().get("id", "initial")
    while True:
        current = state()
        if current.get("latched"):
            raise SystemExit(f"Stopped ({current['id']}): {current['reason']}")
        if current.get("id", "initial") != expected:
            raise SystemExit("Plan predates stop. Replan from a fresh view.")
        status = read(run / "status.json")
        problem = fault(run, status=status)
        if problem:
            raise SystemExit("Motion blocked: " + problem)
        if not status.get("hold"):
            return expected
        if time.monotonic() >= deadline:
            raise SystemExit("Motion blocked: " + status["hold"])
        time.sleep(0.05)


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
        if (
            receipt.get("stop_id") != stop_id
            or not observation_id
            or receipt.get("observation_id") != observation_id
            or receipt.get("context_id") != status["context_id"]
            or min(status["last_tick_ns"], receipt["time_ns"]) <= current["confirmed_ns"]
        ):
            raise SystemExit("Inspect a new post-stop frame with observe-latest and supply its observation ID.")
        if status.get("hold") or not status.get("settled") or status.get("active") or status.get("queued"):
            raise SystemExit("Awaiting idle resources and measured standstill.")
        data = {
            "latched": False,
            "id": uuid.uuid4().hex,
            "reviewed_stop": stop_id,
            "review": review,
            "observation_id": observation_id,
            "time_ns": time.time_ns(),
            "run": str(run),
        }
        write(ROOT / "state.json", data)
        return data


LIMBS = ("left_arm", "right_arm", "left_hand", "right_hand")


def _tick_fault(tick, epoch):
    """The G1 samples odometry *during* a tick. Its receipt time is execution_time_s."""
    base = tick.samples.get("base")
    if base is None or not base.valid:
        return "invalid base measurement"
    if base.clock_id != "g1_odom" or base.clock_epoch != epoch:
        return "base measurement clock changed"
    if not math.isfinite(tick.execution_time_s):
        return "invalid measurement time"
    receipt = round(tick.execution_time_s * 1e9)
    # Host time is the beginning of the backend read. Keep a bound on the
    # read itself, but compare sensors against the odometry clock, not tick start.
    elapsed = (receipt - int(tick.host_time_ns)) / 1e9
    if elapsed < -TICK_LIMIT:
        return "stale base measurement"
    if elapsed > TICK_LIMIT:
        return "base clock discontinuity or delayed backend read"
    values = base.values
    if values.get("fallen") is not False or values.get("mode_ready") is not True:
        return "base fallen or mode not ready"
    speeds = values.get("velocities", {})
    if not all(math.isfinite(speeds.get(k, math.nan)) for k in ("linear_speed_m_s", "yaw_rate_rad_s")):
        return "invalid base velocity"
    for name in ("base", *LIMBS):
        sample = tick.samples.get(name)
        if sample is None:
            return "missing " + name + " measurement"
        if (sample.clock_id, sample.clock_epoch) != (base.clock_id, base.clock_epoch):
            return name + " measurement clock changed"
        age = (receipt - int(sample.capture_time_ns)) / 1e9
        if age > TICK_LIMIT:
            return "stale " + name + " measurement"
        if age < -0.1:
            return name + " timestamp ahead of odometry"
    return None


def idle_resources(resources):
    """A ready limb may still be actively holding a pose or an object."""
    by_id = {r.id: r for r in resources}
    return all(
        name in by_id
        and by_id[name].condition == "ready"
        and not by_id[name].fault
        and not by_id[name].activity
        and not by_id[name].queued
        and (name == "base" or by_id[name].retained.kind == "fallback")
        for name in ("base", *LIMBS)
    )


class TickMonitor:
    """Separate an isolated idle limb dropout from an active motion fault."""

    def __init__(self, description):
        self.epoch = next(c.epoch for c in description.clocks if c.id == "g1_odom")
        limits = next(p.limits for p in description.profiles if p.profile == "base.planar_velocity/1")
        self.speed = limits.stop_speed_m_s
        self.yaw = limits.stop_yaw_rate_rad_s
        self.settled = False
        self.hold = None
        self.hold_since = None
        self.last_receipt = None

    def check(self, tick, *, idle):
        problem = _tick_fault(tick, self.epoch)
        if problem:
            return problem
        if self.last_receipt is not None and tick.execution_time_s < self.last_receipt:
            return "odometry clock moved backwards"
        self.last_receipt = tick.execution_time_s
        base = tick.samples["base"].values
        v = base["velocities"]
        at_rest = (
            idle
            and abs(v["linear_speed_m_s"]) <= self.speed
            and abs(v["yaw_rate_rad_s"]) <= self.yaw
            and tick.holding.get("base") == {"forward_m_s": 0, "left_m_s": 0, "yaw_rate_rad_s": 0}
        )
        invalid = [name for name in LIMBS if not tick.samples[name].valid]
        if invalid:
            reason = "invalid measurement: " + ", ".join(invalid)
            if self.hold or not self.settled or not at_rest:
                return reason
            self.hold = reason
            self.hold_since = tick.execution_time_s
        elif self.hold:
            if not at_rest:
                return "motion during measurement recovery"
            if tick.execution_time_s - self.hold_since >= TICK_LIMIT:
                return "measurement recovery timed out"
            if base.get("settled") is True:
                self.hold = None
                self.hold_since = None
        self.settled = at_rest and base.get("settled") is True and not invalid
        return None
