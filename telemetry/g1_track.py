#!/usr/bin/env python3
"""Record, preview and submit finite G1 goals. See G1-HANDOFF.md."""
import argparse
import json
import math
import os
import shlex
import signal
import subprocess
import sys
import threading
import time
import uuid
from functools import partial
from pathlib import Path

import g1_guard as guard
from g1_arm import plan, tracked_goal
from g1_review import snapshot

from homunculus.client import RobotClient, TargetStore
from homunculus.models import TERMINAL_GOAL_STATES, GoalSpec

TARGET = "g1-edu"
CLI = Path(sys.executable).with_name("homunculus")
os.umask(0o077)


def save(file, data):
    tmp = file.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, indent=2) + "\n")
    tmp.replace(file)


def log(file, **fields):
    with file.open("a") as stream:
        stream.write(json.dumps({"wall_ns": time.time_ns(), **fields}) + "\n")


def identity(client):
    d = client.describe()
    if (d.robot_id, d.backend.kind, d.backend.physics) != (TARGET, "g1_real", "real"):
        raise RuntimeError("Expected physical G1 EDU")
    return d


def camera(run, target, context, done):
    previous = -1
    with RobotClient(target, retries=0, timeout_s=6) as c:
        while not done.is_set():
            try:
                requested = time.time_ns()
                obs = c.observe(["head"])
                if obs.context_id != context or not obs.images:
                    raise ValueError("No matching head image")
                files = c.save_images(obs, run / "frames")
                log(run / "camera.jsonl", observation=obs.model_dump(mode="json"),
                    files=[str(p.relative_to(run)) for p in files])
                image = next(im for im in obs.images if im.sensor == "head" and im.kind == "rgb")
                stamp = int(image.capture_time_ns)
                if stamp <= previous or not -.1 <= (int(obs.issued_time_ns)-stamp)/1e9 < guard.FRAME_LIMIT:
                    raise ValueError("Head capture stale or repeated")
                previous = stamp
                path = next(p for p in files if image.handle in p.name)
                exposure = requested - max(0, int(obs.issued_time_ns) - stamp)
                guard.write(
                    run / "latest.json",
                    {
                        "context_id": context,
                        "time_ns": exposure,
                        "observation_id": obs.observation_id,
                        "capture_ns": stamp,
                        "file": str(path.relative_to(run)),
                    },
                )
                delay = 0.5
            except Exception as e:
                guard.write(run / "latest.json", {"error": str(e)})
                log(run / "camera.jsonl", error=str(e))
                delay = 1
            done.wait(delay)


def watch(run, head):
    run.mkdir(mode=0o700)
    done = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: done.set())
    target = TargetStore().get(TARGET)
    status = {"start_ns": time.time_ns(), "ticks": 0, "events": 0, "gaps": 0, "invalid": 0, "state": "starting"}
    worker = None
    supervisor = None
    try:
        with RobotClient(target, timeout_s=5, retries=0) as c:
            d = identity(c)
            save(run / "description.json", d.model_dump(mode="json"))
            monitor = guard.TickMonitor(d)
            previously_idle = guard.idle_resources(d.resources)
            event = max((e.sequence for e in c.events()), default=0)
            seq = c.ticks(limit=0).latest_sequence
            status.update(boot_id=d.boot_id, context_id=d.context_id, initial_tick=seq, initial_event=event)
            if head and any(s.id == "head" and s.kind == "camera" for s in d.sensors):
                save(run / "status.json", status)
                supervisor = subprocess.Popen(
                    [sys.executable, str(Path(__file__).with_name("g1_supervise.py")), str(run)], start_new_session=True
                )
                worker = threading.Thread(target=camera, args=(run, target, d.context_id, done), daemon=True)
                worker.start()
            with (run / "ticks.jsonl").open("x") as ticks, (run / "events.jsonl").open("x") as events:
                while True:
                    done.wait(.2)
                    last = done.is_set() or (run / "finish").exists()
                    batch = c.ticks(after=seq)
                    current = identity(c)
                    if (current.boot_id, current.context_id) != (d.boot_id, d.context_id):
                        raise RuntimeError("G1 boot or context changed. Begin a new run.")
                    if batch.latest_sequence < seq:
                        raise RuntimeError("Measurement counter reset")
                    fault = next((r.fault or r.condition for r in current.resources
                                  if r.fault or r.condition in ("faulted", "recovering")), None)
                    status["active"] = sorted({r.activity for r in current.resources if r.activity})
                    status["queued"] = list(dict.fromkeys(g for r in current.resources for g in r.queued))
                    if supervisor and supervisor.poll() is not None:
                        fault = "supervisor exited"
                        trip_if_owned(run, fault)
                    idle = guard.idle_resources(current.resources)
                    for t in batch.ticks:
                        if t.context_id != d.context_id:
                            raise RuntimeError("Measurement context changed")
                        old_hold = monitor.hold
                        fault = fault or monitor.check(t, idle=idle and previously_idle)
                        if monitor.hold != old_hold:
                            log(run / "feedback.jsonl", sequence=t.sequence, hold=monitor.hold)
                        if t.sequence != seq + 1:
                            log(run / "gaps.jsonl", after_tick=seq, next_tick=t.sequence)
                            status["gaps"] += 1
                        ticks.write(t.model_dump_json() + "\n")
                        seq = t.sequence
                        status["ticks"] += 1
                        status["invalid"] += int(any(k not in t.samples or not t.samples[k].valid
                            for k in ("base", "left_arm", "right_arm", "left_hand", "right_hand")))
                    ticks.flush()
                    previously_idle = idle
                    status["hold"] = monitor.hold
                    if batch.ticks:
                        status["last_tick_ns"] = time.time_ns()
                        base = batch.ticks[-1].samples.get("base")
                        status["settled"] = bool(base and base.valid and base.values.get("settled"))
                        status["base"] = base.values if base and base.valid else None
                    status["fault"] = fault
                    if fault or status["gaps"]:
                        trip_if_owned(run, fault or "Lost measurement sequence")
                    for e in c.events(after=event):
                        if e.type == "stop.requested" and not guard.state().get("latched"):
                            trip_if_owned(run, "External stop requested")
                        if e.type == "goal.failed":
                            trip_if_owned(run, "Controller failure: " + str(e.data.get("reason")))
                        if e.type == "events.dropped":
                            status["gaps"] += 1
                        events.write(e.model_dump_json() + "\n")
                        status["events"] += 1
                        event = e.sequence
                        collect_outcome(run, c, e)
                    events.flush()
                    status.update(last_tick=seq, last_event=event, state="finishing" if last else "recording")
                    save(run / "status.json", status)
                    if last:
                        break
            save(run / "final-description.json", current.model_dump(mode="json"))
            status["state"] = "finished"
    except BaseException as exc:
        status.update(state="failed", error=str(exc))
        raise
    finally:
        done.set()
        if supervisor:
            trip_if_owned(run, "Recorder ended")
        if worker:
            worker.join(timeout=20)
        status["end_ns"] = time.time_ns()
        save(run / "status.json", status)
        if supervisor:
            try:
                supervisor.wait(timeout=2)
            except subprocess.TimeoutExpired:
                supervisor.terminate()
        print(json.dumps(status), flush=True)


def recording_status(run):
    status = json.loads((run / "status.json").read_text())
    if status["state"] == "recording":
        status["last_tick_age_s"] = (time.time_ns() - status.get("last_tick_ns", 0)) / 1e9
    return status


def recording_ready(run, status):
    return (status["state"] == "recording" and status["ticks"] > 0 and not status["gaps"]
            and 0 <= status["last_tick_age_s"] < 3 and not (run / "finish").exists())


def relative_pose(run, base):
    """Use the same first valid base sample and heading as build_trace.py."""
    with (run / "ticks.jsonl").open() as stream:
        for line in stream:
            start = json.loads(line)["samples"]["base"]
            if not start["valid"]:
                continue
            if start["clock_epoch"] != base["clock_epoch"] or not base["valid"]:
                return None
            a, b = start["values"]["positions"], base["values"]["positions"]
            dx, dy = b["x_m"] - a["x_m"], b["y_m"] - a["y_m"]
            c, s = math.cos(a["yaw_rad"]), math.sin(a["yaw_rad"])
            return {"forward_m": round(c*dx + s*dy, 4), "left_m": round(c*dy - s*dx, 4),
                        "yaw_deg": round(math.degrees(math.remainder(b["yaw_rad"] - a["yaw_rad"], math.tau)), 2)}
    return None


def head_summary(run, obs):
    status = recording_status(run)
    if status["context_id"] != obs["context_id"] or obs["robot_id"] != TARGET:
        raise ValueError("Observation belongs to another target or context")
    images = [im for im in obs["images"] if im["sensor"] == "head"]
    if not any(im["kind"] == "rgb" and Path(im["file"]).is_file() for im in images):
        raise ValueError("No saved head color image")
    samples = obs["samples"]
    base = samples["base"]
    return {"observation_id": obs["observation_id"], "issued_time_ns": obs["issued_time_ns"],
                "images": images, "recording": status, "base": base, "from_start": relative_pose(run, base),
                "samples": {k: dict(valid=v["valid"], capture_time_ns=v["capture_time_ns"],
                                 **({"tool": v["values"]["tool"]} if v["valid"] and "tool" in v["values"] else {}))
                         for k, v in samples.items() if k != "base"},
                "resources": [{k: v for k, v in r.items() if k not in ("retained", "joints", "controller")}
                           for r in obs["resources"]]}


def owned_session(run, client, description):
    marker = run / "session.json"
    if not marker.exists() or not description.session.held:
        return False
    saved = json.loads(marker.read_text())
    return (saved.get("state") == "active" and bool(client.target.session_id)
            and saved.get("boot_id") == description.boot_id
            and saved.get("context_id") == description.context_id == client.target.context_id
            and saved.get("session_id") == client.target.session_id and not client.target.session_operator)


def recorded_call(run, note, args, call, **metadata):
    """Log the same request/reply pairs as step, including before an uncertain submission."""
    start = time.time_ns()
    log(run / "steps.jsonl", id=start, note=note, argv=[str(CLI), "-t", TARGET, "--json", *args], **metadata)
    try:
        response = call()
        data = response.model_dump_json()
    except BaseException as exc:
        log(run / "steps.jsonl", id=start, error=str(exc), exit=1)
        raise
    log(run / "steps.jsonl", id=start, exit=0, stdout=data, stderr="")
    return response


def check_run(run, desc):
    status = recording_status(run)
    if not recording_ready(run, status):
        raise SystemExit("Recording stale, stopped or has gaps. Inspect before proceeding.")
    if (desc.boot_id, desc.context_id) != (status["boot_id"], status["context_id"]):
        raise SystemExit("Robot boot or context changed. Recheck.")


def session_command(run, note, command, client, desc):
    if command == "open":
        check_run(run, desc)
        if desc.session.held:
            raise SystemExit("Session already held. No takeover.")
        guard.admit(run)
        call = client.open_session
    else:
        if not owned_session(run, client, desc):
            raise SystemExit("No active control session owned by this recording.")
        if command == "renew":
            check_run(run, desc)
        call = client.close_session if command == "close" else client.renew_session
    session = recorded_call(run, note, ["session", command], call)
    save(run / "session.json", {"boot_id": desc.boot_id, "context_id": session.context_id,
                                    "session_id": session.session_id, "state": session.state})
    if session.context_id != desc.context_id:
        raise SystemExit("Session context changed. Hold and inspect.")
    return session


def stop_and_confirm(run, reason, *, client=None):
    """Block submissions first. Ask the service to stop without waiting on the planner."""
    current = guard.state()
    if (current.get("latched") and current.get("run") == str(run)
            and not current.get("draining") and guard.read(run / "session.json").get("state") == "closed"):
        # A repeated request must not replace a known stop with "no session".
        if current.get("operation_id") and not current.get("confirmed"):
            try:
                with RobotClient(TargetStore().get(TARGET), timeout_s=2, retries=0) as local:
                    operation = local.wait_operation(current["operation_id"], timeout_s=5)
                    if operation.state == "succeeded" and operation.kind == "stop":
                        current.pop("error", None)
                        guard.update_stop(current, confirmed=True, confirmed_ns=time.time_ns(),
                                          operation=operation.model_dump(mode="json"))
            except Exception as exc:
                guard.update_stop(current, error=str(exc))
        log(run / "steps.jsonl", note="Recheck existing stop: " + reason, stop=current)
        return current
    try:
        stop = guard.latch(run, reason)
    except OSError as exc:
        # An unwritable log directory must not suppress a stop.
        stop = {"id": None, "latched": False, "reason": reason, "confirmed": False, "storage_error": str(exc)}
    try:
        if client is None:
            saved = guard.read(run / "session.json")
            target = TargetStore().get(TARGET)
            if (saved.get("state") != "active" or not target.session_id or target.session_operator
                    or saved.get("session_id") != target.session_id or saved.get("context_id") != target.context_id):
                raise RuntimeError("No matching tracked session. Operator must verify standstill.")
            with RobotClient(target, timeout_s=2, retries=0) as local:
                confirm(run, local, stop)
        else:
            confirm(run, client, stop)
    except Exception as exc:
        stop["error"] = str(exc)
    if stop["id"]:
        guard.update_stop(stop)
    log(run / "steps.jsonl", note="STOP: " + reason, stop=stop)
    return stop


def confirm(run, client, stop):
    operation = client.stop()
    stop["operation_id"] = operation.operation_id
    # Revoke the old session as well. A goal already in transit must not start
    # after stop completes, even if its planner has not seen the latch yet.
    try:
        closed = client.close_session()
        marker = guard.read(run / "session.json")
        if marker.get("session_id") == closed.session_id:
            guard.write(run / "session.json", dict(marker, state=closed.state))
    except Exception as exc:
        stop["close_error"] = str(exc)
    if operation.state == "running":
        operation = client.wait_operation(operation.operation_id, timeout_s=5)
    stop["operation"] = operation.model_dump(mode="json")
    if operation.state != "succeeded":
        raise RuntimeError("Controller did not confirm stop")
    stop.update(confirmed=True, confirmed_ns=time.time_ns())


def trip_if_owned(run, reason):
    saved = guard.read(run / "session.json")
    lock = guard.state()
    if saved.get("state") == "active" and (not lock.get("latched") or lock.get("draining")):
        report = stop_and_confirm(run, reason)
        print(json.dumps(report), file=sys.stderr, flush=True)


def observe_latest(run, after=None):
    view = snapshot(run, after)
    frame, lock = view["frame"], view["interlock"]
    if (not view["fault"] and lock.get("latched") and lock.get("confirmed")
            and frame.get("time_ns", 0) > lock["confirmed_ns"]):
        guard.write(run / "review-frame.json", dict(frame, stop_id=lock["id"]))
    log(run / "steps.jsonl", note="Latest capture supplied to planner",
        observation_id=frame.get("observation_id"), active=view["active"], queued=view["queued"])
    return view


def cancel_pending(run, reason):
    """Drop queued successors, leaving goals already executing to finish."""
    with RobotClient(TargetStore().get(TARGET), retries=0) as c:
        desc = identity(c)
        if not owned_session(run, c, desc):
            raise SystemExit("No active control session owned by this recording.")
        pending = list(dict.fromkeys(g for r in desc.resources for g in r.queued))
        cancelled = []
        for goal_id in pending:
            current = c.goal(goal_id)
            if current.session_id != c.target.session_id or current.state != "accepted" or current.activated_time_ns:
                continue
            result = recorded_call(run, reason, ["goal", "cancel", goal_id],
                                   partial(c.cancel_goal, goal_id))
            cancelled.append({"id": goal_id, "state": result.state, "activated": result.activated_time_ns is not None})
        latest = identity(c)
        return {"requested": cancelled, "active": sorted({r.activity for r in latest.resources if r.activity}),
                    "queued": sorted({g for r in latest.resources for g in r.queued})}


def pause_after_current(run, reason):
    """For replanning only. Urgent stops never wait for a goal to finish."""
    with RobotClient(TargetStore().get(TARGET), retries=0) as c:
        desc = identity(c)
        if not owned_session(run, c, desc):
            raise SystemExit("No control session owned by this recording.")
        pause = guard.latch(run, reason, draining=True)
        try:
            active = {r.activity for r in desc.resources if r.activity}
            trimmed = cancel_pending(run, reason)
            if trimmed["queued"] or not set(trimmed["active"]) <= active:
                raise RuntimeError("Queue changed while pausing")
            for goal_id in active:
                goal = c.wait_goal(goal_id)
                if goal.state != "succeeded" or not goal.result or goal.result.stop_confirmed is False:
                    raise RuntimeError(f"Goal {goal_id} ended without a confirmed normal finish")
            if guard.state().get("id") != pause["id"]:
                return guard.state()
            require_idle(c.observe(), desc.context_id)
            guard.update_stop(pause, confirmed=True, confirmed_ns=time.time_ns(), draining=False)
            log(run / "steps.jsonl", note="Paused after current goal: " + reason, pause=pause)
            return guard.state()
        except BaseException as exc:
            if guard.state().get("id") == pause["id"]:
                stop_and_confirm(run, f"Pause interrupted: {exc}", client=c)
            raise


def require_idle(obs, context):
    base = obs.samples["base"]
    if (obs.context_id != context or not base.valid or not base.values.get("settled")
            or base.values.get("fallen") is not False or not base.values.get("mode_ready")
            or any(r.condition != "ready" or r.fault or r.activity or r.queued for r in obs.resources)):
        raise SystemExit("Robot is not ready and stationary.")


def resume_after_review(run, stop_id, review, observation_id):
    with RobotClient(TargetStore().get(TARGET), retries=0) as c:
        desc = identity(c)
        check_run(run, desc)
        if desc.session.held and not owned_session(run, c, desc):
            raise SystemExit("Another session is active.")
        if desc.session.held and guard.state().get("close_error"):
            raise SystemExit("Confirm release of the stopped session before resuming.")
        require_idle(c.observe(), desc.context_id)
        result = guard.resume(run, stop_id, review, observation_id)
        log(run / "steps.jsonl", note="Stop reviewed: " + review, review=result)
        return result


def batch(run, note, commands, *, execute=False, after=None, head=False, wait=False):
    from g1_queue import compile_commands
    try:
        items, reads = compile_commands(commands)
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
    if not (after or items) and ["goal", "inspect", "tail"] in reads:
        raise SystemExit("No tail goal to inspect")
    if not items and all(words[0] != "goal" for words in reads):
        return readbacks(run, reads, None, None)
    generation = guard.state().get("id", "initial")
    store = TargetStore()
    with RobotClient(store.get(TARGET), on_change=store.save, retries=0) as c:
        if not items:
            return readbacks(run, reads, c, after)
        d = identity(c)
        check_run(run, d)
        owned = owned_session(run, c, d)
        if d.session.held and not owned:
            raise SystemExit("Session is busy in another run.")
        if after and not owned:
            raise SystemExit("--after needs this run's open session")
        if wait and len(items) != 1:
            raise SystemExit("Use --async to chain multiple goals")
        if execute:
            guard.admit(run, generation)
        if len(items) > d.limits.max_queued_goals + int(not after):
            raise SystemExit("Batch exceeds the advertised queue size")
        # Preview all inputs before making a control request. Previews don't predict
        # a whole unsubmitted chain. The service rechecks dependencies at admission.
        for words, action in items:
            preview = GoalSpec(action=action, after_goal_id=after)
            args = words + (["--after", after] if after else []) + ["--dry-run"]
            reply = recorded_call(run, note, args, partial(c.validate, goal=preview),
                                  spec=preview.model_dump(mode="json", exclude_none=True))
            if not reply.valid:
                raise SystemExit(f"Invalid goal: {words}")
            if not execute:
                print(json.dumps({"valid": True, "command": words,
                                  "action": action.model_dump(mode="json", exclude_none=True)}))
        if execute:
            guard.admit(run, generation)
            if not owned:
                session_command(run, note, "open", c, d)
            session_id = c.target.session_id
            accepted = []
            try:
                guard.write(run / "intent.json", {"time_ns": time.time_ns(), "purpose": note,
                            "commands": [words for words, _ in items], "after": after})
                for words, action in items:
                    check_run(run, d)
                    guard.admit(run, generation)
                    request_id = "tracked-" + uuid.uuid4().hex
                    args = words + (["--after", after] if after else []) + ["--async"]
                    goal = recorded_call(
                        run, note, args,
                        partial(c.submit_goal, action, request_id=request_id, after_goal_id=after,
                                              context_id=d.context_id, session_id=session_id),
                        request_id=request_id, session_id=session_id, action=action.model_dump(mode="json"),
                    )
                    accepted.append(goal.goal_id)
                    guard.admit(run, generation)
                    if wait:
                        goal = recorded_call(run, note, ["goal", "inspect", goal.goal_id, "--wait"],
                                             partial(c.wait_goal, goal.goal_id))
                        print(goal.model_dump_json(), flush=True)
                        if goal.state != "succeeded" or not goal.result or goal.result.stop_confirmed is False:
                            stop_and_confirm(run, "Failed or unconfirmed blocking goal", client=c)
                            return 1
                        continue
                    print(json.dumps({"goal_id": goal.goal_id, "after": after, "state": goal.state,
                                          "session_id": session_id, "command": words}), flush=True)
                    if goal.state not in ("accepted", "executing", "finishing", "succeeded"):
                        raise RuntimeError(f"Goal {goal.goal_id} returned {goal.state}")
                    after = goal.goal_id
                if head and step(run, "Observe active batch", ["observe"], head=True):
                    stop_and_confirm(run, "Lost head view after submission", client=c)
                    print("Head view failed. Do not repeat the goal.", file=sys.stderr)
                    return 1
            except BaseException:
                stop_and_confirm(run, f"Interrupted batch. Inspect {accepted} and missing replies.", client=c)
                raise
        if reads:
            readbacks(run, reads, c, after, preview=not execute)
    if head and not execute:
        return step(run, "Observe before batch", ["observe"], head=True)
    return 0


def readbacks(run, reads, client, tail, *, preview=False):
    for words in reads:
        if words[0] == "observe-latest":
            result = observe_latest(run)
        elif words[0] == "status":
            result = {"recording": recording_status(run), "interlock": guard.state()}
        elif words[2] == "tail" and preview:
            result = {"preview": True, "submitted": False}
        else:
            goal_id = tail if words[2] == "tail" else words[2]
            goal = recorded_call(run, "Inspect without waiting", ["goal", "inspect", goal_id],
                                 partial(client.goal, goal_id))
            result = goal.model_dump(mode="json", include={"goal_id", "state", "result"})
        print(json.dumps({"tool": words, "result": result}), flush=True)
    return 0


def collect_outcome(run, client, event):
    """An asynchronous submit returns before measured results exist."""
    if event.type not in {"goal." + state for state in TERMINAL_GOAL_STATES}:
        return
    goal_id = event.data["goal_id"]
    try:
        goal = client.goal(goal_id)
        log(run / "outcomes.jsonl", goal=goal.model_dump(mode="json"))
    except Exception as exc:
        log(run / "outcomes.jsonl", goal_id=goal_id, error=str(exc))


def step(run, note, args, *, head=False):
    if args == ["stop"]:
        report = stop_and_confirm(run, note)
        print(json.dumps(report))
        return int(not report["confirmed"])
    if args[:1] == ["stop"]:
        raise SystemExit("Use stop without flags for the tracked session")
    if args[:1] == ["session"]:
        if args[1:] not in (["open"], ["renew"], ["close"]) or head:
            raise SystemExit("Expected session open, renew or close")
        store = TargetStore()
        with RobotClient(store.get(TARGET), on_change=store.save, retries=0) as c:
            session = session_command(run, note, args[1], c, identity(c))
            print(session.model_dump_json())
        return 0
    goal_request = args[:1] in (["goal"], ["arm"]) and args[1:2] not in (["cancel"], ["inspect"])
    if goal_request and sum(args.count(flag) for flag in ("--async", "--dry-run", "--wait")) != 1:
        raise SystemExit("Choose exactly one of --async, --wait or --dry-run")
    preview_arm = args[:1] == ["arm"] and "--dry-run" in args
    if preview_arm and "--after" not in args and len(args) >= 4:
        try:
            preview_arm = len(plan(args[1], args[2:-1], simulation=False)) > 1
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    if goal_request and ("--async" in args or "--wait" in args or preview_arm):
        args = args.copy()
        wait = "--wait" in args
        args.remove("--wait" if wait else "--dry-run" if preview_arm else "--async")
        after = None
        if "--after" in args:
            i = args.index("--after")
            if i + 1 == len(args) or not args[i+1].startswith("goal-"):
                raise SystemExit("Expected --after GOAL_ID")
            after = args[i+1]
            del args[i:i+2]
        return batch(run, note, [shlex.join(args)], execute=not preview_arm, wait=wait, after=after, head=head)
    if args[:1] == ["arm"]:
        note = f"{note} ({' '.join(args[:-1])})"
        try:
            args = tracked_goal(args[1:])
        except ValueError as exc:
            raise SystemExit(str(exc)) from exc
    if head and args == ["observe"]:
        args = ["observe", "--camera", "head"]
    elif head and not (goal_request and "--dry-run" in args):
        raise SystemExit("step --head expects an observation or a finite goal")
    if not args or args[0] not in {"doctor", "describe", "observe", "ground", "goal", "stop", "operation", "version"}:
        raise SystemExit("Expected a G1 reading, finite goal, stop or operation inspection")
    if any(a.startswith(("-t", "--target", "--operator", "--token")) for a in args):
        raise SystemExit("The target and credentials are fixed")
    start = time.time_ns()
    cmd = [str(CLI), "-t", TARGET, "--json", *args]
    if args[0] == "observe" and "--camera" in args:
        cmd.extend(["--save", str(run / "views" / str(start))])
    log(run / "steps.jsonl", id=start, note=note, argv=cmd)
    try:
        if args[0] == "goal" and args[1:2] not in (["inspect"], ["cancel"]):
            if "--dry-run" not in args:
                raise SystemExit("Use --dry-run, --async or --wait for finite goals")
            status = recording_status(run)
            if not recording_ready(run, status):
                raise SystemExit("Recording stale, stopped or has gaps. Inspect before proceeding.")
            with RobotClient(TargetStore().get(TARGET)) as c:
                d = identity(c)
                if d.boot_id != status["boot_id"] or d.context_id != status["context_id"] or (
                        d.session.held and not owned_session(run, c, d)):
                    raise SystemExit("Robot session changed or busy. Recheck.")
        result = subprocess.run(cmd, capture_output=True, text=True)
    except BaseException as exc:
        log(run / "steps.jsonl", id=start, error=str(exc))
        raise
    log(run / "steps.jsonl", id=start, exit=result.returncode, stdout=result.stdout, stderr=result.stderr)
    print(result.stderr, file=sys.stderr, end="")
    if head and result.returncode == 0:
        try:
            reply = json.loads(result.stdout)
            if args[0] == "observe":
                view = head_summary(run, reply)
                print(json.dumps(view))
                if not recording_ready(run, view["recording"]) or view["from_start"] is None:
                    print("Hold: recording or base position unavailable.", file=sys.stderr)
                    return 1
                return 0
            if reply.get("valid") is not True:
                raise ValueError("Goal did not validate")
            print(json.dumps({"valid": True, "action": reply["contract"]["action"]}), flush=True)
        except (ValueError, KeyError, TypeError, AttributeError, OSError) as exc:
            print(result.stdout, end="")
            print(f"Hold and inspect the recorded reply: {exc}", file=sys.stderr)
            return 1
        return step(run, "Head view after validation", ["observe"], head=True)
    print(result.stdout, end="")
    return result.returncode


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    import g1_viewer
    g1_viewer.options(sub.add_parser("viewer", help="Follow local trajectories and optionally chat in T3"))
    for name in ("watch", "step", "note", "finish", "status"):
        p = sub.add_parser(name)
        p.add_argument("run", type=Path)
        if name == "watch":
            p.add_argument("--head", action="store_true")
        if name in ("step", "note"):
            p.add_argument("note")
        if name == "step":
            p.add_argument("--head", action="store_true",
                           help="Return a compact head view for observe or after a successful goal or dry run")
            p.add_argument("args", nargs=argparse.REMAINDER,
                           help="Homunculus arguments or arm SIDE ACTIONS --dry-run|--async|--wait")
    p = sub.add_parser("batch", help="Validate or asynchronously chain finite goals")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--async", dest="execute", action="store_true", help="Queue and return goal IDs")
    mode.add_argument("--dry-run", action="store_true", help="Preview each action without opening a session")
    p.add_argument("--head", action="store_true", help="Take a head view after submission or preview")
    p.add_argument("--after", metavar="GOAL_ID", help="Append after this goal succeeds")
    p.add_argument("run", type=Path)
    p.add_argument("note")
    p.add_argument("commands", nargs="+", help="Quoted goals followed by status, 'goal inspect tail' or observe-latest")
    for name in ("observe-latest", "cancel-pending", "pause-after-current", "stop-and-confirm", "resume-after-review"):
        command = sub.add_parser(name)
        command.add_argument("run", type=Path)
        if name == "resume-after-review":
            command.add_argument("stop_id")
            command.add_argument("--frame", required=True, help="Post-stop observation ID inspected by the planner")
        if name == "observe-latest":
            command.add_argument("--after", help="Wait up to three seconds for a newer observation ID")
        if name != "observe-latest":
            command.add_argument("reason")
    args = parser.parse_args()
    if args.action == "viewer":
        return g1_viewer.serve(args)
    run = args.run.resolve()
    if args.action == "observe-latest":
        print(json.dumps(observe_latest(run, args.after)))
        return 0
    if args.action == "cancel-pending":
        print(json.dumps(cancel_pending(run, args.reason)))
        return 0
    if args.action == "pause-after-current":
        result = pause_after_current(run, args.reason)
        print(json.dumps(result))
        return int(not result.get("confirmed"))
    if args.action == "stop-and-confirm":
        return step(run, args.reason, ["stop"])
    if args.action == "resume-after-review":
        print(json.dumps(resume_after_review(run, args.stop_id, args.reason, args.frame)))
        return 0
    if args.action == "batch":
        return batch(run, args.note, args.commands, execute=args.execute, after=args.after, head=args.head)
    if args.action == "watch":
        return watch(run, args.head)
    if args.action == "step":
        return step(run, args.note, args.args, head=args.head)
    if args.action == "note":
        return log(run / "steps.jsonl", note=args.note)
    if args.action == "finish":
        (run / "finish").touch()
        for _ in range(100):
            if json.loads((run / "status.json").read_text())["state"] in ("finished", "failed"):
                break
            time.sleep(.25)
    status = recording_status(run)
    print(json.dumps(status, indent=2))
    if args.action == "finish":
        return int(status["state"] != "finished" or status["gaps"] > 0)
    return int(not recording_ready(run, status))


if __name__ == "__main__":
    sys.exit(main())
