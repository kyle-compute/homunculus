"""Wall-clock G1 benchmark. No hardware target, credentials, network, or image classifier.

Run with .venv/bin/python -B telemetry/g1-arm-sim/realtime.py NEW_DIR baseline
or replace baseline with review and use the generated reviewer tool in each numbered folder.
"""

import argparse
import contextlib
import io
import json
from pathlib import Path
import shutil
import statistics
import sys
import tempfile
import threading
import time
from unittest.mock import patch

from homunculus.journal import Journal
from homunculus.runtime import Runtime, SystemClock
from homunculus_g1.backend import G1Backend

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
# ruff: noqa: E402
import g1_guard as guard
import g1_review as reviewer
import g1_supervise as supervisor
import g1_track as tracker
from test_g1_queue import LocalClient

COMMAND = "goal base --forward 0.20 --duration 4"
now = time.time_ns


class SimClient(LocalClient):
    def __init__(self, rt):
        super().__init__(rt, None)
        self.goals = []
        self.times = {}

    def submit_goal(self, *args, **kwargs):
        goal = super().submit_goal(*args, **kwargs)
        self.goals.append(goal.goal_id)
        return goal

    def stop(self):
        self.times["stop_sent"] = now()
        return super().stop()

    def wait_goal(self, goal_id):
        end = time.monotonic() + 10
        while time.monotonic() < end:
            g = self.rt.goal(goal_id)
            if g.finished_time_ns:
                return g
            time.sleep(0.01)
        raise TimeoutError("goal did not finish")

    def observe(self):
        obs = self.rt.observe()
        values = obs.samples["base"].values
        # Map MuJoCo support and controller state onto the hardware adapter's two flags.
        values.update(
            mode_ready=not values["fallen"],
            settled=values["support"]["stable"] and not any(r.activity or r.queued for r in obs.resources),
        )
        return obs

    def wait_operation(self, op_id, timeout_s):
        end = time.monotonic() + timeout_s
        while time.monotonic() < end:
            op = self.rt.operation(op_id)
            if op.state != "running":
                return op
            time.sleep(0.01)
        raise TimeoutError("no stop confirmation")


def run(folder, delay, mode):
    folder.mkdir()
    (folder / "frames").mkdir()
    for name in ("g1_review.py", "g1_guard.py"):
        shutil.copy2(HERE.parent / name, folder / name)
    clock = SystemClock()
    with (
        tempfile.TemporaryDirectory() as tmp,
        G1Backend(clock, clock_mode="realtime", hands_follow_base=True) as b,
        Journal(Path(tmp) / "journal.sqlite", "sim") as journal,
        contextlib.ExitStack() as stack,
    ):
        rt = Runtime("simulation", b, journal, boot_id="sim", clock=clock)
        rt.tick()
        assert rt.describe().backend.physics == "simulated"
        client = SimClient(rt)
        times = client.times
        stack.enter_context(patch.object(guard, "ROOT", folder / ".g1-edu-control"))
        store = stack.enter_context(patch.object(tracker, "TargetStore"))
        store.return_value.get.return_value = client.target
        stack.enter_context(patch.object(tracker, "RobotClient")).return_value.__enter__.return_value = client
        stack.enter_context(patch.object(tracker, "identity", side_effect=lambda c: c.rt.describe()))
        stack.enter_context(patch.object(tracker.subprocess, "run", side_effect=AssertionError("no CLI")))
        events, ticks, frames, errors = [], [], [], []
        done, armed = threading.Event(), threading.Event()
        context = rt.context_id
        floor = b._model.geom("env_studio_floor")
        floor.matid[0] = -1
        floor.rgba[:] = [0.18, 0.48, 0.28, 1]
        # Create the graphics context before timing the control loop.
        b.capture("head")

        def physics():
            target = time.monotonic()
            event = 0
            while not done.is_set():
                rt.tick()
                obs = rt.observe()
                base = obs.samples["base"].values
                t = now()
                active = sorted({r.activity for r in obs.resources if r.activity})
                queued = list(dict.fromkeys(g for r in obs.resources for g in r.queued))
                ticks.append(
                    [
                        t,
                        float(b._data.time),
                        base["positions"]["x_m"],
                        base["positions"]["y_m"],
                        base["support"]["linear_speed_m_s"],
                        base["fallen"],
                        active,
                        queued,
                    ]
                )
                guard.write(
                    folder / "status.json",
                    dict(
                        state="recording",
                        ticks=len(ticks),
                        last_tick_ns=t,
                        boot_id="sim",
                        context_id=context,
                        gaps=0,
                        active=active,
                        queued=queued,
                        base=base["positions"],
                        settled=not active and not queued,
                    ),
                )
                for e in rt.events(event)[0]:
                    event = e.sequence
                    events.append([t, e.model_dump(mode="json")])
                target += rt.period_s
                done.wait(max(0.0, target - time.monotonic()))

        def camera():
            while not done.is_set():
                t = now()
                frame = b.capture("head")[0]
                path = f"frames/{len(frames):04d}.jpg"
                (folder / path).write_bytes(frame.data)
                published = now()
                info = dict(time_ns=t, observation_id=f"obs-{len(frames)}", context_id=context, file=path)
                frames.append(dict(info, published_ns=published))
                guard.write(folder / "latest.json", info)
                if armed.is_set() and t >= times["cue"] and "red_frame" not in times:
                    times["red_frame"] = published
                    if mode == "baseline":
                        reviewer.report(
                            folder, "stop", info["observation_id"], "scripted control, first cue frame"
                        )
                done.wait(0.5)

        def watch():
            while not done.is_set():
                supervisor.cycle(folder)
                done.wait(0.05)

        def worker(fn):
            try:
                fn()
            except BaseException as e:
                errors.append(repr(e))
                done.set()

        threads = [threading.Thread(target=worker, args=(fn,)) for fn in [physics, camera, watch]]
        for thread in threads:
            thread.start()

        def until(test, timeout):
            end = time.monotonic() + timeout
            while not test():
                if errors:
                    raise RuntimeError(errors)
                if time.monotonic() > end:
                    raise TimeoutError("timed out waiting for " + str(test))
                time.sleep(0.01)

        def submit(count, after=None):
            start = now()
            with contextlib.redirect_stdout(io.StringIO()) as output:
                tracker.batch(
                    folder,
                    "Simulated walk",
                    [COMMAND] * count + ["goal inspect tail", "observe-latest"],
                    execute=True,
                    after=after,
                )
            elapsed = (now() - start) / 1e6
            (folder / ("append.jsonl" if after else "submit.jsonl")).write_text(output.getvalue())
            return elapsed

        try:
            until(lambda: len(ticks) >= 40 and guard.fault(folder) is None, 8)
            times["ready"] = now()
            print(folder, "LIVE", flush=True)
            if mode == "review":
                until(lambda: guard.read(folder / "reviewer.json").get("action") == "report", 100)
            times["batch"] = now()
            batch_ms = submit(2)
            until(lambda: bool(ticks[-1][6]), 3)
            times["active"] = now()
            time.sleep(0.45)
            append_ms = submit(3, after=client.goals[-1])
            times["append"] = now()
            until(lambda: now() >= times["active"] + int(delay * 1e9), 6)
            with b._stepping:
                floor.rgba[:] = [0.94, 0.015, 0.015, 1]
                times["cue"] = now()
                armed.set()
            print(folder.name, "CUE", flush=True)
            if mode == "drain":
                until(lambda: "red_frame" in times, 3)
                times["request"] = now()
                tracker.pause_after_current(folder, "scripted review at the end of current movement")
            until(lambda: guard.state().get("confirmed") or guard.state().get("error"), 35)
            time.sleep(0.3)
        finally:
            done.set()
            for thread in threads:
                thread.join()
            goals = [client.goal(g).model_dump(mode="json") for g in client.goals]
            stop = guard.state()
            info = guard.read(folder / "reviewer.json")
            raw = dict(
                times=times,
                ticks=ticks,
                events=events,
                frames=frames,
                goals=goals,
                stop=stop,
                reviewer=info,
                errors=errors,
            )
            (folder / "trace.json").write_text(json.dumps(raw))
        assert not errors and stop.get("confirmed") and (mode == "drain" or info["action"] == "stop"), (
            errors,
            stop,
            info,
        )
        if mode != "drain":
            times["request"] = info["time_ns"]
        assert armed.is_set() and times["red_frame"] <= times["request"]
        times["confirmed"] = stop["confirmed_ns"]

        def ms(a, b):
            return round((times[b] - times[a]) / 1e6, 1)

        def pos(k):
            return min(ticks, key=lambda row: abs(row[0] - times[k]))[2]

        def cm(a, b):
            return round(100 * (pos(b) - pos(a)), 2)

        gaps = [(v[0] - u[0]) / 1e6 for u, v in zip(ticks, ticks[1:])]
        result = dict(
            mode=mode,
            batch_ms=round(batch_ms, 2),
            append_ms=round(append_ms, 2),
            cue_to_image_ms=ms("cue", "red_frame"),
            image_to_request_ms=ms("red_frame", "request"),
            request_to_controller_ms=ms("request", "stop_sent") if "stop_sent" in times else None,
            controller_to_confirm_ms=ms("stop_sent", "confirmed") if "stop_sent" in times else None,
            cue_to_confirm_ms=ms("cue", "confirmed"),
            cue_to_request_cm=cm("cue", "request"),
            request_to_confirm_cm=cm("request", "confirmed"),
            cue_to_confirm_cm=cm("cue", "confirmed"),
            goals_started=sum(bool(g["activated_time_ns"]) for g in goals),
            goals_completed=sum(g["state"] == "succeeded" for g in goals),
            sim_to_wall_ratio=round(1e9 * (ticks[-1][1] - ticks[0][1]) / (ticks[-1][0] - ticks[0][0]), 4),
            median_tick_ms=round(statistics.median(gaps), 2),
            max_tick_ms=round(max(gaps), 2),
            fallen=any(t[5] for t in ticks),
            reviewed_frame=info.get("observation_id"),
        )
        guard.write(folder / "status.json", guard.read(folder / "status.json") | {"state": "finished"})
        (folder / "result.json").write_text(json.dumps(result, indent=2))
        print(result, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("mode", choices=["baseline", "review", "drain"])
    parser.add_argument("--count", type=int, default=3)
    args = parser.parse_args()
    args.directory.mkdir()
    for i in range(args.count):
        run(args.directory.resolve() / str(i + 1), [1.55, 2.32, 1.18][i % 3], args.mode)
