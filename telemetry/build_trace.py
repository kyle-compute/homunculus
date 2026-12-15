"""Build a file:// replay alongside a g1_track.py recording."""

import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path


class Recording:
    """Incremental reader shared by the live viewer and offline export."""

    def __init__(self, root):
        self.root = root
        self.context = self.previous = self.anchor = None
        self.rows, self.signals, self.gaps = [], [], []
        self.offsets = {}
        self.clock, self.frames = [], []
        self.missing = 0

    def elapsed(self, ns):
        return round((int(ns) - self.origin) / 1e9, 6)

    def records(self, name, tail=False):
        path = self.root / (name + ".jsonl")
        if not path.exists():
            return
        with path.open("rb") as stream:
            if tail:
                stream.seek(self.offsets.get(name, 0))
            while line := stream.readline():
                if not line.endswith(b"\n"):
                    break
                yield json.loads(line)
                if tail:
                    self.offsets[name] = stream.tell()

    def tick(self, tick):
        samples = tick["samples"]
        base = samples["base"]
        if not self.rows:
            self.origin = int(tick["host_time_ns"])
            self.epoch = base["clock_epoch"]
            for group, sample in samples.items():
                if group != "base":
                    for field in ("positions", "velocities"):
                        for key in sample["values"][field]:
                            self.signals.append((group, field, key))
        if tick["context_id"] != self.context or base["clock_epoch"] != self.epoch:
            raise ValueError("Coordinate system changed")
        t = self.elapsed(tick["host_time_ns"])
        if self.rows and (tick["sequence"] != self.previous + 1 or t - self.rows[-1][0] > 0.2):
            self.gaps.append([self.rows[-1][0], t])
        self.previous = tick["sequence"]
        pose = [None] * 5
        if base["valid"]:
            p, v = (base["values"][k] for k in ("positions", "velocities"))
            x, y, a = p["x_m"], p["y_m"], p["yaw_rad"]
            if self.anchor is None:
                self.anchor = x, y, a
            x0, y0, a0 = self.anchor
            c, s = math.cos(a0), math.sin(a0)
            pose = [
                (x - x0) * c + (y - y0) * s,
                (y - y0) * c - (x - x0) * s,
                math.degrees(math.remainder(a - a0, math.tau)),
                v["linear_speed_m_s"],
                v["yaw_rate_rad_s"],
            ]
        values = pose + [samples[g]["values"][f][k] if samples[g]["valid"] else None for g, f, k in self.signals]
        self.rows.append([t] + [round(n, 6) if n is not None else None for n in values])

    def refresh(self):
        root, records, elapsed = self.root, self.records, self.elapsed
        status = json.loads((root / "status.json").read_text())
        if self.context is None:
            self.context = status["context_id"]
        if status["context_id"] != self.context:
            raise ValueError("Context changed")
        for tick in records("ticks", tail=True):
            self.tick(tick)
        if not self.rows:
            raise ValueError("Waiting for first measurements")
        epoch = self.epoch
        clock, frames, missing = self.clock, self.frames, self.missing

        def camera(obs, folder):
            nonlocal missing
            for im in obs.get("images", []):
                if im["kind"] != "rgb" or im["sensor"] != "head":
                    continue
                path = folder / ("head-rgb-" + im["handle"] + ".jpg")
                if im["clock_epoch"] == epoch and path.is_file():
                    frames.append([elapsed(im["capture_time_ns"]), path.relative_to(root).as_posix()])
                else:
                    missing += 1

        for record in records("camera", tail=True):
            if "observation" in record:
                clock.append((record["wall_ns"], elapsed(record["observation"]["issued_time_ns"])))
                camera(record["observation"], root / "frames")
            else:
                missing += 1

        self.missing = missing
        frames = frames.copy()

        def wall_time(ns):
            if not clock:
                return round((ns - status["start_ns"]) / 1e9, 4)
            wall, t = min(clock, key=lambda pair: abs(ns - pair[0]))
            return round(t + (ns - wall) / 1e9, 4)

        requests = {}
        log, actions = [], []
        outcomes = {}
        if (root / "outcomes.jsonl").exists():
            for record in records("outcomes"):
                if "goal" in record:
                    goal = record["goal"]
                    outcomes[goal["goal_id"]] = goal

        for step in records("steps"):
            if "note" in step:
                entry = {
                    "note": step["note"],
                    "time": wall_time(step["wall_ns"]),
                    "utc": datetime.fromtimestamp(step["wall_ns"] / 1e9, UTC).isoformat(),
                    "argv": step.get("argv", [])[4:],
                }
                log.append(entry)
                if "id" in step:
                    requests[step["id"]] = entry
                continue
            entry = requests.get(step["id"])
            if entry is None:
                continue
            entry.update(
                duration=(step["wall_ns"] - step["id"]) / 1e9,
                code=step.get("exit"),
                error=step.get("error") or step.get("stderr"),
            )
            if "stdout" not in step:
                continue
            try:
                reply = json.loads(step["stdout"])
            except ValueError:
                reply = step["stdout"]
            entry["reply"] = reply
            if not isinstance(reply, dict):
                continue
            if reply.get("images"):
                entry["time"] = elapsed(reply["images"][0]["capture_time_ns"])
            elif reply.get("issued_time_ns"):
                entry["time"] = elapsed(reply["issued_time_ns"])
            camera(reply, root / "views" / str(step["id"]))
            if reply.get("goal_id") and reply.get("finished_time_ns") and reply.get("result"):
                outcomes[reply["goal_id"]] = reply

        # A submit, inspection and cancellation can all refer to one motion. Keep
        # request order in the transcript and actual activation order in the player.
        seen = set()
        for entry in log:
            reply = entry.get("reply")
            if not isinstance(reply, dict) or not reply.get("goal_id"):
                continue
            goal_id = reply["goal_id"]
            if goal_id in seen:
                continue
            seen.add(goal_id)
            goal = outcomes.get(goal_id)
            if not goal:
                entry["pending"] = True
                continue
            entry["outcome"] = goal
            if goal["state"] != "succeeded":
                entry["goalFailed"] = True
            if goal.get("activated_time_ns") and goal.get("finished_time_ns"):
                start = elapsed(goal["activated_time_ns"])
                if "--async" not in entry["argv"]:
                    entry["time"] = start
                actions.append(
                    [start, elapsed(goal["finished_time_ns"]), goal["contract"]["action"], goal["result"], goal_id]
                )
        actions.sort(key=lambda a: a[0])
        indices = {a[4]: i for i, a in enumerate(actions)}
        for entry in log:
            goal_id = entry.get("outcome", {}).get("goal_id")
            if goal_id in indices:
                entry["action"] = indices[goal_id]

        frames.sort()
        end = datetime.fromtimestamp(status.get("last_tick_ns", status["start_ns"]) / 1e9, UTC)
        return {
            "log": log,
            "events": list(records("events")),
            "rows": self.rows,
            "frames": frames,
            "actions": actions,
            "signals": self.signals,
            "gaps": self.gaps,
            "invalid": status["invalid"],
            "missing": missing,
            "end": end.strftime("%d %b %Y · %H:%M:%S UTC"),
        }


def export(root):
    data = Recording(root).refresh()
    template = Path(__file__).with_name("trace.html").read_text()
    out = root / "replay.html"
    out.write_text(
        template.replace("/*DATA*/", json.dumps(data, separators=(",", ":"), allow_nan=False).replace("<", r"\u003c"))
    )
    print(out, len(data["rows"]), len(data["frames"]), len(data["actions"]))


if __name__ == "__main__":
    export(Path(sys.argv[1]).resolve())
