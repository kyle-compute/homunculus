"""Read the saved real-time trials, validate queue ordering and write the timing table."""

import csv
import json
from pathlib import Path
from statistics import median

root = Path(__file__).resolve().parent
rows = []
for mode in ("review", "baseline", "drain"):
    group = []
    for path in sorted((root / ("rt-" + mode)).glob("*/trace.json")):
        trace = json.loads(path.read_text())
        times = trace["times"]
        r = json.loads(path.with_name("result.json").read_text())
        goals = trace["goals"]
        assert len(goals) == 5 and trace["stop"]["confirmed"] and not trace["errors"] and not r["fallen"]
        assert all(b["contract"]["after_goal_id"] == a["goal_id"] for a, b in zip(goals, goals[1:]))
        assert int(goals[-1]["accepted_time_ns"]) < int(goals[0]["finished_time_ns"])
        t0 = times["cue"]
        end = trace["stop"]["confirmed_ns"]
        request = times.get("request", trace["reviewer"].get("time_ns"))
        assert t0 <= times["red_frame"] <= request <= end
        if mode != "drain":
            assert trace["stop"]["operation"]["state"] == "succeeded"
            seen = next(x for x in trace["frames"] if x["observation_id"] == r["reviewed_frame"])
            assert times["red_frame"] <= seen["published_ns"] <= request
        else:
            assert "stop_sent" not in times and goals[0]["state"] == "succeeded"
            assert all(g["activated_time_ns"] is None for g in goals[1:])
        seen_x = min(trace["ticks"], key=lambda s: abs(s[0] - t0))[2]
        peak = max(s[2] for s in trace["ticks"] if t0 <= s[0] <= end)
        starts = [(ts - t0) / 1e9 for ts, e in trace["events"] if e["type"] == "goal.executing" and ts >= t0]
        assert len(starts) == r["goals_started"] - 1
        row = dict(
            trial=path.parent.name,
            **r,
            **{
                "peak_forward_cm": round((peak - seen_x) * 100, 2),
                "cue_to_request_ms": round((request - t0) / 1e6, 1),
                "request_to_confirm_ms": round((end - request) / 1e6, 1),
                "next_goal_s": round(starts[0], 3) if starts else None,
                "raw": str(path.relative_to(root)),
            },
        )
        group.append(row)
        print(
            mode,
            row["trial"],
            "peak",
            row["peak_forward_cm"],
            "next",
            row["next_goal_s"],
            "from request",
            row["request_to_confirm_ms"],
        )
    print(
        mode,
        {
            k: median(r[k] for r in group)
            for k in (
                "cue_to_request_ms",
                "cue_to_confirm_ms",
                "request_to_confirm_ms",
                "cue_to_confirm_cm",
                "peak_forward_cm",
            )
        },
    )
    rows.extend(group)
print("overall batch", median(r["batch_ms"] for r in rows), "append", median(r["append_ms"] for r in rows))
with (root / "realtime-results.csv").open("w", newline="") as f:
    w = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
    w.writeheader()
    w.writerows(rows)
