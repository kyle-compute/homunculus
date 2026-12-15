# G1 response time in real-time MuJoCo

[Trial results](realtime-results.csv) · [Runner](realtime.py) · [Checks and aggregation](summarize_rt.py)

The planner submitted two four-second forward velocity goals at 0.20 m/s, then appended three successors about 450 ms into the first movement. Each call included inspection of the tail goal and a read of the current camera record. The planner was scripted. A coding subagent made the visual stop decisions. The real-time MuJoCo backend kept running at a nominal 50 Hz throughout each trial. The observed ratio of simulation time to wall time was 1.0003 to 1.0026.

A green floor turned red during the first walk. The head camera captured approximately two images per second. The benchmark used RGB only. The renderer warned about limited depth precision. Each condition used the same three nominal delays from movement onset, 1.55, 2.32 and 1.18 seconds. The measured time origin was the actual change of floor color.

| Condition | Trial 1 | Trial 2 | Trial 3 | Median |
|---|---:|---:|---:|---:|
| Coding agent requests stop | 3.43 s | 5.01 s | 5.71 s | 5.01 s |
| Script requests stop on first red image | 1.08 s | 0.93 s | 1.06 s | 1.06 s |
| Script requests pause after current movement | 3.02 s | 2.23 s | 3.34 s | 3.02 s |

All durations run from the visual cue through confirmed standstill. The scripts knew when the cue changed and provided controls without visual reasoning. The pause deliberately allowed the current goal to finish. In all three pause trials the other four goals stayed unstarted. In the reviewer trials the second goal started twice, 2.245 and 3.378 seconds after the cue.

The reviewer was online before motion, so startup time is excluded. The first published red frame could be older than the frame the agent opened. The time from publication to the request includes polling, image access, inference and tool calls. In the median reviewer trial, see the [head image used for the stop](rt-review/2/frames/0011.jpg), [reviewer response](rt-review/2/reviewer.json) and [timestamped trace](rt-review/2/trace.json). Peak forward displacement is the furthest recorded pelvis X relative to the cue, sampled at the control rate. The robot can sway backward during settling, so its final displacement can be smaller.

The simulator and Homunculus runtime ran in process with a separate camera thread and watchdog. The runner substituted only a simulated client and target for the tracker's physical connection and used a private stop latch per trial. The test excludes Wi-Fi, real motor response and a physical obstacle. It measures response to an obvious visual cue and cannot establish real-world stopping distance or hazard recognition reliability.

## Reproduce

Run from the workspace root with graphics access. Use a new output folder per condition. The reviewer condition waits for a coding agent to inspect each numbered trial. Use the copy of `g1_review.py` inside that trial, read `latest RUN`, open the returned image, and send `report RUN OBS_ID green` once the image shows green. Fetch newer images with `latest RUN --after OBS_ID` and send `stop RUN OBS_ID red` as soon as the floor appears red. Repeat in the next numbered directory.

```sh
.venv/bin/python telemetry/g1-arm-sim/realtime.py NEW_DIR baseline
.venv/bin/python telemetry/g1-arm-sim/realtime.py OTHER_DIR drain
.venv/bin/python telemetry/g1-arm-sim/realtime.py THIRD_DIR review
```
