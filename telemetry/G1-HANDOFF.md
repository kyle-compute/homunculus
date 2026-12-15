# Tracked G1 session

Pursue the task within the confirmed scope. Batch work up to the next decision. Report milestones and blockers. Put routine measurements in the log.

## Start once

Use the workspace [Homunculus skill](../.agents/skills/homunculus/SKILL.md) and [G1 guide](../.agents/skills/homunculus/references/g1.md). Work from the repository root with the matching client environment activated and the physical target `g1-edu` already configured. Start recording first and keep the process running across messages.

```sh
RUN="$PWD/telemetry/g1-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "$RUN"
./telemetry/g1_track.py watch "$RUN" --head
```

Set RUN to the printed directory. Run these startup commands together once. Keep using the tracker.

```sh
G=./telemetry/g1_track.py
"$G" step "$RUN" "Identify robot" doctor
"$G" step "$RUN" "Load profiles and limits" describe
"$G" observe-latest "$RUN"
```

Open `frame.path`. The same response includes tick count, age, faults and pause state. On return use `observe-latest` to refresh them. A lost recording, reboot or context change requires a new recording and map. Preserve the originals and report any gap.

## Plan and review concurrently

For orientation alone stay stationary. Establish the exact clear route and swept area (body, arms and load) with the live operator, including spotter readiness with handset and emergency stop. Use that clearance across batches while it holds. The operator handles standing up and mode changes.

The planner and optional [coding-agent reviewer](../docs/homunculus-agent-workflow.md#reviewer-handoff) interpret images. Start independent review before dispatch when requested. Plan ahead during motion. Keep any step that depends on a new view, such as contact, for the next decision.

## One call per decision

FIRST and SECOND are quoted goals without execution flags. Include only reads that inform the next decision. Use relative `goal move`, timed `goal base`, `goal joints`, `goal pose`, `goal hand` or [arm actions](g1-arm-sim/README.md#try-an-action). Arm displacements follow chest axes. The preset `ready` is simulation-only.

Start from a fresh view, ready resources and an upright settled base (`mode_ready`, `settled`, no fall). Color alone cannot establish distance or clear floor. The tracker validates every goal automatically. For cleared work use one call.

```sh
"$G" batch --async "$RUN" "Purpose and clearance" "$FIRST" "$SECOND" observe-latest
```

The tracker reuses its session, logs results and waits for predecessor success. Use the last ID as TAIL.

- While moving, use `observe-latest "$RUN" --after "$OBS_ID"` and inspect the newest image. Reads return current evidence, not predicted results.
- Append approved work with `batch --async --after "$TAIL"`. Overlap independent actions only on supported disjoint resources.
- Use `step "$RUN" "Inspect" goal inspect "$ID"` for measured results or timeouts. Avoid replaying uncertain requests. Update the route from measured travel and heading. Local odometry can drift.

## Interrupt

- `cancel-pending` trims queued goals. `pause-after-current` also blocks submissions and waits for idle. Both take RUN and a reason. Use only if continuing is clear. Cancellation is incremental.
- For hazards use `"$G" stop-and-confirm "$RUN" "reason"`. Check controller confirmation and standstill. Use the handset immediately in an emergency. Stopping the recorder is not a physical stop.
- After fresh operator clearance, run `observe-latest`, inspect a post-stop image, then `resume-after-review "$RUN" "$STOP_ID" "review details" --frame "$OBS_ID"`. Replan from measurements. No old goals resume. The pause covers commands sent through this tracker.

## Session end

Recording continues across turns. The tracker logs commands and measurements automatically. When the user ends the session, follow the [closeout guide](G1-CLOSEOUT.md) once to release control and deliver the replay and report.
