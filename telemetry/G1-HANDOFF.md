# Tracked G1 session

Pursue the task within the confirmed scope. Batch work up to the next decision. Report milestones and blockers. Put routine measurements in the log.

## Start once

Use the workspace [Homunculus skill](../.agents/skills/homunculus/SKILL.md) and [G1 guide](../.agents/skills/homunculus/references/g1.md). Work from the repository root with the matching client environment activated and the physical target `g1-edu` already configured. Start recording first and keep the process running across messages.

```sh
RUN="$PWD/telemetry/g1-$(date -u +%Y%m%dT%H%M%SZ)-$$"
echo "$RUN"
./telemetry/g1_track.py watch "$RUN" --head
```

In another shell set RUN to the printed absolute directory. Use this tracker for all commands.

```sh
G=./telemetry/g1_track.py
"$G" step "$RUN" "Identify robot" doctor
"$G" step "$RUN" "Load profiles and limits" describe
"$G" observe-latest "$RUN"
```

Open `frame.path`. At startup and on return use the same response to confirm advancing ticks, camera, watchdog and pause state. A lost recording, reboot or context change requires a new recording and map. Preserve the originals and report any gap.

## Plan and review concurrently

For orientation alone stay stationary. Before motion confirm the exact clear route and swept area, including arms and load, with the live operator. Confirm the spotter has the handset and emergency stop ready. The operator handles standing up and mode changes. Reuse confirmations only while the same scope and conditions hold.

The planner and optional [coding-agent reviewer](../docs/homunculus-agent-workflow.md#reviewer-handoff) interpret images. Start independent review before dispatch when requested. The reviewer can report or request a stop. Model response times vary. End the batch wherever progress requires visual judgment, especially before contact.

## One call per decision

FIRST and SECOND are quoted goals without execution flags. Include only reads that inform the next decision. Use relative `goal move`, timed `goal base`, `goal joints`, `goal pose`, `goal hand` or [arm actions](g1-arm-sim/README.md#try-an-action). Arm displacements follow chest axes. The preset `ready` is simulation-only.

Start with confirmed operator readiness and clearance, a fresh view, ready resources and an upright settled base (`mode_ready`, `settled`, no fall). Color alone cannot establish distance or clear floor. For approved work, the tracker validates the whole list of requests individually before dispatch. Use `--dry-run` for a preview when validation could change the plan. Avoid repeating validation and status calls for the same decision.

```sh
"$G" batch --async "$RUN" "Purpose and clearance" "$FIRST" "$SECOND" "goal inspect tail" observe-latest
```

The tracker reuses its own session and logs the results. Each successor depends on success. Keep the returned IDs.

- While moving, use `observe-latest "$RUN" --after "$OBS_ID"` and inspect the newest image. Reads return current evidence, not predicted results.
- Append approved work with `batch --async --after "$TAIL"`. Overlap independent actions only on supported disjoint resources.
- Use `step "$RUN" "Inspect" goal inspect "$ID"` for measured results or timeouts. Avoid replaying uncertain requests. Update the route from measured travel and heading. Local odometry can drift.

## Interrupt

- `cancel-pending` trims queued goals. `pause-after-current` also blocks submissions and waits for idle. Both take RUN and a reason. Use only if continuing is clear. Cancellation is incremental.
- For hazards use `"$G" stop-and-confirm "$RUN" "reason"`. Check controller confirmation and standstill. Use the handset immediately in an emergency. Stopping the recorder is not a physical stop.
- After fresh operator clearance, run `observe-latest`, inspect a post-stop image, then `resume-after-review "$RUN" "$STOP_ID" "review details" --frame "$OBS_ID"`. Replan from measurements. No old goals resume. The pause applies to this tracker, not independent clients.

## Finish when requested

Use `note` for unrecorded operator actions and decisions. Confirm final standstill. Close any remaining owned session with `step "$RUN" "Release" session close`. Run `finish "$RUN"`, collect the watcher exit and verify `finished`. Preserve raw files. Deliver a trajectory plot, chronological action log, contact sheet and summary with requested and measured movement, failures, stops and coverage gaps. Build the interactive replay with `python3 telemetry/build_trace.py "$RUN"`.
