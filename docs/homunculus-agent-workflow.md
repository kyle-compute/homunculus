# Homunculus as a coding agent’s control interface

The unit of work is a decision. An agent can submit everything it already has enough evidence to do and collect the evidence for its next decision in one call. It can spend the next turn planning while Homunculus executes that work. A second coding agent can review the same captures independently.

## Example decision

At the snack cart, the planner knows the approach is clear to an agreed stopping point. It can submit that approach, inspect the last goal and fetch the latest image together. While walking, the planner can work out a candidate arm path. The reviewer watches the camera for people, obstructions and uncertainty about the shelf edge. The approach ends outside the rack. Moving a hand over the lip waits for a fresh view and measured clearance. A late reviewer response therefore leaves the robot at the end of the approach. It cannot cause a speculative grasp.

| Participant | What it does | What it cannot infer |
|---|---|---|
| Planner, a coding agent | Chooses short batches, interprets observations, appends goals, replans and requests pauses | Queue acceptance does not prove motion or completion. |
| Reviewer, a separate coding agent | Opens recent images with the task and queue in view, reports concerns or requests a stop directly | A stored frame does not prove the current scene is clear. A report never authorizes movement. |
| Homunculus | Owns sessions, scheduling, measurements, failure propagation and controller stops | A completed finger posture does not prove a grasp. |
| Recorder and watchdog | Publish frame paths, timestamps, active and pending goals. Check data age, faults and stop requests independent of model latency. | They make no judgments about pixels. |

## One turn, several tools

The [G1 adapter](../telemetry/g1_track.py) is a working prototype against the installed client. The [operator handoff](../telemetry/G1-HANDOFF.md) gives the full workflow and clearance conditions. A preview can include multiple quoted motion requests followed by reads.

```sh
"$G" batch --dry-run "$RUN" "Approach up to the approved stopping point" \
  "$FIRST" "$SECOND" "goal inspect tail" status observe-latest
```

The planner receives a record per tool. In execution mode it gets each goal ID and predecessor, the last goal’s state, current recorder status and a timestamped image path. Reads describe the instant requested, even if an earlier goal is still moving. The agent opens the actual image in its tool response. It should skip stale frames when it falls behind. A batch ends at its first group of reads. To extend it, send the next cleared batch with the previous tail ID. A rejected or uncertain partial submission triggers a stop, never an automatic replay.

For example, a coding agent with a JavaScript tool runner can combine a read-only batch and image retrieval in one turn. Here `run` is a direct child of `telemetry` and the environment is activated. This example reads local files only.

```js
const response = await tools.exec_command({
  cmd: "../g1_track.py batch --dry-run \"$PWD\" 'Check progress' status observe-latest",
  workdir: run
})
if (response.exit_code !== 0) throw Error(response.output)
const [status, latest] = response.output.trim().split("\n").map(line => JSON.parse(line).result)
text({status, latest})
if (!latest.fault && latest.new) image((await tools.view_image({path: latest.frame.path})).image_url)
```

## Reviewer handoff

Start a coding subagent before dispatch when independent review is wanted. Give it the current run path, objective, expected motion, stop criteria and only the reviewer tools. Keep it alive across batches. Example task for the reviewer follows.

> Use `telemetry/g1_review.py latest RUN` and open the returned `frame.path`. Use `latest RUN --after OBS_ID` to skip already-seen images. Compare the scene with the objective, the active goals and the last frame. If someone enters the path, clearance is uncertain, a hand is on the wrong side of a shelf, or motion conflicts with the plan, immediately use `telemetry/g1_review.py stop RUN OBS_ID "reason"`. Report the observation ID and reason to the planner. Use `report` instead for a nonurgent finding. End on stop, loss of coverage or session completion. Never issue movement, approve clearance or resume.

The reviewer helper needs no robot credentials. It posts a request the supervisor can consume without waiting for the planner. A request is not a confirmed stop. The tool interface excludes motion and resume, but a coding agent with unrestricted shell access is not isolated by a prompt. A production host must enforce the reviewer’s tool allowlist. No local image classifier runs.

## Pause semantics

| Situation | Operation | Result |
|---|---|---|
| Future work is obsolete and the active move remains appropriate | `cancel-pending` | Trim pending work. Planning continues. |
| Routine decision point, active motion still clear | `pause-after-current` | Block new submissions, trim queued work and await measured idle. Escalate to a stop on an unexpected transition or failure. |
| Hazard or loss of required observations | `stop-and-confirm` or reviewer `stop` | Block submissions, request a controller stop, retire the control session and check the operation. An unconfirmed result stays blocked. |
| Operator has reviewed conditions | `resume-after-review` | Verify the pause ID, post-stop frame reference, fresh measurements and standstill. Unlock planning only. Submit new goals from the measured pose. |

The tracker persists the pause across processes and recording directories. The check applies to this workspace’s tracker. An unrelated Homunculus client does not consult it. Cancelling the pending queue is a series of requests, so a successor can begin during cancellation. For a known decision point, simply end the batch there. Use the handset immediately in an emergency.

## Evidence and framework scope

In an [offline trial](homunculus-reviewer-test.json), a separate coding agent inspected a private snack-cart frame and requested a stop because the fingers appeared below the wire rail. The fake service cancelled the active test motion and its successor. The test clock was held while the agent reviewed the image. The request arrived about 15 wall seconds after the plan was published, including agent startup. This tests the control path only. A reviewer can miss an entire short motion. The [real-time follow-up](../telemetry/g1-arm-sim/realtime.md) measured that delay with a moving simulated robot.

Next, move the behavior shared by every robot into the [Homunculus service](../src/homunculus/runtime.py). The following changes are design scope, not deployed capabilities.

1. Give the planner a single structured batch request with a stable request ID, dependencies, per-call outcomes and a cursor for the next observation. Keep pose offsets relative until dispatch. Repeating a request after a lost reply must return the original IDs.
2. Issue a session-scoped reviewer credential for permitted observations and stop requests only. Tests should reject motion, resume, management and access to any other session. An agent host should attach images directly from the selected sensor.
3. Put pause and admission under the same runtime lock. Freezing new admissions and removing pending goals must be one operation, including when another client is submitting. Preserve the pause across reconnects, invalidate older plans, and require positive stop evidence before resuming.
4. Run the same tests on the fake backend, in MuJoCo and under supervised hardware qualification. Measure actual frame age, detection delay, stopping distance and behavior on lost connections. Software supervision cannot replace the physical operator.
