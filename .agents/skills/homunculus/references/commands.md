# Command reference

## Choose a goal

| Intent | Command | Required profile |
|---|---|---|
| Travel or turn | `goal move` | `base.planar_move/1` |
| Timed velocity | `goal base` | `base.planar_velocity/1` |
| Joint angles | `goal joints` | `joints.smooth/1` or `joints.trajectory/1` |
| Hand position and orientation | `goal pose` | `tool.pose.linear/1` |
| Finger posture | `goal hand` | `hand.posture/1` |
| Parallel jaws | `goal gripper` or `goal grasp` | Gripper width or grasp support |

Use `--on` for the target part. `ground clearance --camera NAME --width M` needs a floor view and usable frame. Include the load in the width. Turns and reverse travel need separate clearance.

## Measure a point

```sh
homunculus --json observe --camera "$CAMERA" --save ./views
homunculus --json ground unproject "$U" "$V" --camera "$CAMERA" --observation-id "$OBS" --in "$FRAME"
```

Open the saved color image. Use original top-left pixel coordinates and aligned depth from the same sensor and exposure. Depth is metres along the optical axis. Use measured frame transforms. Omitting the observation ID or using `goal move --to-pixel` takes a new exposure. Reacquire pixels after motion or occlusion.

## Sessions and recording

A waiting goal normally uses a temporary session. Where overlap is explicitly supported and allowed, use disjoint resources in a shared `concurrent_groups` entry. Open one session, retain the goal IDs, monitor both and close the session. Starts can differ.

On timeout inspect the original ID with `goal inspect GOAL_ID` and observe before replanning. Avoid duplicate motion. Use `goal cancel GOAL_ID` for one goal or `homunculus stop` for the session. A fall, unconfirmed stop or `recovery_required` ends autonomous retries.

For recording without a task wrapper use `homunculus record --out DIR --camera NAME --every 0.2 --contact-sheet`. End with SIGTERM to flush. Reserve cross-run comparisons and operator logs for authorized offline analysis.
