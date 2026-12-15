# Close out a tracked G1 session

Use this guide once the user ends the session. Work from the existing recording. Add a `note` for any operator intervention missing from the log.

Once measurements show the robot is at rest, release the session if this run still owns it.

```sh
"$G" step "$RUN" "Release" session close
```

Finish the recording and collect the watcher’s exit. When its state is `finished`, build the replay.

```sh
"$G" finish "$RUN"
python3 telemetry/build_trace.py "$RUN"
```

Keep the raw files. Share the replay, trajectory plot, chronological action log and camera contact sheet. Summarize requested and measured motion, including any failures, stops or recording gaps.
