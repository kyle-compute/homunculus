# Live trajectory viewer

Run `./telemetry/g1_track.py viewer` on the computer running the recorder, or `python3 telemetry/g1_viewer.py` for a standalone viewer. Open [the viewer](http://127.0.0.1:8765/) on that computer. Pass a recording directory to pin it. Without one, the viewer follows the newest G1 recording that contains measurements. It ignores empty connection attempts.

The viewer reads local files. It can run before a session starts. Start the recorder separately as described in the [G1 handoff](G1-HANDOFF.md). On an already configured G1, leave the onboard service private and use the existing authenticated relay. The viewer requires no robot installation or additional LAN port.

- **Live** follows the latest measured position, joint traces, queued goals and sampled head images. The page polls every half second during recording. **Check feed** indicates a watchdog or camera warning. A stale recording switches to **Replay**.
- Select a command, drag the timeline or click the path to review a moment. Select **Follow live** to catch up. Playback controls affect the page only.
- To steer through a running T3 Code thread, start the viewer with `--thread THREAD_ID`. The local `t3` command must be available and connected. Expand **Chat with agent** to see replies. Messages you submit include the recording name, playback time and whether you are viewing live data. A busy agent reads them on its next turn. Use the handset immediately in an emergency.
- Without `--thread`, chat is disabled. Chat-enabled viewers expose that thread to local users with access to the port. Use only on a trusted computer. Keep the viewer on loopback and do not forward its port. Ctrl-C ends the viewer independently of the recorder.
