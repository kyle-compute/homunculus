"""Viewer tests use a temporary recording and a mock T3 command."""

import json
import tempfile
import time
import unittest
from pathlib import Path
from unittest.mock import patch

from build_trace import export
from g1_viewer import Viewer


class ViewerTests(unittest.TestCase):
    def setUp(self):
        self.directory = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.run = self.directory / "g1-a"
        self.run.mkdir()
        self.viewer = Viewer(directory=self.directory, thread="test-thread")
        self.status = {
            "context_id": "ctx",
            "start_ns": time.time_ns(),
            "ticks": 1,
            "last_tick_ns": time.time_ns(),
            "invalid": 0,
            "gaps": 0,
            "state": "recording",
        }
        self.save()
        self.tick = {
            "context_id": "ctx",
            "sequence": 1,
            "host_time_ns": 1000000000,
            "samples": {
                "base": {
                    "clock_epoch": "one",
                    "valid": True,
                    "values": {
                        "positions": {"x_m": 0, "y_m": 0, "yaw_rad": 0},
                        "velocities": {"linear_speed_m_s": 0, "yaw_rate_rad_s": 0},
                    },
                }
            },
        }
        self.file = self.run / "ticks.jsonl"
        self.file.write_text(json.dumps(self.tick) + "\n")

    def save(self):
        (self.run / "status.json").write_text(json.dumps(self.status))

    def test_tailing_and_staleness(self):
        first = self.viewer.feed({"run": "g1-a"})
        self.assertTrue(first["live"])
        self.tick.update(sequence=2, host_time_ns=1050000000)
        self.tick["samples"]["base"]["values"]["positions"]["x_m"] = 0.4
        with self.file.open("a") as out:
            out.write(json.dumps(self.tick))
            out.flush()
            self.assertEqual(self.viewer.feed({"run": "g1-a", "rows": 1})["data"]["rows"], [])
            out.write("\n")
        update = self.viewer.feed({"run": "g1-a", "rows": 1})["data"]
        self.assertEqual(update["rows"], [[0.05, 0.4, 0, 0, 0, 0]])
        self.status["last_tick_ns"] = 1
        self.save()
        self.assertFalse(self.viewer.feed({"run": "g1-a"})["live"])
        self.assertEqual(len(self.viewer.run.rows), 2)
        export(self.run)
        self.assertNotIn("thread/send", (self.run / "replay.html").read_text())

    def test_goal_changes_and_run_switch(self):
        req = {
            "id": 1,
            "wall_ns": self.status["start_ns"],
            "note": "test",
            "argv": ["cli", "-t", "g1", "--json", "arm", "right", "open", "--async"],
        }
        reply = {
            "id": 1,
            "wall_ns": req["wall_ns"],
            "exit": 0,
            "stdout": json.dumps({"goal_id": "goal-a", "state": "accepted"}),
        }
        (self.run / "steps.jsonl").write_text(json.dumps(req) + "\n" + json.dumps(reply) + "\n")
        self.assertTrue(self.viewer.feed({"run": "g1-a"})["data"]["log"][0]["pending"])
        goal = {"goal_id": "goal-a", "state": "cancelled", "contract": {}, "result": {"reason": "stopped"}}
        (self.run / "outcomes.jsonl").write_text(json.dumps({"goal": goal}) + "\n")
        self.assertTrue(self.viewer.feed({"run": "g1-a"})["data"]["log"][0]["goalFailed"])
        new = self.directory / "g1-b"
        new.mkdir()
        (new / "ticks.jsonl").write_bytes(self.file.read_bytes())
        (new / "status.json").write_text(json.dumps(self.status | {"start_ns": time.time_ns()}))
        self.viewer.next_scan = 0
        self.assertTrue(self.viewer.feed({"run": "g1-a"})["reset"])

    def test_serve_only_camera_files(self):
        self.viewer.page()
        for name in ("status.json", "../g1_track.py", "steps.jsonl", "frames/made-up.jpg"):
            with self.assertRaises(FileNotFoundError):
                self.viewer.asset(name)

    def test_send_only_to_fixed_chat(self):
        msg = {"text": "Pause after the current goal", "time": 0, "run": "g1-a", "following": True}
        with patch("g1_viewer.subprocess.run") as call:
            with self.assertRaises(ValueError):
                self.viewer.chat(msg | {"run": "other"})
            call.assert_not_called()
            self.viewer.chat(msg)
            call.assert_called_once()
            self.assertEqual(call.call_args.args[0], ["t3", "thread", "send", "test-thread", "-", "--json"])
            self.assertTrue(call.call_args.kwargs["input"].endswith(msg["text"]))
