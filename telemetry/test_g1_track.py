#!/usr/bin/env python3
"""Offline checks. No robot client, target lookup or subprocess is allowed through."""
import io
import json
import math
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stderr, redirect_stdout
from pathlib import Path
from unittest.mock import Mock, patch

import g1_guard as guard
import g1_track as tracker
from g1_arm import plan, tracked_goal


def reply(data, code=0):
    return subprocess.CompletedProcess([], code, json.dumps(data), "")


class TrackerTest(unittest.TestCase):
    def setUp(self):
        self.run_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(guard, "ROOT", self.run_dir / "control"))
        self.cli = self.enterContext(patch.object(tracker.subprocess, "run"))
        self.enterContext(patch.object(tracker, "TargetStore"))
        client = self.enterContext(patch.object(tracker, "RobotClient"))
        self.client = client.return_value.__enter__.return_value
        self.robot = self.client.describe.return_value
        self.robot.limits.max_queued_goals = 8
        self.client.target.session_id = "session"
        self.client.open_session.return_value = Mock(context_id="ctx", session_id="session", state="active")
        self.client.validate.return_value = Mock(valid=True)
        self.client.submit_goal.return_value = Mock(goal_id="goal", state="accepted")
        self.client.stop.return_value = Mock(state="succeeded", operation_id="op")
        self.client.stop.return_value.model_dump.return_value = {"state": "succeeded"}
        for call in [self.client.open_session, self.client.validate, self.client.submit_goal]:
            call.return_value.model_dump_json.return_value = "{}"
        self.robot.robot_id, self.robot.backend.kind, self.robot.backend.physics = "g1-edu", "g1_real", "real"
        self.robot.boot_id, self.robot.context_id, self.robot.session.held = "boot", "ctx", False
        self.status = dict(state="recording", ticks=2, gaps=0, last_tick_ns=time.time_ns(),
                           context_id="ctx", boot_id="boot")
        tracker.save(self.run_dir / "status.json", self.status)
        base = dict(clock_epoch="epoch", valid=True, values=dict(positions=dict(x_m=1, y_m=0, yaw_rad=math.pi/2)))
        (self.run_dir / "ticks.jsonl").write_text(json.dumps({"samples": {"base": base}}) + "\n")
        base["values"]["positions"].update(y_m=1, yaw_rad=-math.pi)
        image = self.run_dir / "head.jpg"
        image.touch()
        guard.write(self.run_dir / "latest.json", dict(time_ns=time.time_ns(), file=image.name, context_id="ctx"))
        guard.write(self.run_dir / "guard.json", dict(time_ns=time.time_ns(), fault=None))
        self.obs = dict(observation_id="obs", issued_time_ns=1, robot_id="g1-edu", context_id="ctx",
                        samples=dict(base=base), resources=[], images=[dict(sensor="head", kind="rgb", file=str(image))])
        self.action = ["goal", "move", "--forward", "1"]
        self.client.wait_goal.return_value = Mock(state="succeeded", result=Mock(stop_confirmed=True))
        self.client.wait_goal.return_value.model_dump_json.return_value = '{"state":"succeeded"}'

    def invoke(self, *args):
        self.out, self.err = io.StringIO(), io.StringIO()
        argv = ["tracker", "step", "--head", str(self.run_dir), "test", *args]
        with patch.object(sys, "argv", argv), redirect_stdout(self.out), redirect_stderr(self.err):
            return tracker.main()

    def test_preview_logs_full_reply_and_only_observes(self):
        dry = reply(dict(valid=True, contract=dict(action={"target": "base"}, limits={"max": 2})))
        self.cli.side_effect = [dry, reply(self.obs)]
        self.assertEqual(self.invoke(*self.action, "--dry-run"), 0)
        first, second = [c.args[0][4:] for c in self.cli.call_args_list]
        self.assertEqual(first, self.action + ["--dry-run"])
        self.assertEqual(second[:3], ["observe", "--camera", "head"])
        summary, view = map(json.loads, self.out.getvalue().splitlines())
        self.assertTrue(summary["valid"])
        self.assertEqual(view["from_start"], dict(forward_m=1, left_m=0, yaw_deg=90))
        records = list(map(json.loads, (self.run_dir / "steps.jsonl").read_text().splitlines()))
        self.assertEqual([r["stdout"] for r in records if "stdout" in r], [dry.stdout, reply(self.obs).stdout])
        self.assertEqual([r["id"] for r in records[::2]], [r["id"] for r in records[1::2]])

    def test_failed_view_does_not_repeat_goal(self):
        self.cli.return_value = reply({"error": "camera offline"}, 1)
        self.assertEqual(self.invoke(*self.action, "--wait"), 1)
        self.client.submit_goal.assert_called_once()
        self.client.stop.assert_called_once()
        self.assertEqual([c.args[0][4] for c in self.cli.call_args_list], ["observe"])
        self.assertIn("succeeded", self.out.getvalue())
        self.assertIn("Do not repeat", self.err.getvalue())

    def test_invalid_or_failed_goal_stops(self):
        self.cli.return_value = reply(dict(valid=False))
        self.assertEqual(self.invoke(*self.action, "--dry-run"), 1)
        self.cli.assert_called_once()
        self.client.wait_goal.return_value.state = "failed"
        self.assertEqual(self.invoke(*self.action, "--wait"), 1)
        self.client.stop.assert_called_once()
        self.assertTrue(guard.state()["latched"])

    def test_unconfirmed_stop_fails_even_on_success(self):
        self.client.wait_goal.return_value.result.stop_confirmed = False
        self.assertEqual(self.invoke(*self.action, "--wait"), 1)
        self.client.stop.assert_called_once()

    def test_recording_and_session_guards(self):
        for changes in [dict(gaps=1), dict(ticks=0), dict(last_tick_ns=0), dict(state="finished"),
                        dict(boot_id="other"), dict(context_id="other")]:
            tracker.save(self.run_dir / "status.json", self.status | changes)
            with self.assertRaises(SystemExit):
                self.invoke(*self.action, "--wait")
        tracker.save(self.run_dir / "status.json", self.status)
        self.robot.session.held = True
        with self.assertRaises(SystemExit):
            self.invoke(*self.action, "--wait")
        self.cli.assert_not_called()

    def test_missing_or_wrong_image(self):
        for changes in [dict(images=[]), dict(context_id="other")]:
            self.cli.return_value = reply(self.obs | changes)
            self.assertEqual(self.invoke("observe"), 1)

    def test_ambiguous_commands_rejected(self):
        for options in [[], ["--wait", "--dry-run"], ["--wait", "--target", "other"]]:
            with self.assertRaises(SystemExit):
                self.invoke(*self.action, *options)
        self.cli.assert_not_called()

    def test_arm_preview_uses_existing_log_and_view(self):
        dry = reply(dict(valid=True, contract=dict(action={"target": "right_hand"})))
        self.cli.side_effect = [dry, reply(self.obs)]
        self.assertEqual(self.invoke("arm", "right", "lift", "5cm", "--dry-run"), 0)
        expected = "goal pose --on right_hand --frame torso_link --delta 0.0 0.0 0.05 --dry-run".split()
        self.assertEqual(self.cli.call_args_list[0].args[0][4:], expected)
        self.assertEqual(self.cli.call_args_list[1].args[0][4:7], ["observe", "--camera", "head"])
        request = json.loads((self.run_dir / "steps.jsonl").read_text().splitlines()[0])
        self.assertEqual(request["argv"][4:], expected)
        self.assertIn("arm right lift 5cm", request["note"])

    def test_arm_wait_uses_existing_recording_guard(self):
        tracker.save(self.run_dir / "status.json", self.status | dict(gaps=1))
        with self.assertRaisesRegex(SystemExit, "gaps"):
            self.invoke("arm", "right", "open", "--wait")
        self.cli.assert_not_called()

    def test_arm_refuses_sequences_presets_and_injected_arguments(self):
        for words in ("right ready --wait", "right close retract 5cm --wait", "both open --wait",
                      "right open --dry-run --wait", "right lift 5", "left shape --target --wait",
                      "right lift -5cm --wait", "left move 0 0 nan --wait", "right open"):
            with self.subTest(words=words), self.assertRaises(SystemExit):
                self.invoke("arm", *words.split())
        self.cli.assert_not_called()


class ArmTest(unittest.TestCase):
    def test_mirrored_and_signed_displacements(self):
        for side, sign in [("right", 1), ("left", -1)]:
            moves = plan(side, "inward 20mm outward 2cm move 0 -2cm 0.05m".split(), simulation=True)
            self.assertEqual([m.delta_pose.position_m for _, m in moves],
                             [[0, .02 * sign, 0], [0, -.02 * sign, 0], [0, -.02, .05]])
            self.assertTrue(all(m.frame_id == "world" for _, m in moves))

    def test_joints_fingers_and_pair(self):
        actions = plan("left", "bend 90deg roll -0.5rad close open".split(), simulation=True)
        self.assertAlmostEqual(actions[0][1].delta_positions["left_elbow_joint"], -math.pi/2)
        self.assertEqual(actions[1][1].delta_positions["left_wrist_roll_joint"], -.5)
        self.assertEqual([m.posture for _, m in actions[2:]], ["closed", "open"])
        self.assertEqual(tracked_goal("right close --wait".split()),
                         "goal hand --on right_hand closed --wait".split())
        self.assertEqual(tracked_goal("left straighten 0.5rad --dry-run".split()),
                         "goal joints --on left_arm left_elbow_joint+=0.5 --dry-run".split())
        self.assertIn("both_hands", tracked_goal("both lower 5cm --dry-run".split()))


if __name__ == "__main__":
    unittest.main()
