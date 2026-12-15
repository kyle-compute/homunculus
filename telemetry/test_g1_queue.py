"""Offline queue tests against the installed Homunculus runtime and its fake G1 backend."""
import io
import json
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout, redirect_stderr
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch
from uuid import uuid4

from homunculus.backends.fake import FakeBackend
from homunculus.journal import Journal
from homunculus.models import Authority, GoalSubmit, SessionOpen, SessionRenew, ValidateRequest, RobotError
from homunculus.runtime import Principal, Runtime
from homunculus.studio_host import ManualClock

import g1_track as tracker
import g1_guard as guard
import g1_review as reviewer
import g1_supervise as supervisor


class LocalClient:
    """Wire the tracker to an in-process service without HTTP or stored credentials."""
    def __init__(self, rt, advance):
        self.rt = rt
        self.advance = advance
        self.principal = Principal("test")
        self.target = SimpleNamespace(session_id=None, context_id=rt.context_id, session_operator=False)

    def open_session(self):
        s = self.rt.open_session(self.principal, SessionOpen(request_id=uuid4().hex, context_id=self.rt.context_id))
        self.target.session_id = s.session_id
        return s

    def close_session(self):
        s = self.rt.close_session(self.principal, self.target.session_id)
        self.target.session_id = None
        return s

    def renew_session(self):
        return self.rt.renew_session(self.principal, self.target.session_id, SessionRenew())

    def validate(self, goal):
        return self.rt.validate(ValidateRequest(goal=goal))

    def submit_goal(self, action, **kwargs):
        return self.rt.submit_goal(self.principal, GoalSubmit(action=action, **kwargs))

    def goal(self, goal_id):
        return self.rt.goal(goal_id)

    def authority(self):
        return Authority(context_id=self.rt.context_id, session_id=self.target.session_id)

    def stop(self):
        return self.rt.stop(self.principal, self.authority())

    def cancel_goal(self, goal_id):
        return self.rt.cancel_goal(self.principal, goal_id, self.authority())

    def wait_operation(self, op_id, timeout_s):
        self.advance(timeout_s)
        return self.rt.operation(op_id)

    def wait_goal(self, goal_id):
        self.advance(4)
        return self.rt.goal(goal_id)

    def observe(self):
        obs = self.rt.observe()
        base = obs.samples["base"].values
        base.update(settled=not any(r.activity for r in obs.resources), mode_ready=True, fallen=False)
        return obs


class QueueTest(unittest.TestCase):
    def setUp(self):
        self.run_dir = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.clock = ManualClock()
        backend = self.enterContext(FakeBackend("g1", self.clock))
        self.journal = self.enterContext(Journal(self.run_dir / "journal.sqlite", "offline-boot"))
        self.rt = Runtime("offline", backend, self.journal, boot_id="offline-boot", clock=self.clock)
        self.rt.tick()
        self.client = LocalClient(self.rt, self.advance)
        self.enterContext(patch.object(guard, "ROOT", self.run_dir / "control"))
        store = self.enterContext(patch.object(tracker, "TargetStore"))
        store.return_value.get.return_value = self.client.target
        self.enterContext(patch.object(tracker, "RobotClient")).return_value.__enter__.return_value = self.client
        self.enterContext(patch.object(tracker, "identity", side_effect=lambda c: c.rt.describe()))
        self.shell = self.enterContext(patch.object(tracker.subprocess, "run", side_effect=AssertionError))
        self.status = dict(state="recording", ticks=100, gaps=0, last_tick_ns=time.time_ns(),
                           context_id=self.rt.context_id, boot_id="offline-boot")
        (self.run_dir / "frames").mkdir()
        self.capture("obs-1")

    def capture(self, observation_id):
        image = self.run_dir / "frames" / (observation_id + ".jpg")
        image.touch()
        self.status.update(last_tick_ns=time.time_ns(), settled=True, queued=[], active=[])
        tracker.save(self.run_dir / "status.json", self.status)
        guard.write(self.run_dir / "latest.json", dict(time_ns=time.time_ns(), context_id=self.rt.context_id,
                    observation_id=observation_id, file="frames/" + image.name))
        supervisor.cycle(self.run_dir)

    def invoke(self, *args):
        argv = ["tracker", *(str(x) for x in args)]
        self.output = io.StringIO()
        with patch.object(sys, "argv", argv), redirect_stdout(self.output), redirect_stderr(io.StringIO()):
            self.assertEqual(tracker.main(), 0)
        return list(map(json.loads, self.output.getvalue().splitlines()))

    def advance(self, seconds):
        for _ in range(round(seconds/self.rt.period_s)):
            self.clock.advance(self.rt.period_s)
            self.rt.tick()
            self.journal.flush()

    def test_submit_observe_append_and_collect(self):
        cmds = ("arm left shape fist open",)
        self.invoke("batch", "--dry-run", self.run_dir, "preview", *cmds)
        self.assertFalse(self.rt.describe().session.held)
        first, second = self.invoke("batch", "--async", self.run_dir, "queue", *cmds)
        self.advance(.3)
        self.assertEqual(self.rt.goal(first["goal_id"]).state, "executing")
        self.assertEqual(self.rt.goal(second["goal_id"]).state, "accepted")
        self.assertGreater(self.rt.observe().samples["left_hand"].values["positions"]["left_thumb"], 0)
        third, = self.invoke("step", self.run_dir, "extend", "arm", "left", "shape", "pinch",
                             "--after", second["goal_id"], "--async")
        self.assertEqual(first["session_id"], third["session_id"])
        self.assertEqual(self.rt.goal(first["goal_id"]).state, "executing")
        self.advance(4)
        goals = [self.rt.goal(item["goal_id"]) for item in (first, second, third)]
        self.assertEqual([g.state for g in goals], ["succeeded"] * 3)
        self.assertLess(int(goals[2].accepted_time_ns), int(goals[0].finished_time_ns))
        for a, b in zip(goals, goals[1:]):
            self.assertLessEqual(int(a.finished_time_ns), int(b.activated_time_ns))
        for event in self.rt.events(0)[0]:
            tracker.collect_outcome(self.run_dir, self.client, event)
        results = (self.run_dir / "outcomes.jsonl").read_text().splitlines()
        self.assertEqual([json.loads(line)["goal"]["goal_id"] for line in results], [g.goal_id for g in goals])
        self.invoke("step", self.run_dir, "release", "session", "close")
        self.assertFalse(self.rt.describe().session.held)

    def test_cancel_predecessor(self):
        a, b = self.invoke("batch", "--async", self.run_dir, "cancel", "goal move --forward 0.3 --speed 0.2",
                           "goal move --turn 20")
        self.advance(.3)
        self.rt.cancel_goal(self.client.principal, a["goal_id"], self.client.authority())
        self.advance(2)
        self.assertEqual(self.rt.goal(a["goal_id"]).state, "cancelled")
        self.assertIsNone(self.rt.goal(b["goal_id"]).activated_time_ns)
        self.assertIn(self.rt.goal(b["goal_id"]).state, ("failed", "cancelled", "interrupted"))

    def test_mixed_tools_and_review_boundary(self):
        run = self.run_dir
        first, tail, read, view = self.invoke("batch", "--async", run, "reach",
                                             "arm left shape fist open", "goal inspect tail", "observe-latest")
        self.assertEqual(read["result"]["goal_id"], tail["goal_id"])
        self.assertEqual(read["result"]["state"], "accepted")
        self.assertEqual(view["result"]["intent"]["purpose"], "reach")
        self.assertEqual(view["result"]["frame"]["path"], str((run / "frames/obs-1.jpg").resolve()))
        self.advance(.2)
        self.assertEqual(self.client.goal(first["goal_id"]).state, "executing")
        with self.assertRaisesRegex(SystemExit, "Readbacks end"):
            self.invoke("batch", "--async", run, "bad", "observe-latest", "arm left open")

    def test_reviewer_interrupt_and_explicit_resume(self):
        run = self.run_dir
        args = ("step", run, "move", "arm", "left", "shape", "fist", "--async")
        a, b = self.invoke("batch", "--async", run, "plan", "arm left shape fist open")
        self.advance(.3)
        old = guard.admit(run)
        frame = reviewer.snapshot(run)["frame"]
        reviewer.report(run, "stop", frame["observation_id"], "path blocked")
        with self.assertRaisesRegex(SystemExit, "requested stop"):
            self.invoke(*args)
        with redirect_stderr(io.StringIO()):
            supervisor.cycle(run)
        stop = guard.state()
        self.assertTrue(stop["confirmed"])
        self.assertEqual(self.client.goal(a["goal_id"]).state, "cancelled")
        self.assertIsNone(self.client.goal(b["goal_id"]).activated_time_ns)
        with self.assertRaisesRegex(SystemExit, "Stopped"):
            self.invoke(*args)
        with self.assertRaisesRegex(SystemExit, "Stopped"):
            self.invoke(*args[:-1], "--wait")
        with self.assertRaisesRegex(SystemExit, "Stopped"):
            guard.admit(run / "new-run")
        resume = ("resume-after-review", run, stop["id"], "operator checked path", "--frame")
        with self.assertRaisesRegex(SystemExit, "post-stop"):
            self.invoke(*resume, "obs-1")
        self.capture("obs-2")
        self.invoke("observe-latest", run)
        with self.assertRaisesRegex(SystemExit, "post-stop"):
            self.invoke(*resume, "obs-1")
        self.invoke(*resume, "obs-2")
        with self.assertRaisesRegex(SystemExit, "predates"):
            guard.admit(run, old)
        self.assertFalse(guard.state()["latched"])
        self.assertEqual(self.client.goal(b["goal_id"]).state, "cancelled")
        self.assertEqual(self.invoke(*args)[0]["state"], "accepted")

    def test_pause_after_current_cancels_queue_only(self):
        a, b, c = self.invoke("batch", "--async", self.run_dir, "plan", "arm left shape fist open shape pinch")
        self.advance(.3)
        result, = self.invoke("pause-after-current", self.run_dir, "new plan")
        self.assertTrue(result["confirmed"] and result["latched"])
        self.assertEqual(self.client.goal(a["goal_id"]).state, "succeeded")
        for item in (b, c):
            self.assertIsNone(self.client.goal(item["goal_id"]).activated_time_ns)
        self.assertRaises(SystemExit, guard.admit, self.run_dir)

    def test_camera_freshness_requires_no_visual_model(self):
        self.invoke("step", self.run_dir, "motion", "arm", "left", "shape", "fist", "--async")
        self.advance(.2)
        stale = guard.read(self.run_dir / "latest.json") | dict(time_ns=0)
        guard.write(self.run_dir / "latest.json", stale)
        with redirect_stderr(io.StringIO()):
            supervisor.cycle(self.run_dir)
        self.assertIn("camera", guard.state()["reason"])
        self.assertTrue(guard.state()["confirmed"])

    def test_idle_reviewer_stop_and_report_never_submit(self):
        reviewer.report(self.run_dir, "report", "obs-1", "target visible")
        self.assertFalse(guard.state())
        reviewer.report(self.run_dir, "stop", "obs-1", "unconfirmed clearance")
        self.capture("obs-2")
        self.assertTrue(guard.state()["latched"])
        self.assertFalse(self.rt.describe().session.held)
        self.assertFalse((self.run_dir / "reviewer-stop.json").exists())
        with self.assertRaises(ValueError):
            reviewer.report(self.run_dir, "resume", "obs-2", "not permitted")

    def test_stop_during_batch_prevents_next_dispatch(self):
        submit = self.client.submit_goal
        def interrupt(action, **options):
            first = submit(action, **options)
            reviewer.report(self.run_dir, "stop", "obs-1", "object in path")
            return first
        with patch.object(self.client, "submit_goal", side_effect=interrupt) as send:
            with self.assertRaisesRegex(SystemExit, "requested stop"):
                self.invoke("batch", "--async", self.run_dir, "interrupt", "arm left shape fist open")
            send.assert_called_once()
        self.assertTrue(guard.state()["confirmed"])
        self.assertFalse(self.rt.describe().session.held)

    def test_stop_confirmation_can_be_rechecked(self):
        self.invoke("step", self.run_dir, "motion", "arm", "left", "open", "--async")
        with patch.object(self.client, "wait_operation", side_effect=TimeoutError("lost response")):
            first = tracker.stop_and_confirm(self.run_dir, "reviewer requested stop")
        self.assertFalse(first["confirmed"])
        with patch.object(self.client, "stop", side_effect=AssertionError):
            result = tracker.stop_and_confirm(self.run_dir, "recheck")
        self.assertEqual(result["id"], first["id"])
        self.assertTrue(result["confirmed"])

    def test_stop_rejects_pre_stop_session(self):
        first, = self.invoke("step", self.run_dir, "motion", "arm", "left", "open", "--async")
        result, = self.invoke("stop-and-confirm", self.run_dir, "blocked")
        self.assertTrue(result["confirmed"])
        with self.assertRaises(RobotError):
            self.client.submit_goal(self.client.goal(first["goal_id"]).contract.action,
                                    session_id=first["session_id"], context_id=self.rt.context_id,
                                    request_id=uuid4().hex)

    def test_unconfirmed_stop_blocks_review(self):
        self.invoke("step", self.run_dir, "motion", "arm", "left", "open", "--async")
        with patch.object(self.client, "stop", side_effect=TimeoutError("no response")):
            result = tracker.stop_and_confirm(self.run_dir, "obstruction")
        self.assertTrue(result["latched"])
        self.assertFalse(result["confirmed"])
        with self.assertRaisesRegex(SystemExit, "unconfirmed"):
            guard.resume(self.run_dir, result["id"], "reviewed", "obs-1")

    def test_foreign_session_and_stale_recording(self):
        self.client.open_session()
        with self.assertRaisesRegex(SystemExit, "busy"):
            self.invoke("step", self.run_dir, "other run", "arm", "left", "open", "--async")
        with self.assertRaisesRegex(SystemExit, "owned"):
            self.invoke("step", self.run_dir, "other run", "session", "close")
        tracker.save(self.run_dir / "status.json", self.status | dict(last_tick_ns=0))
        with self.assertRaisesRegex(SystemExit, "stale"):
            self.invoke("batch", "--async", self.run_dir, "stale", "arm left open")

    def test_bad_tail_does_not_dispatch_first(self):
        with self.assertRaises(RobotError):
            self.invoke("batch", "--async", self.run_dir, "invalid", "arm left open", "arm left shape unsupported")
        self.assertFalse(self.rt.describe().session.held)

    def test_preview_and_submit_arm_sequence(self):
        args = ("step", self.run_dir, "shape", "arm", "left", "shape", "fist", "open")
        self.assertEqual(len(self.invoke(*args, "--dry-run")), 2)
        self.assertFalse(self.rt.describe().session.held)
        first, second = self.invoke(*args, "--async")
        self.assertEqual(second["after"], first["goal_id"])
        renewed, = self.invoke("step", self.run_dir, "extend session", "session", "renew")
        self.assertEqual(first["session_id"], renewed["session_id"])
        self.advance(3)
        self.assertEqual(self.rt.goal(second["goal_id"]).state, "succeeded")

    def test_mixed_modes_and_target_overrides_do_not_submit(self):
        for args in [("arm", "left", "open", "--async", "--dry-run"),
                     ("goal", "move", "--forward", "0.3", "--target", "other", "--async"),
                     ("arm", "left", "ready", "--async")]:
            with self.subTest(args=args), self.assertRaises(SystemExit):
                self.invoke("step", self.run_dir, "invalid", *args)
        self.assertFalse(self.rt.describe().session.held)
        self.shell.assert_not_called()

    def test_new_head_view_while_goal_outstanding(self):
        self.shell.side_effect = None
        self.shell.return_value = SimpleNamespace(returncode=0, stdout="{}", stderr="")
        view = dict(recording=tracker.recording_status(self.run_dir), from_start={"forward_m": 0})
        with patch.object(tracker, "head_summary", return_value=view):
            submitted, frame = self.invoke("batch", "--head", "--async", self.run_dir, "observe", "arm left shape fist")
        self.assertEqual(frame, view)
        self.assertEqual(self.shell.call_args.args[0][4:7], ["observe", "--camera", "head"])
        self.assertEqual(self.rt.goal(submitted["goal_id"]).state, "accepted")

    def test_interrupted_batch_stops_existing_work(self):
        submit = self.client.submit_goal
        def fail_second(action, **options):
            if options["after_goal_id"]:
                raise TimeoutError("lost reply")
            return submit(action, **options)
        with patch.object(self.client, "submit_goal", side_effect=fail_second), self.assertRaises(TimeoutError):
            self.invoke("batch", "--async", self.run_dir, "partial", "arm left shape fist open")
        first = json.loads(self.output.getvalue())["goal_id"]
        self.advance(1)
        self.assertIn(self.rt.goal(first).state, ("cancelled", "interrupted"))


if __name__ == "__main__":
    unittest.main()
