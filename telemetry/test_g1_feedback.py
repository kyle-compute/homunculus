"""Offline regression tests for G1 clock alignment and idle feedback recovery."""

import tempfile
import time
import unittest
from pathlib import Path
from types import SimpleNamespace as Obj
from unittest.mock import patch

import g1_guard as guard
import g1_review
import g1_track as tracker


def sample(t=10, *, read_delay=0, invalid=(), settled=True, speed=0):
    samples = {
        key: Obj(valid=key not in invalid, capture_time_ns=str(round(t * 1e9)), clock_epoch="boot1", clock_id="g1_odom")
        for key in ("base", *guard.LIMBS)
    }
    samples["base"].values = {
        "mode_ready": True,
        "settled": settled,
        "fallen": False,
        "velocities": {"linear_speed_m_s": speed, "yaw_rate_rad_s": 0.0},
    }
    return Obj(
        host_time_ns=str(round((t - read_delay) * 1e9)),
        execution_time_s=t,
        samples=samples,
        holding={"base": {"forward_m_s": 0, "left_m_s": 0, "yaw_rate_rad_s": 0}},
    )


class FeedbackTest(unittest.TestCase):
    def setUp(self):
        self.run = Path(self.enterContext(tempfile.TemporaryDirectory()))
        self.enterContext(patch.object(guard, "ROOT", self.run / "control"))
        limits = Obj(stop_speed_m_s=0.04, stop_yaw_rate_rad_s=0.08)
        desc = Obj(
            clocks=[Obj(id="g1_odom", epoch="boot1")], profiles=[Obj(profile="base.planar_velocity/1", limits=limits)]
        )
        self.desc = desc
        self.monitor = guard.TickMonitor(desc)
        self.assertIsNone(self.monitor.check(sample(), idle=True))
        self.dropout = sample(10.5, invalid=guard.LIMBS[:2], settled=False, speed=0.01)

    def test_receipt_during_backend_read(self):
        for t, delay in [(10.3, 0.1586), (10.6, 0.2251)]:
            tick = sample(t, read_delay=delay)
            tick.samples["left_arm"].capture_time_ns = str(int(tick.host_time_ns) - 7_000_000)
            tick.samples["right_hand"].capture_time_ns = str(int(tick.samples["base"].capture_time_ns) + 12_000_000)
            self.assertIsNone(self.monitor.check(tick, idle=False))

    def test_stale_mismatched_and_missing_measurements(self):
        for key, value, reason in [
            ("capture_time_ns", "8000000000", "stale"),
            ("capture_time_ns", "11000000000", "ahead"),
            ("clock_epoch", "other", "clock changed"),
            ("clock_id", "other", "clock changed"),
        ]:
            tick = sample()
            setattr(tick.samples["right_hand"], key, value)
            self.assertIn(reason, self.monitor.check(tick, idle=True))
        tick = sample()
        del tick.samples["left_arm"]
        self.assertIn("missing", self.monitor.check(tick, idle=True))
        self.assertIn("stale base", self.monitor.check(sample(read_delay=-2), idle=True))
        self.assertIn("discontinuity", self.monitor.check(sample(read_delay=2), idle=True))
        self.assertIn("backwards", self.monitor.check(sample(t=9), idle=True))

    def test_base_failures_override_idle_dropout(self):
        self.assertIn("invalid base", self.monitor.check(sample(invalid=("base",)), idle=True))
        for key, value in [("fallen", True), ("mode_ready", False)]:
            tick = sample(invalid=("left_arm",))
            tick.samples["base"].values[key] = value
            self.assertIn("base", self.monitor.check(tick, idle=True))
        self.assertIn("velocity", self.monitor.check(sample(speed=float("nan")), idle=True))

    def test_idle_only_when_no_motion_no_queue_and_no_limb_hold(self):
        resources = [
            Obj(id=k, condition="ready", fault=None, activity=None, queued=[], retained=Obj(kind="fallback"))
            for k in ("base", *guard.LIMBS)
        ]
        self.assertTrue(guard.idle_resources(resources))
        for key, value in [
            ("queued", ["goal-1"]),
            ("activity", "goal-2"),
            ("condition", "stopping"),
            ("retained", Obj(kind="hold")),
            ("fault", "driver error"),
        ]:
            with patch.object(resources[1], key, value):
                idle = guard.idle_resources(resources)
                self.assertFalse(idle)
                self.assertIn("invalid", self.monitor.check(self.dropout, idle=idle))
        self.assertIn("invalid", self.monitor.check(sample(10.6, invalid=("right_hand",), speed=0.1), idle=True))

    def test_repeated_invalid_measurement_is_a_fault(self):
        self.assertIsNone(self.monitor.check(self.dropout, idle=True))
        self.assertIn("invalid", self.monitor.check(sample(10.55, invalid=("right_arm",)), idle=True))

    def test_hold_requires_valid_settled_feedback(self):
        self.assertIsNone(self.monitor.check(self.dropout, idle=True))
        self.assertTrue(self.monitor.hold)
        self.assertIsNone(self.monitor.check(sample(10.55, settled=False), idle=True))
        self.assertTrue(self.monitor.hold)
        self.assertIsNone(self.monitor.check(sample(10.9), idle=True))
        self.assertIsNone(self.monitor.hold)

    def test_motion_or_timeout_while_recovering_is_a_fault(self):
        self.monitor.check(self.dropout, idle=True)
        self.assertIn("motion", self.monitor.check(sample(10.6), idle=False))
        self.assertIn("timed out", self.monitor.check(sample(12.2), idle=True))

    def test_watcher_stops_on_active_loss_even_if_the_next_tick_recovers(self):
        run = self.run / "watch"
        resources = [
            Obj(id=k, condition="ready", fault=None, activity=None, queued=[], retained=Obj(kind="fallback"))
            for k in ("base", *guard.LIMBS)
        ]
        resources[1].activity = "goal-test"
        self.desc.resources = resources
        self.desc.robot_id, self.desc.boot_id, self.desc.context_id = tracker.TARGET, "boot", "ctx"
        self.desc.backend = Obj(kind="g1_real", physics="real")
        self.desc.model_dump = lambda **kw: {}
        ticks = [sample(), self.dropout, sample(10.6)]
        for seq, tick in enumerate(ticks, 1):
            tick.context_id, tick.sequence = "ctx", seq
            tick.model_dump_json = lambda: "{}"

        def fake_ticks(**kwargs):
            if kwargs.get("after") == 3:
                return Obj(ticks=[], latest_sequence=3)
            if "limit" not in kwargs:
                (run / "finish").touch()
                return Obj(ticks=ticks, latest_sequence=3)
            return Obj(latest_sequence=0)

        self.enterContext(patch.object(tracker, "TargetStore"))
        robot = self.enterContext(patch.object(tracker, "RobotClient")).return_value.__enter__.return_value
        robot.describe.return_value = self.desc
        robot.ticks.side_effect = fake_ticks
        robot.events.return_value = []
        self.enterContext(patch.object(tracker.signal, "signal"))
        self.enterContext(patch("builtins.print"))
        with patch.object(tracker, "trip_if_owned") as stop:
            tracker.watch(run, head=False)
            stop.assert_called_once()
            self.assertIn("invalid measurement", stop.call_args.args[1])
        self.assertEqual(guard.read(run / "status.json")["invalid"], 1)

    def test_admission_waits_for_recovery_and_obeys_stop(self):
        now = time.time_ns()
        status = {"state": "recording", "context_id": "ctx", "ticks": 9, "last_tick_ns": now, "hold": "limb invalid"}
        (self.run / "frames").mkdir()
        (self.run / "frames/image.jpg").touch()
        guard.write(self.run / "latest.json", {"time_ns": now, "file": "frames/image.jpg", "context_id": "ctx"})
        guard.write(self.run / "guard.json", {"time_ns": now})
        guard.write(self.run / "status.json", status)
        view = g1_review.snapshot(self.run)
        self.assertEqual(view["recording"]["ticks"], 9)
        self.assertEqual(view["recording"]["hold"], "limb invalid")
        with patch.object(
            guard.time, "sleep", side_effect=lambda _: guard.write(self.run / "status.json", status | {"hold": None})
        ) as waiting:
            self.assertEqual(guard.admit(self.run), "initial")
            waiting.assert_called_once()
        guard.write(self.run / "status.json", status)
        with (
            patch.object(guard.time, "sleep", side_effect=lambda _: guard.latch(self.run, "stop")),
            self.assertRaisesRegex(SystemExit, "Stopped"),
        ):
            guard.admit(self.run)
