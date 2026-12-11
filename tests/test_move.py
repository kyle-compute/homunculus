"""Tests for M1: base.planar_move/1 closed-loop controller, Runtime synthesis, and `homunculus goal move` CLI."""

from __future__ import annotations

import io
import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path

import numpy as np
import pytest
from conftest import CLIENT, OPERATOR, ManualClock, serving

from homunculus.backends.fake import FakeBackend
from homunculus.cli import _goal_text
from homunculus.cli import main as cli_main
from homunculus.journal import Journal
from homunculus.models import (
    Authority,
    BaseVelocityGoal,
    BaseVelocityLimits,
    BaseVelocityTarget,
    CameraImage,
    FrameTransform,
    Goal,
    GoalSubmit,
    Pose,
    ProfileBinding,
    RobotError,
    SensorInfo,
    ServiceLimits,
    SessionOpen,
)
from homunculus.move import BaseMoveGoal, BaseMoveLimits, PlanarMoveJudge, planar_move_command
from homunculus.profiles import ActivityStatus, Reading
from homunculus.runtime import BackendFacts, Clock, Feedback, Frame, GoalCommand, Runtime, SystemClock
from homunculus.server import Service


def _default_limits(*, brake_lead_s: float = 0.0, max_left_m_s: float = 0.3) -> BaseMoveLimits:
    return BaseMoveLimits(
        profile="base.planar_move/1",
        control_point="base_link",
        frames=["base_heading"],
        max_distance_m=2.0,
        max_turn_rad=math.pi,
        max_forward_m_s=0.5,
        max_left_m_s=max_left_m_s,
        max_yaw_rate_rad_s=0.8,
        brake_lead_s=brake_lead_s,
        position_tolerance_m=0.05,
        yaw_tolerance_rad=math.radians(3.0),
        settle_time_s=0.2,
    )


@contextmanager
def _runtime(backend: FakeBackend, clock: ManualClock, tmp_path: Path) -> Iterator[tuple[Runtime, Journal, str, str]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    with Journal(tmp_path / "journal.sqlite", "boot-move") as journal, backend:
        rt = Runtime("g1", backend, journal, boot_id="boot-move", clock=clock)
        desc = rt.describe()
        session = rt.open_session(CLIENT, SessionOpen(request_id="open-1", context_id=desc.context_id))
        yield rt, journal, desc.context_id, session.session_id


def _step_until_done(rt: Runtime, journal: Journal, clock: ManualClock, goal_id: str, *, max_s: float = 15.0) -> Goal:
    dt = rt.describe().control_loop.period_s
    steps = int(max_s / dt) + 1
    for _ in range(steps):
        clock.t += dt
        rt.tick()
        journal.flush()
        goal = rt.goal(goal_id)
        if goal.state in ("succeeded", "failed", "cancelled", "interrupted"):
            return goal
    return rt.goal(goal_id)


# --------------------------------------------------------------------------
# Pure controller tests
# --------------------------------------------------------------------------


def test_planar_move_command_translates_then_turns() -> None:
    limits = _default_limits()
    action = BaseMoveGoal(profile="base.planar_move/1", target="base", forward_m=1.0, turn_rad=0.5)
    cmd, phase = planar_move_command(
        (0.0, 0.0, 0.0),
        (1.0, 0.0),
        0.5,
        measured_speed_m_s=0.0,
        measured_yaw_rate_rad_s=0.0,
        action=action,
        limits=limits,
        translating=True,
    )
    assert phase == "translate"
    assert cmd.forward_m_s == pytest.approx(0.5)
    assert cmd.left_m_s == pytest.approx(0.0)
    assert cmd.yaw_rate_rad_s == pytest.approx(0.0)

    cmd2, phase2 = planar_move_command(
        (1.0, 0.0, 0.0),
        (1.0, 0.0),
        0.5,
        measured_speed_m_s=0.0,
        measured_yaw_rate_rad_s=0.0,
        action=action,
        limits=limits,
        translating=False,
    )
    assert phase2 == "turn"
    assert cmd2.forward_m_s == pytest.approx(0.0)
    assert cmd2.left_m_s == pytest.approx(0.0)
    assert cmd2.yaw_rate_rad_s > 0.0


def test_planar_move_command_respects_diagonal_ellipse_and_brake_lead() -> None:
    limits = _default_limits(brake_lead_s=0.4)
    action = BaseMoveGoal(profile="base.planar_move/1", target="base", forward_m=1.0, left_m=1.0)
    cmd, phase = planar_move_command(
        (0.0, 0.0, 0.0),
        (1.0, 1.0),
        0.0,
        measured_speed_m_s=0.0,
        measured_yaw_rate_rad_s=0.0,
        action=action,
        limits=limits,
        translating=True,
    )
    assert phase == "translate"
    assert math.hypot(cmd.forward_m_s / limits.max_forward_m_s, cmd.left_m_s / limits.max_left_m_s) <= 1.0 + 1e-6

    brake_cmd, brake_phase = planar_move_command(
        (0.88, 0.0, 0.0),
        (1.0, 0.0),
        0.0,
        measured_speed_m_s=0.35,
        measured_yaw_rate_rad_s=0.0,
        action=action,
        limits=limits,
        translating=True,
    )
    assert brake_phase == "translate"
    assert brake_cmd.forward_m_s == 0.0
    assert brake_cmd.left_m_s == 0.0


def test_planar_move_command_non_holonomic_and_braking_when_reached() -> None:
    limits = _default_limits(max_left_m_s=0.0)
    action = BaseMoveGoal(profile="base.planar_move/1", target="base", forward_m=0.5)
    cmd, phase = planar_move_command(
        (0.0, 0.0, 0.0),
        (0.5, 0.2),
        0.0,
        measured_speed_m_s=0.0,
        measured_yaw_rate_rad_s=0.0,
        action=action,
        limits=limits,
        translating=True,
    )
    assert phase == "translate"
    assert cmd.left_m_s == 0.0
    assert cmd.forward_m_s > 0.0

    zero_cmd, zero_phase = planar_move_command(
        (0.5, 0.0, 0.0),
        (0.5, 0.0),
        0.0,
        measured_speed_m_s=0.0,
        measured_yaw_rate_rad_s=0.0,
        action=action,
        limits=limits,
        translating=False,
    )
    assert zero_phase == "braking"
    assert zero_cmd.forward_m_s == 0.0 and zero_cmd.yaw_rate_rad_s == 0.0


# --------------------------------------------------------------------------
# Runtime + FakeBackend integration tests
# --------------------------------------------------------------------------


def test_runtime_synthesizes_planar_move_and_lands_forward_diagonal_and_turn(tmp_path: Path) -> None:
    clock = ManualClock()
    with _runtime(FakeBackend("g1", clock), clock, tmp_path) as (rt, journal, ctx, sid):
        profiles = {b.profile: b for b in rt.describe().profiles}
        assert "base.planar_move/1" in profiles
        assert profiles["base.planar_move/1"].modes == ["goal"]

        # 1. Forward 0.5 m.
        goal = rt.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="move-fwd",
                session_id=sid,
                context_id=ctx,
                action=BaseMoveGoal(profile="base.planar_move/1", target="base", forward_m=0.5),
            ),
        )
        done = _step_until_done(rt, journal, clock, goal.goal_id)
        assert done.state == "succeeded"
        assert done.result is not None
        m = done.result.measurements
        assert m["requested"]["forward_m"] == pytest.approx(0.5)
        assert m["achieved"]["forward_m"] == pytest.approx(0.5, abs=0.05)
        assert m["error"]["position_m"] <= 0.05

        # 2. Diagonal + 45 deg turn.
        goal2 = rt.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="move-diag",
                session_id=sid,
                context_id=ctx,
                action=BaseMoveGoal(
                    profile="base.planar_move/1",
                    target="base",
                    forward_m=0.6,
                    left_m=0.25,
                    turn_rad=math.radians(45.0),
                ),
            ),
        )
        done2 = _step_until_done(rt, journal, clock, goal2.goal_id)
        assert done2.state == "succeeded"
        assert done2.result is not None
        m2 = done2.result.measurements
        assert m2["achieved"]["forward_m"] == pytest.approx(0.6, abs=0.05)
        assert m2["achieved"]["left_m"] == pytest.approx(0.25, abs=0.05)
        assert m2["achieved"]["turn_rad"] == pytest.approx(math.radians(45.0), abs=math.radians(3.0))

        # 3. Turn across +/-pi wrap (-150 deg from +45 deg -> -105 deg).
        goal3 = rt.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="move-turn",
                session_id=sid,
                context_id=ctx,
                action=BaseMoveGoal(profile="base.planar_move/1", target="base", turn_rad=math.radians(-150.0)),
            ),
        )
        done3 = _step_until_done(rt, journal, clock, goal3.goal_id)
        assert done3.state == "succeeded"
        assert done3.result is not None
        assert done3.result.measurements["achieved"]["turn_rad"] == pytest.approx(
            math.radians(-150.0), abs=math.radians(3.0)
        )

        # 4. Zero-distance move succeeds immediately once settled.
        goal4 = rt.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="move-zero",
                session_id=sid,
                context_id=ctx,
                action=BaseMoveGoal(profile="base.planar_move/1", target="base"),
            ),
        )
        done4 = _step_until_done(rt, journal, clock, goal4.goal_id, max_s=2.0)
        assert done4.state == "succeeded"


def test_planar_move_refuses_too_far_and_reports_velocity_requested_vs_achieved(tmp_path: Path) -> None:
    clock = ManualClock()
    with _runtime(FakeBackend("g1", clock), clock, tmp_path) as (rt, journal, ctx, sid):
        with pytest.raises(RobotError) as exc_info:
            rt.submit_goal(
                CLIENT,
                GoalSubmit(
                    request_id="too-far",
                    session_id=sid,
                    context_id=ctx,
                    action=BaseMoveGoal(profile="base.planar_move/1", target="base", forward_m=3.5),
                ),
            )
        assert exc_info.value.code == "limit_exceeded"
        assert exc_info.value.details.get("reason") == "too_far"

        vgoal = rt.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="vel-1",
                session_id=sid,
                context_id=ctx,
                action=BaseVelocityGoal(
                    profile="base.planar_velocity/1",
                    target="base",
                    forward_m_s=0.3,
                    left_m_s=0.0,
                    yaw_rate_rad_s=0.0,
                    duration_s=1.0,
                ),
            ),
        )
        vdone = _step_until_done(rt, journal, clock, vgoal.goal_id)
        assert vdone.state == "succeeded"
        assert vdone.result is not None
        assert vdone.result.measurements["requested"]["forward_m"] == pytest.approx(0.3)
        assert vdone.result.measurements["achieved"]["forward_m"] == pytest.approx(0.3, abs=0.05)


class _SegmentFault(FakeBackend):
    """Report only the last 20 cm as the controller faults, then coast another 4 cm."""

    def __init__(self, clock: Clock, fault: str = ""):
        super().__init__("g1", clock)
        self.fault = fault
        self.fault_time: str | None = None
        self.braking_steps = 0

    def advance(self) -> Feedback:
        base = self._groups["base"]
        if self.fault_time is not None and base.motion is None and self.braking_steps < 4:
            base.positions["x_m"] += 0.01
            base.still_for = 0.0
            self.braking_steps += 1
        fb = super().advance()
        sample = fb.samples["base"]
        if self.fault_time is None and base.positions["x_m"] >= 0.60 - 1e-9 and base.motion:
            self.fault_time = sample.capture_time_ns
            fb.activities[base.motion.activity_id] = ActivityStatus(
                "failed", {"achieved": {"forward_m": 0.2}}, error="tracking_error", detail="segment fault"
            )
            if self.fault == "fall":
                sample.values["fallen"] = True
        elif self.fault_time is not None:
            match self.fault:
                case "fall_braking" if self.braking_steps == 2:
                    sample.values["upright"] = False
                case "stale":
                    sample.capture_time_ns = self.fault_time
                case "timeline":
                    sample.clock_epoch = "restored"
                case "reset":
                    fb.context_reset_reason = "restored"
                case "invalid":
                    sample.values["localization_valid"] = False
                case "malformed":
                    sample.values["positions"].pop("yaw_rad")
                case "lost":
                    sample.valid = False
                case "ambiguous":
                    sample.values["positions"]["yaw_rad"] = math.pi
        return fb


def _metre(ctx: str, sid: str) -> GoalSubmit:
    return GoalSubmit(
        request_id="one-metre",
        session_id=sid,
        context_id=ctx,
        action=BaseMoveGoal(profile="base.planar_move/1", target="base", forward_m=1.0),
    )


def test_failed_segment_uses_original_goal_and_stopped_observation(tmp_path: Path) -> None:
    clock = ManualClock()
    with _runtime(_SegmentFault(clock), clock, tmp_path) as (rt, journal, ctx, sid):
        request = _metre(ctx, sid)
        goal = rt.submit_goal(CLIENT, request)
        done = _step_until_done(rt, journal, clock, goal.goal_id)
        result = done.result
        assert result.reason == "tracking_error" and result.stop_confirmed
        m = result.measurements
        assert m["scope"] == "whole_goal" and m["next"] == "recheck_clearance"
        assert m["posture"] == "unknown"
        start = rt.observation(m["start_observation_id"]).samples["base"]
        end = rt.observation(result.completion_observation_id).samples["base"]
        assert int(end.capture_time_ns) > int(start.capture_time_ns)
        assert end.values["positions"]["x_m"] - start.values["positions"]["x_m"] == pytest.approx(0.64)
        assert m["requested"]["forward_m"] == 1
        assert m["achieved"]["forward_m"] == pytest.approx(0.64)
        assert m["error"]["position_m"] == pytest.approx(0.36)
        assert m["diagnostics"]["last_velocity_segment"]["achieved"]["forward_m"] == 0.20
        assert m["remaining"] == {
            "status": "measured",
            "frame_id": "base_heading",
            "observation_id": result.completion_observation_id,
            "forward_m": pytest.approx(0.36),
            "left_m": 0,
            "distance_m": pytest.approx(0.36),
            "turn_rad": 0,
        }
        assert rt.submit_goal(CLIENT, request) == done
        assert "forward_m=0.36" in _goal_text(done)
        assert "recheck_clearance" in _goal_text(done)


@pytest.mark.parametrize("fault", ["stale", "timeline", "reset", "invalid", "malformed", "lost", "ambiguous"])
def test_unusable_stopping_pose_never_yields_a_correction(tmp_path: Path, fault: str) -> None:
    clock = ManualClock()
    with _runtime(_SegmentFault(clock, fault), clock, tmp_path) as (rt, journal, ctx, sid):
        request = _metre(ctx, sid)
        goal = rt.submit_goal(CLIENT, request)
        done = _step_until_done(rt, journal, clock, goal.goal_id)
        result = done.result
        assert done.state == "failed" and result.completion_observation_id is None
        m = result.measurements
        assert m["remaining"]["status"] == "unknown"
        assert set(m["remaining"]) == {"status", "reason"}
        assert not {"achieved", "displacement", "error"}.intersection(m)
        assert m["diagnostics"]["last_valid_pose"]["positions"]["x_m"] == pytest.approx(0.60)
        if fault == "lost":
            assert result.reason == "stop_unconfirmed" and result.stop_confirmed is False
            assert m["cause"] == "tracking_error" and m["next"] == "recovery_required"
        else:
            assert result.reason == "tracking_error" and result.stop_confirmed
            assert m["next"] == "observe_before_retry"
        assert rt.submit_goal(CLIENT, request) == done


@pytest.mark.parametrize("fault", ["fall", "fall_braking"])
def test_fall_outranks_speed_fault_even_if_posture_recovers(tmp_path: Path, fault: str) -> None:
    clock = ManualClock()
    with _runtime(_SegmentFault(clock, fault), clock, tmp_path) as (rt, journal, ctx, sid):
        goal = rt.submit_goal(CLIENT, _metre(ctx, sid))
        result = _step_until_done(rt, journal, clock, goal.goal_id).result
        assert result.reason == "not_upright"
        m = result.measurements
        assert m["posture"] == "fallen" and m["next"] == "recovery_required"
        assert m["diagnostics"]["cause"] == "tracking_error"
        assert m["diagnostics"]["last_velocity_segment"]["achieved"]["forward_m"] == 0.20


@pytest.mark.parametrize("signal", [{"upright": False}, {"fallen": True}, {"fallen": True, "upright": True}])
def test_fall_cannot_pass_at_destination(signal: dict[str, bool]) -> None:
    action = BaseMoveGoal(profile="base.planar_move/1", target="base")
    judge = PlanarMoveJudge(action, _default_limits(), 0, (0, 0, 0))
    pose = {"x_m": 0, "y_m": 0, "yaw_rad": 0}
    verdict = judge.update(Reading(dict(positions=pose, **signal), 1.0, still_for_s=1.0))
    assert verdict.phase == "failed" and verdict.error == "not_upright"


@pytest.mark.parametrize(
    ("start_deg", "stop_deg", "turn_deg", "x", "y", "forward", "left", "turn_left"),
    [
        (0, 90, 0, 0.60, 0, 0, -0.40, -90),
        (0, 0, 0, 1.08, 0, -0.08, 0, 0),
        (0, 0, 0, 0.97, -0.04, 0.03, 0.04, 0),
        (179, -179, 180, 0, 0, math.cos(math.radians(2)), -math.sin(math.radians(2)), 178),
        (0, 0, -180, 0, 0, 1, 0, -180),
    ],
)
def test_cancel_measures_from_stopped_axes(
    tmp_path: Path,
    start_deg: float,
    stop_deg: float,
    turn_deg: float,
    x: float,
    y: float,
    forward: float,
    left: float,
    turn_left: float,
) -> None:
    clock = ManualClock()
    backend = FakeBackend("g1", clock)
    base = backend._groups["base"]
    base.positions["yaw_rad"] = math.radians(start_deg)
    with _runtime(backend, clock, tmp_path) as (rt, journal, ctx, sid):
        request = _metre(ctx, sid)
        request.action.turn_rad = math.radians(turn_deg)
        goal = rt.submit_goal(CLIENT, request)
        for _ in range(2):
            clock.t += rt.period_s
            rt.tick()
            journal.flush()
        assert rt.goal(goal.goal_id).state == "executing"
        rt.cancel_goal(CLIENT, goal.goal_id, Authority(context_id=ctx, session_id=sid))
        base.positions.update(x_m=x, y_m=y, yaw_rad=math.radians(stop_deg))
        result = _step_until_done(rt, journal, clock, goal.goal_id).result
        assert result.reason == "cancelled" and result.stop_confirmed
        r = result.measurements["remaining"]
        assert r["forward_m"] == pytest.approx(forward)
        assert r["left_m"] == pytest.approx(left)
        assert r["distance_m"] == pytest.approx(math.hypot(forward, left))
        assert math.degrees(r["turn_rad"]) == pytest.approx(turn_left)


def test_move_timeout_after_dispatch_and_cancel_before_dispatch(tmp_path: Path) -> None:
    clock = ManualClock()
    with _runtime(FakeBackend("g1", clock), clock, tmp_path) as (rt, journal, ctx, sid):
        request = _metre(ctx, sid)
        goal = rt.submit_goal(CLIENT, request)
        cancelled = rt.cancel_goal(CLIENT, goal.goal_id, Authority(context_id=ctx, session_id=sid))
        assert cancelled.result.measurements == {"dispatch": "not_dispatched"}
        assert cancelled.result.completion_observation_id is None
        request.request_id = "timed-out"
        goal = rt.submit_goal(CLIENT, request)
        for _ in range(2):
            clock.t += rt.period_s
            rt.tick()
            journal.flush()
        clock.t += goal.contract.max_execution_s + 1
        result = _step_until_done(rt, journal, clock, goal.goal_id).result
        assert result.reason == "execution_deadline_exceeded"
        assert result.measurements["remaining"]["status"] == "measured"
        assert result.completion_observation_id


def test_restarting_with_a_dispatched_move_returns_unknown_without_replaying(tmp_path: Path) -> None:
    clock = ManualClock()
    with _runtime(FakeBackend("g1", clock), clock, tmp_path) as (rt, journal, ctx, sid):
        request = _metre(ctx, sid)
        goal = rt.submit_goal(CLIENT, request)
        assert _step_until_done(rt, journal, clock, goal.goal_id, max_s=0.25).state == "executing"

    with Journal(tmp_path / "journal.sqlite", "restart") as journal, FakeBackend("g1", clock) as backend:
        rt = Runtime("g1", backend, journal, boot_id="restart", clock=clock)
        recovered = rt.submit_goal(CLIENT, request)
        assert recovered.goal_id == goal.goal_id and recovered.state == "interrupted"
        assert recovered.result.measurements == {
            "dispatch": "uncertain",
            "remaining": {"status": "unknown", "reason": "runtime_restart"},
            "next": "recovery_required",
        }
        rt.tick()
        assert backend.effects == []


class _FaultyMoveFake(FakeBackend):
    """FakeBackend subclass that can simulate stalling (zero progress) or tilt (upright=False)."""

    def __init__(self, clock: Clock, *, stall: bool = False, tilt_after_s: float | None = None) -> None:
        super().__init__("g1", clock)
        self.stall = stall
        self.tilt_after_s = tilt_after_s
        self._start_t = clock.now()

    def track(self, activity_id: str, target: str, setpoint: BaseVelocityTarget, limits: BaseVelocityLimits) -> None:
        if self.stall:
            super().track(
                activity_id,
                target,
                BaseVelocityTarget(frame_id=setpoint.frame_id, forward_m_s=0.0, left_m_s=0.0, yaw_rate_rad_s=0.0),
                limits,
            )
            return
        super().track(activity_id, target, setpoint, limits)

    def advance(self) -> Feedback:
        fb = super().advance()
        if self.tilt_after_s is not None and (self._clock.now() - self._start_t) >= self.tilt_after_s:
            fb.samples["base"].values["upright"] = False
        return fb


def test_planar_move_fails_with_stalled_and_not_upright_and_blocked(tmp_path: Path) -> None:
    clock = ManualClock()
    with _runtime(_FaultyMoveFake(clock, stall=True), clock, tmp_path / "stall") as (rt, journal, ctx, sid):
        goal = rt.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="stall-1",
                session_id=sid,
                context_id=ctx,
                action=BaseMoveGoal(profile="base.planar_move/1", target="base", forward_m=0.8),
            ),
        )
        done = _step_until_done(rt, journal, clock, goal.goal_id, max_s=5.0)
        assert done.state == "failed"
        assert done.result is not None
        assert done.result.reason == "stalled"

    clock2 = ManualClock()
    with _runtime(_FaultyMoveFake(clock2, tilt_after_s=0.3), clock2, tmp_path / "tilt") as (rt2, journal2, ctx2, sid2):
        goal2 = rt2.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="tilt-1",
                session_id=sid2,
                context_id=ctx2,
                action=BaseMoveGoal(profile="base.planar_move/1", target="base", forward_m=0.8),
            ),
        )
        done2 = _step_until_done(rt2, journal2, clock2, goal2.goal_id, max_s=5.0)
        assert done2.state == "failed"
        assert done2.result is not None
        assert done2.result.reason == "not_upright"

    clock3 = ManualClock()
    blocked_backend = FakeBackend("g1", clock3)
    blocked_backend.faults.add(("blocked", "base"))
    with _runtime(blocked_backend, clock3, tmp_path / "blocked") as (rt3, journal3, ctx3, sid3):
        goal3 = rt3.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="blocked-1",
                session_id=sid3,
                context_id=ctx3,
                action=BaseMoveGoal(profile="base.planar_move/1", target="base", forward_m=0.8),
            ),
        )
        done3 = _step_until_done(rt3, journal3, clock3, goal3.goal_id, max_s=5.0)
        assert done3.state == "failed"


# --------------------------------------------------------------------------
# CLI `homunculus goal move` tests (including --to and --to-pixel --stop-short)
# --------------------------------------------------------------------------


class _CameraFakeG1(FakeBackend):
    """Fake G1 with one calibrated RGB-D head camera mounted straight ahead at z=1.0 m."""

    def __init__(self, clock: Clock) -> None:
        super().__init__("g1", clock)

    def describe(self) -> BackendFacts:
        facts = super().describe()
        facts.sensors = [
            *facts.sensors,
            SensorInfo(
                id="head",
                kind="camera",
                provenance="fake",
                description="synthetic calibrated RGB-D head camera",
            ),
        ]
        return facts

    def advance(self) -> Feedback:
        fb = super().advance()
        pose = fb.samples["base"].values["positions"]
        yaw = float(pose["yaw_rad"])
        fb.transforms = [
            FrameTransform(
                parent="world",
                child="base_heading",
                position_m=[float(pose["x_m"]), float(pose["y_m"]), 0.0],
                orientation_xyzw=[0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)],
                calibration="sim_exact",
            )
        ]
        return fb

    def capture(self, sensor: str) -> list[Frame]:
        if sensor != "head":
            return []
        now_ns = str(int(self._clock.now() * 1e9))
        # Optical axes in base_heading: optical +z -> base +x, optical +x -> base -y, optical +y -> base -z.
        cam_pose = Pose(
            frame_id="base_heading",
            position_m=[0.0, 0.0, 1.0],
            orientation_xyzw=[-0.5, 0.5, -0.5, 0.5],
        )
        rgb = CameraImage(
            kind="rgb",
            media_type="image/jpeg",
            width=64,
            height=48,
            clock_id="wall",
            clock_epoch="boot",
            capture_time_ns=now_ns,
            calibration="sim_exact",
            focal_px=[64.0, 64.0],
            principal_px=[32.0, 24.0],
            camera_pose=cam_pose,
        )
        depth = rgb.model_copy(update={"kind": "depth", "media_type": "application/x-npy"})
        arr = np.full((48, 64), 1.2, dtype=np.float32)
        buf = io.BytesIO()
        np.save(buf, arr)
        return [Frame(rgb, b"\xff\xd8\xff\xd9"), Frame(depth, buf.getvalue())]


def test_cli_goal_move_relative_to_and_to_pixel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HOMUNCULUS_HOME", str(tmp_path / "home"))
    with (
        Journal(tmp_path / "journal.sqlite", "boot-cli-move") as journal,
        _CameraFakeG1(SystemClock()) as backend,
    ):
        runtime = Runtime("g1", backend, journal, boot_id="boot-cli-move")
        service = Service(
            {"g1": runtime},
            {"client-token": CLIENT, "operator-token": OPERATOR},
            "boot-cli-move",
            ServiceLimits(),
        )
        with serving(service) as url:
            assert cli_main(["connect", url, "--token", "client-token", "--operator-token", "operator-token"]) == 0
            assert cli_main(["session", "open"]) == 0
            capsys.readouterr()

            assert cli_main(["--json", "goal", "move", "--forward", "0.4", "--turn", "20", "--wait"]) == 0
            out = json.loads(capsys.readouterr().out)
            assert out["state"] == "succeeded"
            result = out["result"]
            assert result["stop_confirmed"] is True
            assert result["measurements"]["achieved"]["forward_m"] == pytest.approx(0.4, abs=0.05)
            assert result["measurements"]["next"] == "complete"
            remaining = result["measurements"]["remaining"]
            assert remaining["observation_id"] == result["completion_observation_id"]
            assert remaining["status"] == "measured" and remaining["distance_m"] <= 0.05

            assert cli_main(["--json", "goal", "move", "--to", "0.8", "0.0", "--stop-short", "0.3", "--wait"]) == 0
            out2 = json.loads(capsys.readouterr().out)
            assert out2["state"] == "succeeded"
            assert out2["contract"]["action"]["forward_m"] == pytest.approx(0.5, abs=1e-6)

            assert cli_main(["--json", "goal", "move", "--to-pixel", "32", "24", "--stop-short", "0.4", "--wait"]) == 0
            out3 = json.loads(capsys.readouterr().out)
            assert out3["state"] == "succeeded"
            assert out3["contract"]["action"]["forward_m"] == pytest.approx(0.8, abs=0.02)
            assert out3["contract"]["action"]["left_m"] == pytest.approx(0.0, abs=0.02)
            assert out3["result"]["measurements"]["achieved"]["forward_m"] == pytest.approx(0.8, abs=0.05)

            assert cli_main(["describe"]) == 0
            desc_text = capsys.readouterr().out
            assert "base.planar_move/1" in desc_text


# --------------------------------------------------------------------------
# Audit regression tests
# --------------------------------------------------------------------------


class _OvershootDuringTurnFake(FakeBackend):
    """FakeBackend whose base drifts past goal_xy once while turning (simulating momentum / turn drift)."""

    def __init__(self, clock: Clock) -> None:
        super().__init__("g1", clock)
        self._nudged = False

    def track(self, activity_id: str, target: str, setpoint: BaseVelocityTarget, limits: BaseVelocityLimits) -> None:
        if not self._nudged and abs(setpoint.yaw_rate_rad_s) > 0.05 and abs(setpoint.forward_m_s) < 1e-6:
            self._nudged = True
            self._robot.groups[0].positions["x_m"] += 0.09
        super().track(activity_id, target, setpoint, limits)


def test_planar_move_recovers_from_overshoot_during_turn_without_stalling(tmp_path: Path) -> None:
    clock = ManualClock()
    with _runtime(_OvershootDuringTurnFake(clock), clock, tmp_path) as (rt, journal, ctx, sid):
        goal = rt.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="overshoot-recover",
                session_id=sid,
                context_id=ctx,
                action=BaseMoveGoal(
                    profile="base.planar_move/1",
                    target="base",
                    forward_m=0.5,
                    turn_rad=math.radians(30.0),
                ),
            ),
        )
        done = _step_until_done(rt, journal, clock, goal.goal_id)
        assert done.state == "succeeded"
        assert done.result is not None
        assert done.result.measurements["error"]["position_m"] <= 0.05
        assert abs(done.result.measurements["error"]["yaw_rad"]) <= math.radians(3.0)


class _SilentStreamActivityFake(FakeBackend):
    """Stream backend whose advance() omits tracked goal_ids from feedback.activities."""

    def __init__(self, clock: Clock) -> None:
        super().__init__("g1", clock)
        self.stop_calls: list[list[str]] = []

    def advance(self) -> Feedback:
        fb = super().advance()
        fb.activities.clear()
        return fb

    def stop(self, resources: list[str]) -> None:
        self.stop_calls.append(list(resources))
        super().stop(resources)


def test_planar_move_stops_backend_on_finishing_without_activity_echo(tmp_path: Path) -> None:
    clock = ManualClock()
    backend = _SilentStreamActivityFake(clock)
    with _runtime(backend, clock, tmp_path) as (rt, journal, ctx, sid):
        goal = rt.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="silent-stream",
                session_id=sid,
                context_id=ctx,
                action=BaseMoveGoal(profile="base.planar_move/1", target="base", forward_m=0.3),
            ),
        )
        done = _step_until_done(rt, journal, clock, goal.goal_id)
        assert done.state == "succeeded"
        assert ["base"] in backend.stop_calls


class _NativePlanarMoveFake(FakeBackend):
    """FakeBackend that natively binds base.planar_move/1 (dispatched via apply(), never track())."""

    reports_goal_samples = False

    def __init__(self, clock: Clock, *, keep_velocity_stream: bool = False) -> None:
        super().__init__("g1", clock)
        self._keep_velocity_stream = keep_velocity_stream
        self.applied: list[str] = []
        self.tracked: list[str] = []
        self._active_move: tuple[str, float, float] | None = None

    def describe(self) -> BackendFacts:
        facts = super().describe()
        bindings = list(facts.bindings)
        if not self._keep_velocity_stream:
            bindings = [b for b in bindings if b.profile != "base.planar_velocity/1"]
        bindings.append(
            ProfileBinding(
                profile="base.planar_move/1",
                target="base",
                role="base",
                resources=["base"],
                modes=["goal"],
                controller="fake_base_move",
                assistance="none",
                limits=_default_limits(),
                stop_deadline_wall_s=2.0,
            )
        )
        return BackendFacts(
            info=facts.info,
            world_id=facts.world_id,
            mode=facts.mode,
            clock_mode=facts.clock_mode,
            clocks=facts.clocks,
            frames=facts.frames,
            sensors=facts.sensors,
            revisions=facts.revisions,
            resources=facts.resources,
            bindings=bindings,
            concurrent=facts.concurrent,
            management=facts.management,
            period_s=facts.period_s,
            stop_requires_session=facts.stop_requires_session,
        )

    def apply(self, goal_id: str, command: GoalCommand) -> None:
        if command.action.profile == "base.planar_move/1":
            self.applied.append(goal_id)
            assert isinstance(command.action, BaseMoveGoal)
            self._active_move = (goal_id, command.action.forward_m, command.action.left_m)
            return
        super().apply(goal_id, command)

    def track(self, activity_id: str, target: str, setpoint: BaseVelocityTarget, limits: BaseVelocityLimits) -> None:
        self.tracked.append(activity_id)
        super().track(activity_id, target, setpoint, limits)

    def advance(self) -> Feedback:
        if self._active_move is not None:
            gid, fwd, left = self._active_move
            grp = self._robot.groups[0]
            grp.positions["x_m"] = fwd
            grp.positions["y_m"] = left
            grp.still_for = grp.settle_time_s
            fb = super().advance()
            fb.activities[gid] = ActivityStatus("done")
            fb.stopped["base"] = True
            return fb
        return super().advance()


@pytest.mark.parametrize("keep_velocity_stream", [False, True])
def test_native_planar_move_backend_dispatches_via_apply(tmp_path: Path, keep_velocity_stream: bool) -> None:
    clock = ManualClock()
    backend = _NativePlanarMoveFake(clock, keep_velocity_stream=keep_velocity_stream)
    with _runtime(backend, clock, tmp_path) as (rt, journal, ctx, sid):
        goal = rt.submit_goal(
            CLIENT,
            GoalSubmit(
                request_id="native-move",
                session_id=sid,
                context_id=ctx,
                action=BaseMoveGoal(profile="base.planar_move/1", target="base", forward_m=0.4),
            ),
        )
        done = _step_until_done(rt, journal, clock, goal.goal_id)
        assert done.state == "succeeded"
        assert backend.applied == [goal.goal_id]
        assert backend.tracked == []
