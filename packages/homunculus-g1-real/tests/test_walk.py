"""Exercise the real Homunculus goal and stopping lifecycle with deterministic Unitree readings."""

import math
from types import SimpleNamespace

import pytest
from conftest import CLIENT
from homunculus_g1_real import backend, sdk
from test_contract import Harness, drive

from homunculus.models import Authority, SensorInfo
from homunculus.move import BaseMoveGoal


class WalkingController:
    def __init__(self, clock, *, lag_s: float = 0.0):
        self.clock = clock
        self.lag_s = lag_s
        self.commands = []
        self.follow = True
        self.fsm = 501
        self.cmd_vx = self.cmd_vy = self.cmd_w = 0.0
        self.vx = self.vy = self.w = 0.0
        self.x = self.y = self.yaw = 0.0
        self.at = clock.now()
        self.freeze = False

    def request(self, command=None):
        now = self.clock.now()
        if command is not None:
            velocity, deadline = command
            if any(velocity):
                assert 0 < deadline - now <= sdk.PULSE_S + 1e-9
            self.commands.append(velocity)
            if self.follow:
                self.cmd_vx, self.cmd_vy, self.cmd_w = velocity
            else:
                self.cmd_vx = self.cmd_vy = self.cmd_w = 0.0
            if self.lag_s <= 0.0:
                self.vx, self.vy, self.w = self.cmd_vx, self.cmd_vy, self.cmd_w
            return None
        if not self.freeze:
            dt = now - self.at
            if dt > 0.0:
                if self.lag_s > 0.0:
                    alpha = 1.0 - math.exp(-dt / self.lag_s)
                    self.vx += alpha * (self.cmd_vx - self.vx)
                    self.vy += alpha * (self.cmd_vy - self.vy)
                    self.w += alpha * (self.cmd_w - self.w)
                else:
                    self.vx, self.vy, self.w = self.cmd_vx, self.cmd_vy, self.cmd_w
                c, s = math.cos(self.yaw), math.sin(self.yaw)
                self.x += dt * (self.vx * c - self.vy * s)
                self.y += dt * (self.vx * s + self.vy * c)
                self.yaw = math.remainder(self.yaw + dt * self.w, 2 * math.pi)
            self.at = now
        return {
            "received_s": self.at,
            "pose": (self.x, self.y, self.yaw),
            "speed": (math.hypot(self.vx, self.vy), self.w),
            "tilt": (0.0, 0.0),
            "error": None,
            "fsm_id": self.fsm,
            "fsm_error": None,
        }

    def close(self):
        pass


@pytest.fixture
def g1(tmp_path, monkeypatch):
    def build(clock):
        monkeypatch.setattr(backend, "time", SimpleNamespace(monotonic=clock.now))
        head = SimpleNamespace(
            info=lambda: SensorInfo(id="head", kind="camera", provenance="sensed", description="RGB"),
            close=lambda: None,
        )
        return backend.G1Real(WalkingController(clock), head)

    with Harness(tmp_path / "journal.sqlite", "g1-edu", backend=build) as h:
        h.run(0.5)
        h.open()
        assert h.backend.sdk.commands == []
        yield h


@pytest.mark.parametrize("follows,expected", [(True, "succeeded"), (False, "failed")])
def test_acknowledgement_needs_measured_travel_and_stop(g1, follows, expected):
    sdk_client = g1.backend.sdk
    sdk_client.follow = follows
    goal = g1.submit(drive(-0.20, 1.5))
    done = g1.finish(goal, 2.5)
    assert done.state == expected
    assert sdk_client.commands[-1] == backend.ZERO
    if follows:
        assert done.result.measurements["displacement"]["x_m"] == pytest.approx(-0.30, abs=0.01)
    else:
        assert done.result.reason == "tracking_error"
        assert done.result.stop_confirmed


def test_leaving_walk_mode_never_renews_motion(g1):
    client = g1.backend.sdk
    goal = g1.submit(drive(0.20, 2))
    g1.run(0.3)
    assert any(client.commands[-1])
    before = len(client.commands)
    client.fsm = 1
    done = g1.finish(goal, 1)
    assert client.commands[before:] == [backend.ZERO]
    assert (done.state, done.result.reason, done.result.stop_confirmed) == ("failed", "locomotion_error", True)


def test_stalled_control_loop_cannot_resume_an_expired_pulse(g1):
    client = g1.backend.sdk
    goal = g1.submit(drive(0.20, 1.5))
    g1.run(0.8)
    count = len(client.commands)
    g1.clock.t += 1.0
    done = g1.finish(goal, 1)
    assert client.commands[count:] == [backend.ZERO]
    assert done.state == "failed" and "pulse expired" in done.result.detail


def test_stale_odometry_cannot_confirm_a_stop(g1):
    client = g1.backend.sdk
    goal = g1.submit(drive(0.20, 2))
    g1.run(0.4)
    client.freeze = True
    done = g1.finish(goal, 4)
    assert client.commands[-1] == backend.ZERO
    assert (done.result.reason, done.result.stop_confirmed) == ("stop_unconfirmed", False)
    assert not g1.runtime.observe().samples["base"].valid


def test_frozen_controller_timestamp_cannot_refresh_odometry():
    odom = sdk.Odometry()
    msg = SimpleNamespace(
        stamp=SimpleNamespace(sec=5, nanosec=0),
        position=[0, 0, 0],
        velocity=[0, 0, 0],
        imu_state=SimpleNamespace(rpy=[0, 0, 0]),
        yaw_speed=0,
        error_code=0,
    )
    odom.receive(msg)
    first = odom.latest
    odom.receive(msg)
    assert odom.latest is first
    msg.stamp.sec += 1
    msg.position[0] = float("nan")
    odom.receive(msg)
    assert odom.latest["error"] and odom.latest["pose"] is None


def test_factory_sdk_without_mode_method_calls_only_the_mode_query():
    queries = []

    def call(api, body):
        queries.append((api, body))
        return 0, '{"data":0}'

    assert sdk.fsm_id(SimpleNamespace(_Call=call)) == 0
    assert queries == [(7001, "{}")]
    with pytest.raises(RuntimeError, match="3104"):
        sdk.fsm_id(SimpleNamespace(_Call=lambda *_: (3104, None)))


@pytest.mark.parametrize("distance_m", [0.3, 0.6, 1.0])
def test_closed_loop_move_lands_within_5cm_under_realistic_lag(tmp_path, monkeypatch, distance_m):
    def build(clock):
        monkeypatch.setattr(backend, "time", SimpleNamespace(monotonic=clock.now))
        head = SimpleNamespace(
            info=lambda: SensorInfo(id="head", kind="camera", provenance="sensed", description="RGB"),
            close=lambda: None,
        )
        return backend.G1Real(WalkingController(clock, lag_s=0.30), head)

    with Harness(tmp_path / "journal.sqlite", "g1-edu", backend=build) as h:
        h.run(0.5)
        h.open()
        desc = h.runtime.describe()
        assert desc.backend.notes
        profiles = {b.profile: b for b in desc.profiles}
        assert "stream" in profiles["base.planar_velocity/1"].modes
        assert "base.planar_move/1" in profiles

        goal = h.submit(BaseMoveGoal(profile="base.planar_move/1", target="base", forward_m=distance_m))
        done = h.finish(goal, 12.0)
        assert done.state == "succeeded"
        assert done.result is not None
        assert done.result.measurements["achieved"]["forward_m"] == pytest.approx(distance_m, abs=0.05)
        assert done.result.measurements["error"]["position_m"] <= 0.05
        assert h.backend.sdk.commands[-1] == backend.ZERO


def test_closed_loop_move_diagonal_turn_and_mode_lost(tmp_path, monkeypatch):
    def build(clock):
        monkeypatch.setattr(backend, "time", SimpleNamespace(monotonic=clock.now))
        head = SimpleNamespace(
            info=lambda: SensorInfo(id="head", kind="camera", provenance="sensed", description="RGB"),
            close=lambda: None,
        )
        return backend.G1Real(WalkingController(clock, lag_s=0.25), head)

    with Harness(tmp_path / "journal.sqlite", "g1-edu", backend=build) as h:
        h.run(0.5)
        h.open()
        goal = h.submit(
            BaseMoveGoal(
                profile="base.planar_move/1",
                target="base",
                forward_m=0.5,
                left_m=0.2,
                turn_rad=math.radians(30.0),
            )
        )
        done = h.finish(goal, 14.0)
        assert done.state == "succeeded"
        assert done.result.measurements["achieved"]["forward_m"] == pytest.approx(0.5, abs=0.05)
        assert done.result.measurements["achieved"]["left_m"] == pytest.approx(0.2, abs=0.05)
        assert done.result.measurements["achieved"]["turn_rad"] == pytest.approx(
            math.radians(30.0), abs=math.radians(3.0)
        )

        # Dropping out of walking mode mid-move fails with mode_lost and stops cleanly.
        goal2 = h.submit(BaseMoveGoal(profile="base.planar_move/1", target="base", forward_m=0.8))
        h.run(0.3)
        h.backend.sdk.fsm = 1
        done2 = h.finish(goal2, 2.0)
        assert (done2.state, done2.result.reason, done2.result.stop_confirmed) == ("failed", "mode_lost", True)
        assert h.backend.sdk.commands[-1] == backend.ZERO


def test_stream_mode_accepts_velocity_updates_and_closes_cleanly(g1):
    stream = g1.open_stream(forward=0.2, validity=0.5)
    g1.run(0.3)
    g1.update(stream, 2, forward=0.25)
    g1.run(0.3)
    g1.runtime.close_stream(CLIENT, stream.stream_id, Authority(session_id=g1.session, context_id=g1.context))
    g1.run(0.6)
    closed = g1.runtime.stream(stream.stream_id)
    assert closed.state == "closed"
    assert g1.backend.sdk.commands[-1] == backend.ZERO
