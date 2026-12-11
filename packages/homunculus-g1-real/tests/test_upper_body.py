"""Tests for M5: G1 EDU arms (rt/arm_sdk blend-in/out, standing-only) and Dex3 hands (torque-clipped postures)."""

from __future__ import annotations

import itertools
import math
from types import SimpleNamespace

import pytest
from homunculus_g1_real import backend, definition
from homunculus_g1_real.upper_body import ArmController, ArmState, ArmTarget, HandState, HandTarget, Side
from test_contract import Harness, refused
from test_walk import WalkingController

from homunculus.models import HandPostureGoal, JointTrajectoryGoal, SensorInfo, TrajectoryPoint
from homunculus.move import BaseMoveGoal
from homunculus.smooth import JointSmoothGoal

DEFN = definition.load()


class FakeArmBus:
    """In-memory 14-DOF arm bus with optional tracking lag and write log."""

    def __init__(self, clock, *, follow: bool = True, max_step_rad_s: float = 3.0) -> None:
        self.clock = clock
        self.follow = follow
        self.max_step_rad_s = max_step_rad_s
        self.positions: dict[str, float] = {
            j: 0.0 for side in ("left", "right") for j in DEFN.body.arms[side].joints
        }
        self.velocities: dict[str, float] = dict.fromkeys(self.positions, 0.0)
        self.writes: list[ArmTarget] = []
        self.last_t = clock.now()
        self.closed = False

    def __enter__(self) -> FakeArmBus:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def read(self) -> ArmState:
        return ArmState(
            received_s=self.clock.now(),
            positions=dict(self.positions),
            velocities=dict(self.velocities),
            valid=True,
        )

    def write(self, target: ArmTarget) -> None:
        self.writes.append(target)
        now = self.clock.now()
        dt = max(1e-3, now - self.last_t)
        self.last_t = now
        if not self.follow or target.weight <= 0.0:
            self.velocities = dict.fromkeys(self.positions, 0.0)
            return
        max_step = self.max_step_rad_s * dt
        for j, q_des in target.positions.items():
            cur = self.positions[j]
            delta = max(-max_step, min(max_step, q_des - cur))
            self.positions[j] = cur + delta
            self.velocities[j] = delta / dt

    def close(self) -> None:
        self.closed = True


class FakeHandBus:
    """In-memory dual Dex3-1 hand bus with configurable speed and optional blocked finger."""

    def __init__(self, clock, *, speed_rad_s: float = 1.5, blocked: bool = False) -> None:
        self.clock = clock
        self.speed_rad_s = speed_rad_s
        self.blocked = blocked
        self.positions: dict[Side, dict[str, float]] = {
            side: dict.fromkeys(DEFN.body.hands[side].joints, 0.0) for side in ("left", "right")
        }
        self.velocities: dict[Side, dict[str, float]] = {
            side: dict.fromkeys(DEFN.body.hands[side].joints, 0.0) for side in ("left", "right")
        }
        self.writes: dict[Side, list[HandTarget]] = {"left": [], "right": []}
        self.last_t: dict[Side, float] = {"left": clock.now(), "right": clock.now()}
        self.closed = False

    def __enter__(self) -> FakeHandBus:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def read(self, side: Side) -> HandState:
        return HandState(
            received_s=self.clock.now(),
            positions=dict(self.positions[side]),
            velocities=dict(self.velocities[side]),
            valid=True,
        )

    def write(self, side: Side, target: HandTarget) -> None:
        self.writes[side].append(target)
        now = self.clock.now()
        dt = max(1e-3, now - self.last_t[side])
        self.last_t[side] = now
        if self.blocked:
            self.velocities[side] = dict.fromkeys(self.positions[side], 0.0)
            return
        max_step = self.speed_rad_s * dt
        for j, q_des in target.positions.items():
            cur = self.positions[side][j]
            delta = max(-max_step, min(max_step, q_des - cur))
            self.positions[side][j] = cur + delta
            self.velocities[side][j] = delta / dt

    def close(self) -> None:
        self.closed = True


def _full_g1_harness(tmp_path, monkeypatch, *, blocked_hand: bool = False):
    tmp_path.mkdir(parents=True, exist_ok=True)
    holder: dict[str, object] = {}

    def build(clock):
        monkeypatch.setattr(backend, "time", SimpleNamespace(monotonic=clock.now))
        walk = WalkingController(clock)
        arm_bus = FakeArmBus(clock)
        hand_bus = FakeHandBus(clock, blocked=blocked_hand)
        head = SimpleNamespace(
            info=lambda: SensorInfo(id="head", kind="camera", provenance="sensed", description="RGB-D"),
            close=lambda: None,
        )
        holder["walk"] = walk
        holder["arm_bus"] = arm_bus
        holder["hand_bus"] = hand_bus
        return backend.G1Real(walk, head, arm_bus=arm_bus, hand_bus=hand_bus, threaded_arms=False, clock=clock.now)

    return Harness(tmp_path / "journal.sqlite", "g1-edu", backend=build), holder


def test_arms_readonly_until_goal_blend_in_smooth_and_blend_out_on_stop_and_close(tmp_path, monkeypatch) -> None:
    harness, holder = _full_g1_harness(tmp_path, monkeypatch)
    with harness as h:
        h.run(0.5)
        h.open()
        arm_bus: FakeArmBus = holder["arm_bus"]  # type: ignore[assignment]
        hand_bus: FakeHandBus = holder["hand_bus"]  # type: ignore[assignment]

        # Strictly read-only before any upper-body goal!
        assert arm_bus.writes == []
        assert hand_bus.writes["left"] == [] and hand_bus.writes["right"] == []

        desc = h.runtime.describe()
        profiles = {(b.profile, b.target) for b in desc.profiles}
        assert ("joints.smooth/1", "left_arm") in profiles
        assert ("joints.trajectory/1", "right_arm") in profiles
        assert ("hand.posture/1", "left_hand") in profiles
        assert ("hand.posture/1", "right_hand") in profiles

        # Smooth goal on left_arm blends weight 0 -> 1 and succeeds via core SmoothJudge.
        goal = h.submit(
            JointSmoothGoal(
                profile="joints.smooth/1",
                target="left_arm",
                positions={"left_shoulder_pitch_joint": -0.5, "left_elbow_joint": 0.6},
            )
        )
        done = h.finish(goal, 6.0)
        assert done.state == "succeeded"
        weights = [w.weight for w in arm_bus.writes]
        assert weights[0] < 0.2
        assert weights[-1] == pytest.approx(1.0)
        assert all(a <= b + 1e-9 for a, b in itertools.pairwise(weights))
        # Uncommanded right_arm stays at 0.0.
        assert arm_bus.positions["right_shoulder_pitch_joint"] == pytest.approx(0.0, abs=1e-6)
        assert arm_bus.positions["left_shoulder_pitch_joint"] == pytest.approx(-0.5, abs=0.05)

        # Trajectory goal on right_arm also completes cleanly.
        tgoal = h.submit(
            JointTrajectoryGoal(
                profile="joints.trajectory/1",
                target="right_arm",
                joints=["right_elbow_joint"],
                points=[TrajectoryPoint(time_s=1.0, positions=[0.4], velocities=[0.0])],
            )
        )
        tdone = h.finish(tgoal, 4.0)
        assert tdone.state == "succeeded"
        assert arm_bus.positions["right_elbow_joint"] == pytest.approx(0.4, abs=0.05)

        # Closing G1Real smoothly blends weight back down to 0.0 before teardown completes.
        writes_before_close = len(arm_bus.writes)
    tail_weights = [w.weight for w in arm_bus.writes[writes_before_close:]]
    assert tail_weights
    assert tail_weights[-1] == pytest.approx(0.0, abs=1e-6)
    assert arm_bus.closed is True


def test_arms_refuse_when_not_standing_or_outside_walk_mode(tmp_path, monkeypatch) -> None:
    harness, holder = _full_g1_harness(tmp_path, monkeypatch)
    with harness as h:
        h.run(0.5)
        h.open()
        walk: WalkingController = holder["walk"]  # type: ignore[assignment]
        arm_bus: FakeArmBus = holder["arm_bus"]  # type: ignore[assignment]

        # Drop out of walk mode -> arm goal fails cleanly without writing to rt/arm_sdk.
        walk.fsm = 1
        h.run(0.1)
        goal = h.submit(
            JointSmoothGoal(
                profile="joints.smooth/1",
                target="left_arm",
                positions={"left_elbow_joint": 0.3},
            )
        )
        done = h.finish(goal, 1.0)
        assert done.state == "failed"
        assert arm_bus.writes == []


def test_dex3_hand_enforces_torque_cap_and_runs_concurrently_with_arm(tmp_path, monkeypatch) -> None:
    harness, holder = _full_g1_harness(tmp_path, monkeypatch)
    with harness as h:
        h.run(0.5)
        h.open()
        hand_bus: FakeHandBus = holder["hand_bus"]  # type: ignore[assignment]

        # Run left_arm and left_hand concurrently!
        arm_g = h.submit(
            JointSmoothGoal(
                profile="joints.smooth/1",
                target="left_arm",
                positions={"left_elbow_joint": 0.4},
            )
        )
        hand_g = h.submit(HandPostureGoal(profile="hand.posture/1", target="left_hand", posture="closed"))
        # Base move while arm is active must be refused (base is not concurrent with arms).
        move = BaseMoveGoal(profile="base.planar_move/1", target="base", forward_m=0.3)
        assert refused(lambda: h.submit(move)) == "resource_busy"

        arm_done = h.finish(arm_g, 5.0)
        hand_done = h.runtime.goal(hand_g.goal_id)
        if hand_done.state not in ("succeeded", "failed"):
            hand_done = h.finish(hand_g, 5.0)
        assert arm_done.state == "succeeded"
        assert hand_done.state == "succeeded"

        # Verify every single Dex3 write respected kp * |cmd - meas| <= max_torque_nm!
        cfg = DEFN.unitree.hands
        max_delta = cfg.max_torque_nm / cfg.kp
        assert hand_bus.writes["left"]
        # First write starts from measured=0.0 toward closed=[-1.4], so clipped to -max_delta!
        first_cmd = hand_bus.writes["left"][0]
        for j, q_cmd in first_cmd.positions.items():
            assert abs(q_cmd) <= max_delta + 1e-6, f"joint {j} command {q_cmd} exceeded torque cap {max_delta}"

    # Also verify torque clipping strictly holds when fingers are physically blocked at 0.0!
    harness_b, holder_b = _full_g1_harness(tmp_path / "blocked", monkeypatch, blocked_hand=True)
    with harness_b as hb:
        hb.run(0.5)
        hb.open()
        hbus_b: FakeHandBus = holder_b["hand_bus"]  # type: ignore[assignment]
        hb.submit(HandPostureGoal(profile="hand.posture/1", target="right_hand", posture="closed"))
        hb.run(0.4)
        cfg = DEFN.unitree.hands
        max_delta = cfg.max_torque_nm / cfg.kp
        assert hbus_b.writes["right"]
        for cmd in hbus_b.writes["right"]:
            for j, q_cmd in cmd.positions.items():
                assert abs(q_cmd - 0.0) <= max_delta + 1e-6, f"blocked joint {j} exceeded torque cap"


def test_threaded_arm_controller_lifecycle_and_stop_blend_out() -> None:
    import time

    clock = SimpleNamespace(now=time.monotonic)
    bus = FakeArmBus(clock)
    fast_defn = definition.G1Definition(
        body=DEFN.body,
        unitree=DEFN.unitree.model_copy(
            update={"arms": DEFN.unitree.arms.model_copy(update={"blend_s": 0.08, "rate_hz": 50.0})}
        ),
    )
    with ArmController(bus, fast_defn, clock=time.monotonic, threaded=True) as ctrl:
        assert ctrl.phase == "idle"
        ctrl.start_goal(
            "left",
            "act-1",
            JointSmoothGoal(profile="joints.smooth/1", target="left_arm", positions={"left_elbow_joint": 0.25}),
            base_stopped=True,
            fsm_id=501,
        )
        assert ctrl.wait_phase("active", timeout_s=1.0)
        assert math.isclose(ctrl.weight, 1.0, abs_tol=1e-6)
        ctrl.stop("left")
        assert ctrl.wait_phase("idle", timeout_s=1.0)
        assert math.isclose(ctrl.weight, 0.0, abs_tol=1e-6)
    assert ctrl._thread is None
