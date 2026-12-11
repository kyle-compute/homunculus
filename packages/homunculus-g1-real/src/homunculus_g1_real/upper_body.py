"""G1 EDU upper-body controllers (arms via rt/arm_sdk and Dex3-1 hands) behind clean bus Protocols.

All limits, motor orders, gains, and hand-over times come from body.toml and unitree.toml via
G1Definition. Completion verdicts stay in core Runtime judges (`SmoothJudge`, `TrajectoryJudge`,
`PostureJudge`); these controllers only track references, enforce standing-only / joint-limit /
torque-cap safety rules, and manage smooth arm hand-over (`weight` 0 -> 1 -> 0 over `blend_s`).
"""

from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal, Protocol, Self

from homunculus.models import HandPostureGoal, JointTrajectoryGoal, TrajectoryPoint
from homunculus.profiles import Reading, sample_trajectory
from homunculus.smooth import JointSmoothGoal, solve_smooth

from .definition import G1Definition

Side = Literal["left", "right"]
ArmPhase = Literal["idle", "blending_in", "active", "blending_out"]


@dataclass(frozen=True)
class ArmState:
    """Measured 14-DOF G1 arm joint state from rt/lowstate (or simulator equivalent)."""

    received_s: float
    positions: dict[str, float]
    velocities: dict[str, float]
    valid: bool
    error: str | None = None


@dataclass(frozen=True)
class ArmTarget:
    """One rt/arm_sdk command frame: target positions for all 14 arm joints plus hand-over weight."""

    positions: dict[str, float]
    kp: float
    kd: float
    weight: float


@dataclass(frozen=True)
class HandState:
    """Measured 7-DOF Dex3-1 hand joint state from rt/dex3/{side}/state."""

    received_s: float
    positions: dict[str, float]
    velocities: dict[str, float]
    valid: bool
    error: str | None = None


@dataclass(frozen=True)
class HandTarget:
    """One Dex3-1 HandCmd frame: torque-clipped target positions for all 7 finger joints."""

    positions: dict[str, float]
    kp: float
    kd: float


class ArmBus(Protocol):
    """Transport boundary for G1 arm state/commands (real DDS, Unitree sim DDS, or fake in tests)."""

    def __enter__(self) -> Self: ...
    def __exit__(self, *_: object) -> None: ...
    def read(self) -> ArmState: ...
    def write(self, target: ArmTarget) -> None: ...
    def close(self) -> None: ...


class HandBus(Protocol):
    """Transport boundary for Dex3-1 hand state/commands."""

    def __enter__(self) -> Self: ...
    def __exit__(self, *_: object) -> None: ...
    def read(self, side: Side) -> HandState: ...
    def write(self, side: Side, target: HandTarget) -> None: ...
    def close(self) -> None: ...


@dataclass
class _ArmMotion:
    activity_id: str
    started_s: float
    duration_s: float
    evaluate: Callable[[float], dict[str, float]]


def _clamp(value: float, low: float, high: float) -> float:
    return max(low, min(high, value))


class ArmController:
    """Manages left_arm and right_arm via rt/arm_sdk with smooth 0->1->0 hand-over and joint clamping.

    Read-only while idle (`phase == "idle"`, `weight == 0.0`). On the first arm goal, seeds both
    arms from measured angles, ramps `weight` 0 -> 1 over `blend_s`, and tracks the goal's smooth
    or waypoint reference. On `stop()` (once no arm goal remains) or `release()`/`close()`, freezes
    the reference at measured angles and ramps `weight` 1 -> 0 over `blend_s`.
    """

    def __init__(
        self,
        bus: ArmBus,
        defn: G1Definition,
        *,
        clock: Callable[[], float] = time.monotonic,
        threaded: bool = True,
    ) -> None:
        self._bus = bus
        self._defn = defn
        self._clock = clock
        self._threaded = threaded
        self._lock = threading.Lock()
        self._phase_changed = threading.Condition(self._lock)
        self._stop_event = threading.Event()
        self._thread: threading.Thread | None = None

        self._bounds: dict[str, tuple[float, float]] = {}
        self._side_joints: dict[Side, list[str]] = {}
        for side in ("left", "right"):
            arm = defn.body.arms[side]
            assert arm.lower is not None and arm.upper is not None
            self._side_joints[side] = list(arm.joints)
            for name, lo, hi in zip(arm.joints, arm.lower, arm.upper, strict=True):
                self._bounds[name] = (lo, hi)

        self._phase: ArmPhase = "idle"
        self._weight: float = 0.0
        self._blend_start_s: float = 0.0
        self._blend_start_weight: float = 0.0
        self._hold: dict[str, float] = {}
        self._motions: dict[Side, _ArmMotion | None] = {"left": None, "right": None}
        self._latest: ArmState = bus.read()
        self._last_error: str | None = None

    def __enter__(self) -> Self:
        if self._threaded:
            self._stop_event.clear()
            self._thread = threading.Thread(target=self._loop, name="g1-arm-sdk", daemon=True)
            self._thread.start()
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    @property
    def phase(self) -> ArmPhase:
        with self._lock:
            return self._phase

    def wait_phase(self, target: ArmPhase, timeout_s: float) -> bool:
        """Wait on the phase condition until the controller reaches `target` (no sleep polling)."""
        with self._phase_changed:
            return self._phase_changed.wait_for(lambda: self._phase == target, timeout=timeout_s)

    @property
    def weight(self) -> float:
        with self._lock:
            return self._weight

    @property
    def latest(self) -> ArmState:
        with self._lock:
            return self._latest

    def holding(self, side: Side) -> dict[str, float]:
        with self._lock:
            joints = self._side_joints[side]
            source = self._hold or self._latest.positions
            return {j: source[j] for j in joints if j in source}

    def has_active_motion(self, side: Side) -> bool:
        with self._lock:
            return self._motions[side] is not None

    def start_goal(
        self,
        side: Side,
        activity_id: str,
        action: JointSmoothGoal | JointTrajectoryGoal,
        *,
        base_stopped: bool,
        fsm_id: int | None,
    ) -> None:
        cfg = self._defn.unitree.arms
        if cfg.only_when_standing:
            if fsm_id not in self._defn.unitree.walking.modes:
                raise RuntimeError(
                    f"Unitree FSM {fsm_id} is outside supported walking modes {self._defn.unitree.walking.modes}; "
                    "arms only move while standing in walk mode"
                )
            if not base_stopped:
                raise RuntimeError("base is not stationary; arms only move while the base stands still")

        state = self._bus.read()
        if not state.valid:
            raise RuntimeError(f"no valid arm measurement from rt/lowstate: {state.error or 'stale'}")
        now = self._clock()
        joints = self._side_joints[side]

        if isinstance(action, JointSmoothGoal):
            limits = self._defn.arm_smooth_limits(side)
            start_pos = {j: state.positions[j] for j in joints}
            start_vel = {j: state.velocities.get(j, 0.0) for j in joints}
            plan = solve_smooth(action, limits, Reading({"positions": start_pos, "velocities": start_vel}, now))

            def evaluate(elapsed_s: float) -> dict[str, float]:
                q, _v = plan.sample(min(elapsed_s, plan.duration_s))
                return dict(zip(plan.joints, q, strict=True))

            duration_s = plan.duration_s
        else:
            traj_joints = list(action.joints)
            points = list(action.points)
            if not points or points[0].time_s > 0.0:
                start_vec = [state.positions[j] for j in traj_joints]
                points.insert(0, TrajectoryPoint(time_s=0.0, positions=start_vec, velocities=[0.0] * len(traj_joints)))
            duration_s = points[-1].time_s

            def evaluate(elapsed_s: float) -> dict[str, float]:
                q, _v = sample_trajectory(points, min(elapsed_s, duration_s))
                return dict(zip(traj_joints, q, strict=True))

        with self._lock:
            self._latest = state
            self._last_error = None
            if not self._hold or self._phase == "idle":
                self._hold = {
                    j: _clamp(state.positions[j], *self._bounds[j])
                    for j in self._bounds
                    if j in state.positions
                }
            self._motions[side] = _ArmMotion(activity_id, now, duration_s, evaluate)
            if self._phase in ("idle", "blending_out"):
                self._phase = "blending_in"
                self._blend_start_s = now
                self._blend_start_weight = self._weight
                self._phase_changed.notify_all()

    def finish_motion(self, side: Side, activity_id: str) -> None:
        """Mark an arm goal finished while retaining its final target hold."""
        with self._lock:
            motion = self._motions[side]
            if motion is not None and motion.activity_id == activity_id:
                self._motions[side] = None

    def stop(self, side: Side) -> None:
        """Freeze this arm at its measured pose; blend weight 1 -> 0 once no arm goal remains."""
        state = self._bus.read()
        now = self._clock()
        with self._lock:
            self._latest = state
            self._motions[side] = None
            if state.valid:
                for j in self._side_joints[side]:
                    if j in state.positions:
                        self._hold[j] = _clamp(state.positions[j], *self._bounds[j])
            if self._motions["left"] is None and self._motions["right"] is None:
                self._begin_blend_out_locked(now)

    def release(self) -> None:
        """Freeze both arms at measured poses and begin blending weight 1 -> 0 back to Unitree."""
        state = self._bus.read()
        now = self._clock()
        with self._lock:
            self._latest = state
            self._motions["left"] = None
            self._motions["right"] = None
            if state.valid:
                for j, (lo, hi) in self._bounds.items():
                    if j in state.positions:
                        self._hold[j] = _clamp(state.positions[j], lo, hi)
            self._begin_blend_out_locked(now)

    def _begin_blend_out_locked(self, now: float) -> None:
        if self._phase == "idle":
            self._phase_changed.notify_all()
            return
        if self._phase != "blending_out":
            self._phase = "blending_out"
            self._blend_start_s = now
            self._blend_start_weight = self._weight
            self._phase_changed.notify_all()

    def step_once(self, now: float | None = None) -> tuple[ArmState, str | None]:
        """Read latest state from bus and, when not idle, publish one rt/arm_sdk frame outside the lock."""
        state = self._bus.read()
        t = self._clock() if now is None else now
        cfg = self._defn.unitree.arms
        target_to_send: ArmTarget | None = None

        with self._lock:
            self._latest = state
            if self._phase != "idle":
                for side in ("left", "right"):
                    motion = self._motions[side]
                    if motion is not None:
                        elapsed = max(0.0, t - motion.started_s)
                        evaluated = motion.evaluate(elapsed)
                        for j, q in evaluated.items():
                            lo, hi = self._bounds[j]
                            self._hold[j] = _clamp(q, lo, hi)
                        if elapsed >= motion.duration_s:
                            self._motions[side] = None

                if self._phase == "blending_in":
                    frac = min(1.0, max(0.0, (t - self._blend_start_s) / cfg.blend_s))
                    self._weight = self._blend_start_weight + (1.0 - self._blend_start_weight) * frac
                    if frac >= 1.0:
                        self._weight = 1.0
                        self._phase = "active"
                        self._phase_changed.notify_all()
                elif self._phase == "blending_out":
                    frac = min(1.0, max(0.0, (t - self._blend_start_s) / cfg.blend_s))
                    self._weight = max(0.0, self._blend_start_weight * (1.0 - frac))
                    if frac >= 1.0 or self._weight <= 1e-6:
                        self._weight = 0.0
                        self._phase = "idle"
                        self._phase_changed.notify_all()

                target_to_send = ArmTarget(
                    positions=dict(self._hold),
                    kp=cfg.kp,
                    kd=cfg.kd,
                    weight=self._weight,
                )

        if target_to_send is not None:
            try:
                self._bus.write(target_to_send)
            except Exception as error:
                with self._lock:
                    self._last_error = str(error)
                return state, str(error)

        with self._lock:
            return state, self._last_error

    def _loop(self) -> None:
        period_s = 1.0 / self._defn.unitree.arms.rate_hz
        while not self._stop_event.is_set():
            started = self._clock()
            self.step_once(started)
            remaining = period_s - (self._clock() - started)
            self._stop_event.wait(timeout=max(0.001, remaining))

    def close(self) -> None:
        try:
            if self._phase != "idle":
                self.release()
                if self._threaded and self._thread is not None and self._thread.is_alive():
                    self.wait_phase("idle", self._defn.unitree.arms.blend_s + 0.5)
                else:
                    # Deterministic single-threaded release: step blend_out to weight=0.0.
                    t0 = self._clock()
                    steps = max(2, math.ceil(self._defn.unitree.arms.blend_s * self._defn.unitree.arms.rate_hz))
                    for i in range(1, steps + 1):
                        self.step_once(t0 + self._defn.unitree.arms.blend_s * (i / steps))
        finally:
            self._stop_event.set()
            if self._thread is not None:
                self._thread.join(timeout=2.0)
                self._thread = None


class HandController:
    """Manages left_hand and right_hand Dex3-1 postures with max_torque_nm position clipping."""

    def __init__(self, bus: HandBus, defn: G1Definition) -> None:
        self._bus = bus
        self._defn = defn
        self._targets: dict[Side, dict[str, float] | None] = {"left": None, "right": None}
        self._bounds: dict[Side, dict[str, tuple[float, float]]] = {}
        self._postures: dict[Side, dict[str, dict[str, float]]] = {}
        for side in ("left", "right"):
            hand = defn.body.hands[side]
            assert hand.lower is not None and hand.upper is not None
            self._bounds[side] = {
                name: (lo, hi) for name, lo, hi in zip(hand.joints, hand.lower, hand.upper, strict=True)
            }
            self._postures[side] = {
                posture: dict(zip(hand.joints, angles, strict=True))
                for posture, angles in hand.postures.items()
            }
        self._latest: dict[Side, HandState] = {
            "left": bus.read("left"),
            "right": bus.read("right"),
        }

    def start_posture(self, side: Side, action: HandPostureGoal) -> None:
        if action.posture not in self._postures[side]:
            raise ValueError(f"unknown posture {action.posture!r} for {side}_hand")
        self._targets[side] = dict(self._postures[side][action.posture])

    def stop(self, side: Side) -> None:
        state = self._bus.read(side)
        self._latest[side] = state
        if state.valid and self._targets[side] is not None:
            self._targets[side] = {
                j: _clamp(state.positions[j], *self._bounds[side][j])
                for j in self._bounds[side]
                if j in state.positions
            }

    def holding(self, side: Side) -> dict[str, float]:
        source = self._targets[side] if self._targets[side] is not None else self._latest[side].positions
        return {j: source[j] for j in self._bounds[side] if j in source}

    def step_side(self, side: Side) -> tuple[HandState, str | None]:
        """Read measured finger state and, if commanded, send torque-clipped target positions."""
        state = self._bus.read(side)
        self._latest[side] = state
        desired = self._targets[side]
        if desired is None or not state.valid:
            return state, None
        cfg = self._defn.unitree.hands
        max_delta = cfg.max_torque_nm / cfg.kp
        clipped: dict[str, float] = {}
        for j, (lo, hi) in self._bounds[side].items():
            meas = state.positions[j]
            goal = _clamp(desired[j], lo, hi)
            clipped[j] = _clamp(goal, meas - max_delta, meas + max_delta)
        try:
            self._bus.write(side, HandTarget(positions=clipped, kp=cfg.kp, kd=cfg.kd))
        except Exception as error:
            return state, str(error)
        return state, None


class SdkArmBus:
    """ArmBus backed by UnitreeSDK's CycloneDDS subprocess pipe (rt/lowstate + rt/arm_sdk)."""

    def __init__(self, sdk_client: object, defn: G1Definition) -> None:
        self._sdk = sdk_client
        self._defn = defn
        self._joint_to_motor: dict[str, int] = {}
        for side in ("left", "right"):
            for joint, idx in zip(defn.body.arms[side].joints, defn.arm_motors(side), strict=True):
                self._joint_to_motor[joint] = idx
        self._weight_slot = defn.unitree.motors.arm_weight_slot

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def read(self) -> ArmState:
        raw = self._sdk.request(("arm_read",))
        received_s = float(raw["received_s"])
        valid = raw["error"] is None and raw["q"] is not None and raw["dq"] is not None
        if not valid:
            return ArmState(received_s=received_s, positions={}, velocities={}, valid=False, error=raw["error"])
        q, dq = raw["q"], raw["dq"]
        return ArmState(
            received_s=received_s,
            positions={j: float(q[idx]) for j, idx in self._joint_to_motor.items()},
            velocities={j: float(dq[idx]) for j, idx in self._joint_to_motor.items()},
            valid=True,
        )

    def write(self, target: ArmTarget) -> None:
        motors = {self._joint_to_motor[j]: q for j, q in target.positions.items() if j in self._joint_to_motor}
        self._sdk.request(("arm_write", motors, target.kp, target.kd, target.weight, self._weight_slot))

    def close(self) -> None:
        # Subprocess pipe ownership stays with UnitreeSDK.
        return None


class SdkHandBus:
    """HandBus backed by UnitreeSDK's CycloneDDS subprocess pipe (rt/dex3/{side}/{state,cmd})."""

    def __init__(self, sdk_client: object, defn: G1Definition) -> None:
        self._sdk = sdk_client
        self._side_map: dict[Side, list[tuple[str, int]]] = {
            side: list(zip(defn.body.hands[side].joints, defn.hand_motors(side), strict=True))
            for side in ("left", "right")
        }

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def read(self, side: Side) -> HandState:
        raw = self._sdk.request(("hand_read", side))
        received_s = float(raw["received_s"])
        valid = raw["error"] is None and raw["q"] is not None and raw["dq"] is not None
        if not valid:
            return HandState(received_s=received_s, positions={}, velocities={}, valid=False, error=raw["error"])
        q, dq = raw["q"], raw["dq"]
        return HandState(
            received_s=received_s,
            positions={j: float(q[idx]) for j, idx in self._side_map[side]},
            velocities={j: float(dq[idx]) for j, idx in self._side_map[side]},
            valid=True,
        )

    def write(self, side: Side, target: HandTarget) -> None:
        motors = {idx: target.positions[j] for j, idx in self._side_map[side] if j in target.positions}
        self._sdk.request(("hand_write", side, motors, target.kp, target.kd))

    def close(self) -> None:
        return None
