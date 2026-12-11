"""Homunculus base walking, arms (rt/arm_sdk), and Dex3-1 hands on a Unitree G1 EDU."""

from __future__ import annotations

import math
import multiprocessing
import socket
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Literal
from uuid import uuid4

from homunculus.models import (
    BackendInfo,
    BaseVelocityGoal,
    BaseVelocityLimits,
    BaseVelocityTarget,
    ClockInfo,
    Contract,
    FrameTransform,
    HandPostureGoal,
    JointTrajectoryGoal,
    ProfileBinding,
    RobotError,
    Sample,
    SensorInfo,
)
from homunculus.profiles import ActivityStatus
from homunculus.runtime import Backend, BackendFacts, Feedback, Frame, ResourceSpec, StartupError
from homunculus.smooth import JointSmoothGoal

from . import definition, sdk
from .head_camera import HeadCamera
from .upper_body import ArmBus, ArmController, HandBus, HandController, SdkArmBus, SdkHandBus, Side

CONTROLLER = "Unitree onboard locomotion"
ARM_CONTROLLER = "Unitree rt/arm_sdk (50 Hz blend overlay)"
HAND_CONTROLLER = "Unitree Dex3-1 torque-clipped posture"
DEFINITION = definition.load()
LIMITS = DEFINITION.base_limits()
ZERO = (0.0, 0.0, 0.0)


@dataclass
class _ActiveBase:
    """One active base command (either a finite timed goal or a streaming setpoint / closed-loop move)."""

    activity_id: str
    mode: Literal["goal", "stream"]
    velocity: tuple[float, float, float]
    deadline_s: float | None = None


@dataclass
class _JointStillness:
    """Standstill detector for an arm or hand joint group."""

    settle_velocity: float
    settle_time_s: float
    still_since: float | None = None
    stopped: bool = False

    def update(self, stamp_s: float, velocities: dict[str, float], valid: bool) -> bool:
        if not valid or not velocities:
            self.still_since = None
            self.stopped = False
            return False
        still = max((abs(v) for v in velocities.values()), default=0.0) <= self.settle_velocity
        self.still_since = (self.still_since if self.still_since is not None else stamp_s) if still else None
        self.stopped = self.still_since is not None and (stamp_s - self.still_since) >= self.settle_time_s
        return self.stopped


class UnitreeSDK:
    """Use the existing SDK interpreter and its native Cyclone DDS libraries."""

    def __init__(self, python: str, interface: str):
        self.pipe, child = multiprocessing.Pipe()
        self._lock = threading.Lock()
        self.process: subprocess.Popen[bytes] | None = None
        self.capabilities: dict[str, object] = {"arms": False, "hands": []}
        try:
            with child:
                self.process = subprocess.Popen(
                    [python, sdk.__file__, str(child.fileno()), interface], pass_fds=(child.fileno(),)
                )
            caps = self._reply(12.0)
            if isinstance(caps, dict):
                self.capabilities = caps
        except Exception as exc:
            self.close()
            raise StartupError(f"G1 SDK startup with {python} on {interface}: {exc}") from exc

    def __enter__(self) -> UnitreeSDK:
        return self

    def __exit__(self, *_: object) -> None:
        self.close()

    def _reply(self, timeout: float):
        if not self.pipe.poll(timeout):
            self.close()  # A late response must never be mistaken for the next command's acknowledgement.
            raise TimeoutError("no reply from the onboard G1 SDK process")
        ok, value = self.pipe.recv()
        if not ok:
            raise RuntimeError(value)
        return value

    def request(self, command=None):
        with self._lock:
            self.pipe.send(command)
            return self._reply(1.0)

    def close(self):
        self.pipe.close()  # EOF lets the child send zero if it still owns a velocity command.
        if self.process is not None:
            try:
                self.process.wait(timeout=1.0)
            except subprocess.TimeoutExpired:
                self.process.kill()
                self.process.wait()


class G1Real(Backend):
    def __init__(
        self,
        unitree: UnitreeSDK,
        head: HeadCamera,
        *,
        arm_bus: ArmBus | None = None,
        hand_bus: HandBus | None = None,
        defn: definition.G1Definition = DEFINITION,
        threaded_arms: bool = True,
        clock: Callable[[], float] | None = None,
    ):
        self.head = head
        self.sdk = unitree
        self._defn = defn
        self._limits = defn.base_limits()
        self._clock = clock
        self._threaded_arms = threaded_arms
        self._stack = ExitStack()
        self._stack.callback(self.head.close)
        self._stack.callback(self.sdk.close)

        self._arms: ArmController | None = None
        if arm_bus is not None:
            self._stack.callback(arm_bus.close)
            self._arms = self._stack.enter_context(
                ArmController(arm_bus, defn, clock=self._now, threaded=threaded_arms)
            )
        self._hands: HandController | None = None
        if hand_bus is not None:
            self._stack.callback(hand_bus.close)
            self._hands = HandController(hand_bus, defn)

        self.epoch = uuid4().hex
        self._active: _ActiveBase | None = None
        self._arm_activities: dict[Side, str | None] = {"left": None, "right": None}
        self._hand_activities: dict[Side, str | None] = {"left": None, "right": None}
        self._arm_still: dict[Side, _JointStillness] = {
            side: _JointStillness(
                defn.arm_smooth_limits(side).settle_velocity,
                defn.arm_smooth_limits(side).settle_time_s,
            )
            for side in ("left", "right")
        }
        self._hand_still: dict[Side, _JointStillness] = {
            side: _JointStillness(0.15, defn.hand_posture_limits(side).settle_time_s) for side in ("left", "right")
        }
        self.pulse_end: float | None = None
        self.last_pose: tuple[float, tuple[float, float, float]] | None = None
        self.still_since: float | None = None
        self.stopped = False
        self.last_zero = 0.0
        self.fsm_id: int | None = None

    def _now(self) -> float:
        return self._clock() if self._clock is not None else time.monotonic()

    def describe(self) -> BackendFacts:
        notes = [
            f"walking: requires Unitree FSM in {sorted(sdk.WALK_MODES)} (bring up with handset: 0 -> 1 -> 4 -> walk)",
            (
                "head camera: D435i nominal 47.6 deg downward pitch (no motorized neck on 29-DOF G1 EDU); "
                "sees floor ~0.55 m to 2.5 m ahead"
            ),
        ]
        sensors = [
            SensorInfo(
                id="base",
                kind="base_state",
                provenance="estimated",
                description=f"Unitree odometry from {sdk.ODOM_TOPIC}, heading in radians",
            ),
            self.head.info(),
        ]
        resources = [ResourceSpec("base", "mobile_base", [], CONTROLLER)]
        bindings = [
            ProfileBinding(
                profile=self._limits.profile,
                target="base",
                role="mobile_base",
                resources=["base"],
                modes=["goal", "stream"],
                controller=CONTROLLER,
                assistance="Unitree balances and walks. Homunculus checks measured travel.",
                stop_deadline_wall_s=3.0,
                limits=self._limits,
            )
        ]
        upper_resources: list[str] = []

        if self._arms is not None:
            notes.append(
                f"arms: active via {self._defn.unitree.topics.arm_command} "
                f"(blend {self._defn.unitree.arms.blend_s:g} s; standing in walk mode only)"
            )
            for side in ("left", "right"):
                rid = f"{side}_arm"
                upper_resources.append(rid)
                joints = list(self._defn.body.arms[side].joints)
                sensors.append(
                    SensorInfo(
                        id=rid,
                        kind="joint_state",
                        provenance="sensed",
                        description=(
                            f"G1 {side} 7-DOF arm angles/velocities from {self._defn.unitree.topics.body_state}"
                        ),
                    )
                )
                resources.append(ResourceSpec(rid, rid, joints, ARM_CONTROLLER))
                bindings.append(
                    ProfileBinding(
                        profile="joints.smooth/1",
                        target=rid,
                        role=rid,
                        resources=[rid],
                        modes=["goal"],
                        controller=ARM_CONTROLLER,
                        assistance="50 Hz rt/arm_sdk overlay with smooth hand-over; Unitree keeps balancing.",
                        stop_deadline_wall_s=3.0,
                        limits=self._defn.arm_smooth_limits(side),
                    )
                )
                bindings.append(
                    ProfileBinding(
                        profile="joints.trajectory/1",
                        target=rid,
                        role=rid,
                        resources=[rid],
                        modes=["goal"],
                        controller=ARM_CONTROLLER,
                        assistance="50 Hz rt/arm_sdk overlay with smooth hand-over; Unitree keeps balancing.",
                        stop_deadline_wall_s=3.0,
                        limits=self._defn.arm_trajectory_limits(side),
                    )
                )
        else:
            notes.append("arms: unavailable (rt/lowstate not active or arm bus not attached)")

        if self._hands is not None:
            notes.append(
                f"hands: Dex3-1 active with max_torque_nm={self._defn.unitree.hands.max_torque_nm:g} position cap"
            )
            for side in ("left", "right"):
                rid = f"{side}_hand"
                upper_resources.append(rid)
                joints = list(self._defn.body.hands[side].joints)
                sensors.append(
                    SensorInfo(
                        id=rid,
                        kind="joint_state",
                        provenance="sensed",
                        description=f"Dex3-1 {side} hand joints from "
                        f"{self._defn.unitree.topics.hand_state.format(side=side)}",
                    )
                )
                resources.append(ResourceSpec(rid, rid, joints, HAND_CONTROLLER))
                bindings.append(
                    ProfileBinding(
                        profile="hand.posture/1",
                        target=rid,
                        role=rid,
                        resources=[rid],
                        modes=["goal"],
                        controller=HAND_CONTROLLER,
                        assistance="Torque-clipped Dex3-1 finger posture targets.",
                        stop_deadline_wall_s=2.0,
                        limits=self._defn.hand_posture_limits(side),
                    )
                )
        else:
            notes.append("hands: unavailable (rt/dex3 state topics not active or hand bus not attached)")

        concurrent = [upper_resources] if len(upper_resources) > 1 else []
        return BackendFacts(
            info=BackendInfo(
                kind="g1_real",
                physics="real",
                notice="Locomotion and upper-body control on a physical Unitree G1 EDU.",
                notes=notes,
            ),
            world_id=None,
            mode="hardware",
            clock_mode="realtime",
            clocks=[
                ClockInfo(id="g1_odom", epoch=self.epoch, description="Onboard monotonic measurement receipt time")
            ],
            frames=["world", "base_heading"],
            sensors=sensors,
            revisions={},
            resources=resources,
            bindings=bindings,
            concurrent=concurrent,
            management=[],
            period_s=0.05,
        )

    def _pulse(self, velocity: tuple[float, float, float], now: float, deadline_s: float | None) -> None:
        end = now + sdk.PULSE_S if deadline_s is None else min(deadline_s, now + sdk.PULSE_S)
        self.pulse_end = end
        self.sdk.request((velocity, end))

    def apply(self, activity_id: str, contract: Contract):
        action = contract.action
        if isinstance(action, BaseVelocityGoal):
            if self.fsm_id not in sdk.WALK_MODES:
                raise RuntimeError(
                    f"Unitree FSM {self.fsm_id} is outside the supported walking modes {sdk.WALK_MODES}"
                )
            if not self.stopped:
                raise RuntimeError("G1 odometry has not measured an upright, stationary base")
            now = self._now()
            velocity = (action.forward_m_s, action.left_m_s, action.yaw_rate_rad_s)
            deadline = now + action.duration_s
            self._active = _ActiveBase(activity_id, "goal", velocity, deadline)
            self.stopped = False
            self.still_since = None
            self._pulse(velocity, now, deadline)
            return
        if isinstance(action, (JointSmoothGoal, JointTrajectoryGoal)) and self._arms is not None:
            side: Side = "left" if action.target == "left_arm" else "right"
            self._arms.start_goal(
                side, activity_id, action, base_stopped=self.stopped, fsm_id=self.fsm_id
            )
            self._arm_activities[side] = activity_id
            return
        if isinstance(action, HandPostureGoal) and self._hands is not None:
            side = "left" if action.target == "left_hand" else "right"
            self._hands.start_posture(side, action)
            self._hand_activities[side] = activity_id
            return
        raise ValueError(f"g1_real cannot execute {action.profile} on {action.target!r}")

    def track(
        self,
        activity_id: str,
        target: str,
        setpoint: BaseVelocityTarget,
        limits: BaseVelocityLimits,
    ) -> None:
        if target != "base":
            raise ValueError(f"g1_real has no stream target {target!r}")
        if self.fsm_id not in sdk.WALK_MODES:
            raise RuntimeError(f"Unitree FSM {self.fsm_id} is outside the supported walking modes {sdk.WALK_MODES}")
        now = self._now()
        velocity = (setpoint.forward_m_s, setpoint.left_m_s, setpoint.yaw_rate_rad_s)
        self._active = _ActiveBase(activity_id, "stream", velocity, None)
        if any(velocity):
            self.stopped = False
            self.still_since = None
            self._pulse(velocity, now, None)
        elif self.pulse_end is not None:
            self._zero()

    def _zero(self) -> None:
        if self.pulse_end is not None:
            self.sdk.request((ZERO, 0.0))
            self.pulse_end = None
        self.last_zero = self._now()
        self.still_since = None
        self.stopped = False

    def stop(self, resources: Sequence[str]):
        if "base" in resources:
            self._active = None  # Never renew a cancelled command, including after a failed zero acknowledgement.
            self._zero()
        if self._arms is not None:
            for side in ("left", "right"):
                if f"{side}_arm" in resources:
                    self._arm_activities[side] = None
                    self._arms.stop(side)
        if self._hands is not None:
            for side in ("left", "right"):
                if f"{side}_hand" in resources:
                    self._hand_activities[side] = None
                    self._hands.stop(side)

    def _measure_stop(self, stamp, pose, speed, upright):
        still = False
        if upright and self.last_pose is not None:
            prior, (x, y, yaw) = self.last_pose
            dt = stamp - prior
            if dt == 0:
                return  # Same device reading. It cannot add evidence of standstill.
            turn = math.remainder(pose[2] - yaw, 2 * math.pi)
            still = (
                0 < dt <= sdk.FRESH_S
                and prior >= self.last_zero
                and self.pulse_end is None
                and max(speed[0], math.dist((x, y), pose[:2]) / dt) < self._limits.stop_speed_m_s
                and max(abs(speed[1]), abs(turn) / dt) < self._limits.stop_yaw_rate_rad_s
            )
        self.last_pose = (stamp, pose) if upright else None
        self.still_since = (self.still_since or stamp) if still else None
        self.stopped = self.still_since is not None and stamp - self.still_since >= self._limits.settle_time_s

    def _step_active(self, active: _ActiveBase, now: float, fsm_id: int | None, upright: bool) -> ActivityStatus:
        if fsm_id not in sdk.WALK_MODES:
            if self.pulse_end is not None:
                self._zero()
            err = "mode_lost" if active.mode == "stream" else "locomotion_error"
            return ActivityStatus(
                "failed",
                error=err,
                detail=f"Unitree FSM {fsm_id} left supported walking modes {sorted(sdk.WALK_MODES)}",
            )
        if not upright:
            if self.pulse_end is not None:
                self._zero()
            err = "not_upright" if active.mode == "stream" else "locomotion_error"
            return ActivityStatus(
                "failed",
                error=err,
                detail=f"G1 walking feedback lost or unsuitable: FSM {fsm_id}, upright={upright}",
            )
        if active.mode == "goal":
            assert active.deadline_s is not None
            if self.pulse_end is not None and self.pulse_end < active.deadline_s and now >= self.pulse_end:
                return ActivityStatus(
                    "failed", error="locomotion_error", detail="Unitree velocity pulse expired between control ticks"
                )
            if now >= active.deadline_s:
                if self.pulse_end is not None:
                    self._zero()
                return ActivityStatus("finishing")
            if self.pulse_end is not None and self.pulse_end < active.deadline_s and self.pulse_end - now <= 0.15:
                self._pulse(active.velocity, now, active.deadline_s)
            return ActivityStatus("executing")
        if self.pulse_end is not None and now >= self.pulse_end:
            return ActivityStatus(
                "failed", error="locomotion_error", detail="Unitree velocity pulse expired between control ticks"
            )
        if any(active.velocity) and self.pulse_end is not None and self.pulse_end - now <= 0.15:
            self._pulse(active.velocity, now, None)
        return ActivityStatus("executing")

    def advance(self) -> Feedback:
        data = self.sdk.request()
        now = self._now()
        stamp, pose, speed = data["received_s"], data["pose"], data["speed"]
        valid = not data["error"] and 0 <= now - stamp <= sdk.FRESH_S
        upright = valid and max(map(abs, data["tilt"])) <= 0.45
        self.fsm_id = data["fsm_id"]
        mode_ready = self.fsm_id in sdk.WALK_MODES
        self._measure_stop(stamp, pose, speed, upright)
        base_values: dict[str, object] = {
            "positions": dict(zip(("x_m", "y_m", "yaw_rad"), pose, strict=True)) if pose else {},
            "velocities": dict(zip(("linear_speed_m_s", "yaw_rate_rad_s"), speed, strict=True)) if speed else {},
            "roll_pitch_rad": data["tilt"],
            "fsm_id": data["fsm_id"],
            "fsm_error": data["fsm_error"],
            "mode_ready": mode_ready,
            "upright": upright,
            "settled": self.stopped,
            "odometry_error": data["error"],
            "age_s": now - stamp,
        }
        if not mode_ready:
            base_values["ready_hint"] = (
                f"Unitree FSM {self.fsm_id} is not a walking mode "
                f"(expected {sorted(sdk.WALK_MODES)}; press R1+X on the Unitree remote)"
            )
        samples: dict[str, Sample] = {
            "base": Sample(
                source=sdk.ODOM_TOPIC,
                provenance="estimated",
                clock_id="g1_odom",
                clock_epoch=self.epoch,
                capture_time_ns=str(round(stamp * 1e9)),
                valid=valid,
                values=base_values,
            )
        }
        activities: dict[str, ActivityStatus] = {}
        stopped: dict[str, bool] = {"base": self.stopped}
        holding: dict[str, dict[str, float]] = {
            "base": dict.fromkeys(("forward_m_s", "left_m_s", "yaw_rate_rad_s"), 0.0)
        }

        if self._active is not None:
            active = self._active
            try:
                status = self._step_active(active, now, data["fsm_id"], upright)
            except Exception as exc:
                status = ActivityStatus("failed", error="locomotion_error", detail=str(exc))
            activities[active.activity_id] = status
            if status.phase == "failed" or (status.phase == "finishing" and self.stopped):
                self._active = None

        if self._arms is not None:
            if self._threaded_arms:
                arm_state, arm_err = self._arms.latest, None
            else:
                arm_state, arm_err = self._arms.step_once(now)
            arm_now = self._now()
            arm_valid = arm_state.valid and 0 <= arm_now - arm_state.received_s <= sdk.FRESH_S
            for side in ("left", "right"):
                rid = f"{side}_arm"
                joints = self._defn.body.arms[side].joints
                pos = {j: arm_state.positions[j] for j in joints} if arm_valid else {}
                vel = {j: arm_state.velocities.get(j, 0.0) for j in joints} if arm_valid else {}
                is_stopped = self._arm_still[side].update(arm_state.received_s, vel, arm_valid)
                stopped[rid] = is_stopped
                holding[rid] = self._arms.holding(side)
                samples[rid] = Sample(
                    source=self._defn.unitree.topics.body_state,
                    provenance="sensed",
                    clock_id="g1_odom",
                    clock_epoch=self.epoch,
                    capture_time_ns=str(round(arm_state.received_s * 1e9)),
                    valid=arm_valid,
                    values={
                        "positions": pos,
                        "velocities": vel,
                        "arm_sdk_weight": self._arms.weight,
                        "arm_sdk_phase": self._arms.phase,
                    },
                )
                act_id = self._arm_activities[side]
                if act_id is not None:
                    if arm_err is not None:
                        activities[act_id] = ActivityStatus("failed", error="arm_sdk_error", detail=arm_err)
                        self._arm_activities[side] = None
                    elif not arm_valid:
                        activities[act_id] = ActivityStatus(
                            "failed", error="feedback_lost", detail=arm_state.error or "stale rt/lowstate"
                        )
                        self._arm_activities[side] = None
                    elif self._arms.has_active_motion(side):
                        activities[act_id] = ActivityStatus("executing")
                    else:
                        activities[act_id] = ActivityStatus("finishing")

        if self._hands is not None:
            for side in ("left", "right"):
                rid = f"{side}_hand"
                h_state, h_err = self._hands.step_side(side)
                h_now = self._now()
                h_valid = h_state.valid and 0 <= h_now - h_state.received_s <= sdk.FRESH_S
                joints = self._defn.body.hands[side].joints
                pos = {j: h_state.positions[j] for j in joints} if h_valid else {}
                vel = {j: h_state.velocities.get(j, 0.0) for j in joints} if h_valid else {}
                is_stopped = self._hand_still[side].update(h_state.received_s, vel, h_valid)
                stopped[rid] = is_stopped
                holding[rid] = self._hands.holding(side)
                samples[rid] = Sample(
                    source=self._defn.unitree.topics.hand_state.format(side=side),
                    provenance="sensed",
                    clock_id="g1_odom",
                    clock_epoch=self.epoch,
                    capture_time_ns=str(round(h_state.received_s * 1e9)),
                    valid=h_valid,
                    values={"positions": pos, "velocities": vel},
                )
                act_id = self._hand_activities[side]
                if act_id is not None:
                    if h_err is not None:
                        activities[act_id] = ActivityStatus("failed", error="hand_error", detail=h_err)
                        self._hand_activities[side] = None
                    elif not h_valid:
                        activities[act_id] = ActivityStatus(
                            "failed", error="feedback_lost", detail=h_state.error or "stale Dex3 state"
                        )
                        self._hand_activities[side] = None
                    else:
                        activities[act_id] = ActivityStatus("finishing")

        transforms: list[FrameTransform] = []
        if valid and pose is not None:
            x, y, yaw = pose
            transforms.append(
                FrameTransform(
                    parent="world",
                    child="base_heading",
                    position_m=[float(x), float(y), 0.0],
                    orientation_xyzw=[0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)],
                    calibration="nominal",
                )
            )
        return Feedback(
            execution_time_s=stamp,
            samples=samples,
            transforms=transforms,
            activities=activities,
            stopped=stopped,
            holding=holding,
        )

    def capture(self, sensor: str) -> list[Frame]:
        if sensor != "head":
            raise RobotError("unsupported_sensor", f"no camera named {sensor!r}")
        return self.head.capture(self.epoch)

    def close(self) -> None:
        self._stack.close()


def robots(
    *,
    interface: str = "enP8p1s0",
    sdk_python: str = "/home/unitree/miniconda3/envs/tv/bin/python",
    cameras: str | None = None,
    prefer_direct_depth: bool = False,
) -> dict[str, Backend]:
    try:
        socket.if_nametoindex(interface)
    except OSError as exc:
        raise StartupError(f"no onboard network interface named {interface!r}; check ip -br address") from exc
    python = str(Path(sdk_python).expanduser())
    with ExitStack() as stack:
        unitree = stack.enter_context(UnitreeSDK(python, interface))
        head = stack.enter_context(HeadCamera(python, cameras_path=cameras, prefer_direct_depth=prefer_direct_depth))
        arm_bus = SdkArmBus(unitree, DEFINITION) if unitree.capabilities.get("arms") else None
        hands_live = set(unitree.capabilities.get("hands") or ())
        hand_bus = SdkHandBus(unitree, DEFINITION) if hands_live >= {"left", "right"} else None
        robot = G1Real(unitree, head, arm_bus=arm_bus, hand_bus=hand_bus)
        stack.pop_all()
        return {"g1-edu": robot}
