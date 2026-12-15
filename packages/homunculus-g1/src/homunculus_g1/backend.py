"""Unitree G1 EDU `homunculus` Backend + StudioHost plugin.

Exposes the full 43-DOF Unitree G1 EDU (12 leg + 3 waist + 14 dual-arm + 14 dual Dex3-1 fingers)
with its singular built-in Intel RealSense D435i `head` RGB-D camera and pretrained 50 Hz
GR00T-WholeBodyControl bipedal locomotion.
"""

from __future__ import annotations

import base64
import json
import math
import secrets
import struct
import threading
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from io import BytesIO
from pathlib import Path
from typing import Any, Literal

import mujoco
import numpy as np
from PIL import Image

from homunculus.cameras import (
    LENS_PRESETS,
    CameraRig,
    CameraSpec,
    ResolvedCamera,
    camera_resolution_for_model,
    check_point_visibility,
    extract_cameras_from_model,
    load_camera_rig,
    mujoco_camera_world_optical_pose,
    read_mujoco_intrinsics,
    resolve_camera,
    update_live_camera,
)
from homunculus.kinematics import compose_tf, mat3_to_xyzw, quat_inv
from homunculus.models import (
    BackendInfo,
    BaseVelocityGoal,
    BaseVelocityLimits,
    BaseVelocityTarget,
    CameraImage,
    ClockInfo,
    FrameTransform,
    HandPostureGoal,
    HandPostureLimits,
    JointLimit,
    OperationSpec,
    Pose,
    ProfileBinding,
    RobotError,
    Sample,
    SensorInfo,
    ToolPoseGoal,
    ToolPoseLimits,
)
from homunculus.profiles import ActivityStatus, PoseJudge, PostureJudge, VelocityJudge
from homunculus.runtime import (
    Backend,
    BackendFacts,
    Clock,
    Feedback,
    Frame,
    GoalCommand,
    ResourceSpec,
    StartupError,
    SystemClock,
)
from homunculus.smooth import JointSmoothGoal, JointSmoothLimits, SmoothJudge
from homunculus.studio_host import STUDIO_CAMERA_SLOT_PREFIX, ManualClock, PreviewResult, TaskHooks

from .controller import (
    HAND_JOINTS,
    HAND_POSTURES,
    POSTURE_OPENING,
    SIDES,
    G1Controller,
    finger_targets_for_opening,
)
from .locomotion import ARMS
from .scene_attach import STUDIO_CAMERA_SLOTS, build_g1_model, parse_spawn_option

PERIOD_S = 0.02  # 50 Hz control tick cadence matching GR00T-WBC
MAX_CATCH_UP_S = 0.10
VIDEO_FPS = 15.0
JPEG_QUALITY = 90
SNAPSHOT_MAGIC = b"HG11"
SNAPSHOT_STATE_SPEC = int(mujoco.mjtState.mjSTATE_INTEGRATION)

SETTLE_S = 0.20
DEFAULT_ARM_STILL_M = 0.006
FINGER_SLEW_RAD_S = 1.8
FINGER_STILL_RAD_S = 0.08
BOTH_HANDS = "both_hands"

# Qualified GR00T-WBC velocity tracking envelope (averaged over one 0.75 s gait cycle).
BASE_TRACKING = {
    "transient_s": 1.0,
    "max_tracking_error_m_s": 0.05,
    "max_tracking_error_rad_s": 0.12,
    "max_tracking_error_ratio": 0.7,
    "max_tracking_error_duration_s": 0.75,
    "tracking_window_s": 0.75,
}

POSE_LIMITS_BASE = {
    "profile": "tool.pose.linear/1",
    "frames": ["world", "base_heading"],
    "workspace_min_m": [-50.0, -50.0, 0.05],
    "workspace_max_m": [50.0, 50.0, 2.20],
    "min_speed_m_s": 0.01,
    "max_speed_m_s": 0.25,
    "default_speed_m_s": 0.10,
    "max_rotation_rate_rad_s": 0.8,
    "path_tolerance_m": 0.06,
    "position_tolerance_m": 0.015,
    "max_position_tolerance_m": 0.06,
    "orientation_tolerance_rad": 0.10,
    "max_orientation_tolerance_rad": 0.35,
    "settle_time_s": SETTLE_S,
    "max_settle_wait_s": 3.0,
}

FOLLOW_NOTE = (
    "; while walking, both hand targets are carried rigidly with the measured pelvis pose so held objects "
    "stay fixed relative to the torso"
)


def _parse_bool_option(name: str, value: bool | str | None, *, default: bool = False) -> bool:
    if value is None:
        return default
    if isinstance(value, bool):
        return value
    cleaned = value.strip().lower()
    if cleaned in ("true", "1", "yes"):
        return True
    if cleaned in ("false", "0", "no"):
        return False
    raise StartupError(f"backend option {name}={value!r} must be 'true' or 'false'")


def _base_tf(x: float, y: float, yaw: float) -> tuple[list[float], list[float]]:
    return [x, y, 0.0], [0.0, 0.0, math.sin(0.5 * yaw), math.cos(0.5 * yaw)]


def _inv_tf(pos: Sequence[float], quat_xyzw: Sequence[float]) -> tuple[list[float], list[float]]:
    q_inv = quat_inv(quat_xyzw)
    neg_p = [-float(pos[0]), -float(pos[1]), -float(pos[2])]
    p_inv, _ = compose_tf([0.0, 0.0, 0.0], q_inv, neg_p, [0.0, 0.0, 0.0, 1.0])
    return p_inv, q_inv


def _make_base_carry(
    start_base: tuple[float, float, float],
    start_hands: dict[str, tuple[list[float], list[float]]],
) -> Callable[[tuple[float, float, float]], dict[str, tuple[list[float], list[float]]]]:
    """Build a rigid carrier mapping current pelvis `(x, y, yaw)` -> world pose of both hands."""
    b0_p, b0_q = _base_tf(*start_base)
    b0_inv_p, b0_inv_q = _inv_tf(b0_p, b0_q)
    rel = {
        side: compose_tf(b0_inv_p, b0_inv_q, h_pos, h_quat) for side, (h_pos, h_quat) in start_hands.items()
    }

    def carry(now_base: tuple[float, float, float]) -> dict[str, tuple[list[float], list[float]]]:
        bn_p, bn_q = _base_tf(*now_base)
        return {side: compose_tf(bn_p, bn_q, rp, rq) for side, (rp, rq) in rel.items()}

    return carry


def _make_dual_hand_carry(
    left0: tuple[list[float], list[float]],
    right0: tuple[list[float], list[float]],
) -> Callable[[Sequence[float], Sequence[float]], tuple[list[float], list[float]]]:
    """Build a rigid carrier mapping commanded left tool pose -> carried right tool pose."""
    l0_inv_p, l0_inv_q = _inv_tf(left0[0], left0[1])
    rel_p, rel_q = compose_tf(l0_inv_p, l0_inv_q, right0[0], right0[1])

    def carry(left_pos: Sequence[float], left_quat: Sequence[float]) -> tuple[list[float], list[float]]:
        return compose_tf(left_pos, left_quat, rel_p, rel_q)

    return carry


@dataclass
class _SimCamera:
    cam_id: int
    kind: Literal["camera", "spectator_camera"]
    spec: ResolvedCamera


@dataclass
class _BaseMotion:
    activity_id: str
    judge: VelocityJudge
    started: float
    is_stream: bool
    next_measure_s: float
    carry: Callable[[tuple[float, float, float]], dict[str, tuple[list[float], list[float]]]] | None = None
    status: ActivityStatus = field(default_factory=lambda: ActivityStatus("executing"))


@dataclass
class _ArmMotion:
    activity_id: str
    primary_side: str
    both_hands: bool
    judge: PoseJudge
    started: float
    carry_right: Callable[[Sequence[float], Sequence[float]], tuple[list[float], list[float]]] | None = None
    status: ActivityStatus = field(default_factory=lambda: ActivityStatus("executing"))


@dataclass
class _JointMotion:
    activity_id: str
    judge: SmoothJudge
    started: float
    indices: list[int]
    status: ActivityStatus = field(default_factory=lambda: ActivityStatus("executing"))


@dataclass
class _HandMotion:
    activity_id: str
    side: str
    judge: PostureJudge
    target_vec: np.ndarray
    target_opening: float
    status: ActivityStatus = field(default_factory=lambda: ActivityStatus("executing"))


def robots(
    scene: str | None = None,
    spawn: str | None = None,
    floor_z: str | None = None,
    hands_follow_base: bool | str = "false",
    arm_still_m: str = str(DEFAULT_ARM_STILL_M),
    cameras: str | None = None,
    clock_mode: Literal["realtime", "stepped"] = "realtime",
    authoring: bool | str = "false",
    robot_id: str | None = None,
    name: str | None = None,
    hooks: TaskHooks | None = None,
) -> dict[str, Backend]:
    """Entry point for `--backend g1` (Unitree G1 EDU with dual Dex3-1 hands & D435i head camera)."""
    if clock_mode not in ("realtime", "stepped"):
        raise StartupError(f"clock_mode must be 'realtime' or 'stepped', got {clock_mode!r}")
    follow = _parse_bool_option("hands_follow_base", hands_follow_base, default=False)
    enable_authoring = _parse_bool_option("authoring", authoring, default=False)
    try:
        still = float(arm_still_m)
    except ValueError:
        still = math.nan
    if not 0.0 < still < 0.10:
        raise StartupError(f"arm_still_m must be between 0 and 0.10 m, got {arm_still_m!r}")
    fz: float | None = None
    if floor_z is not None:
        try:
            fz = float(floor_z)
        except ValueError:
            fz = math.nan
        if not math.isfinite(fz):
            raise StartupError(f"floor_z must be finite, got {floor_z!r}")

    spawn_parsed = parse_spawn_option(spawn)
    scene_path = Path(scene).expanduser().resolve() if scene else None
    cameras_path = Path(cameras).expanduser().resolve() if cameras else None
    rid = robot_id or name or "g1"
    clock: Clock = ManualClock() if clock_mode == "stepped" else SystemClock()
    return {
        rid: G1Backend(
            clock,
            robot_id=rid,
            scene=scene_path,
            spawn=spawn_parsed,
            floor_z=fz,
            hands_follow_base=follow,
            arm_still_m=still,
            cameras=cameras_path,
            clock_mode=clock_mode,
            authoring=enable_authoring,
            hooks=hooks,
        )
    }


class G1Backend(Backend):
    """Whole-body MuJoCo backend for Unitree G1 EDU satisfying both `Backend` and `StudioHost`."""

    reports_goal_samples = True

    def __init__(
        self,
        clock: Clock,
        *,
        robot_id: str = "g1",
        scene: Path | None = None,
        spawn: tuple[float, float, float] | None = None,
        floor_z: float | None = None,
        hands_follow_base: bool = False,
        arm_still_m: float = DEFAULT_ARM_STILL_M,
        cameras: str | Path | CameraRig | None = None,
        clock_mode: Literal["realtime", "stepped"] = "realtime",
        authoring: bool = False,
        hooks: TaskHooks | None = None,
    ) -> None:
        self._clock = clock
        self._robot_id = robot_id
        self._clock_mode: Literal["realtime", "stepped"] = clock_mode
        self._authoring = authoring
        self._hooks = hooks
        self._follows = hands_follow_base
        self._arm_still_m = arm_still_m
        self._base_resources = ["base", "left_arm", "right_arm"] if hands_follow_base else ["base"]

        camera_overlay: CameraRig | None = None
        if isinstance(cameras, CameraRig):
            camera_overlay = cameras
        elif cameras is not None:
            camera_overlay, _ = load_camera_rig(Path(cameras))

        compiled = build_g1_model(
            scene=scene,
            spawn=spawn,
            floor_z=floor_z,
            camera_overlay=camera_overlay,
            authoring=authoring,
        )
        self._model = compiled.model
        self._data = mujoco.MjData(self._model)
        self._shown = mujoco.MjData(self._model)
        self._vis_data = mujoco.MjData(self._model)
        self._scene_sha256 = compiled.scene_sha256
        self._revisions = dict(compiled.revisions)
        scene_label = scene.name if scene is not None else "default studio room"
        self._notice = (
            f"MuJoCo simulation of Unitree G1 EDU (29-DOF + dual 7-DOF Dex3-1 hands, GR00T-WBC locomotion, "
            f"RealSense D435i head camera) in {scene_label}. Results are simulated physics, not a physical robot."
        )

        self._controller = G1Controller(self._model, self._data, spawn_xyz_yaw=compiled.spawn_xyz_yaw)
        self._stepping = threading.Lock()
        self._render_thread = ThreadPoolExecutor(max_workers=1, thread_name_prefix="g1-render")
        self._renderers: dict[tuple[int, int], mujoco.Renderer] = {}

        self._instance = secrets.token_hex(4)
        self._world = 0
        self._last: float | None = None
        self._behind = 0.0
        self._lag = 0.0

        # Active motion tracking per subsystem.
        self._base_motion: _BaseMotion | None = None
        self._base_fallback_carry: (
            Callable[[tuple[float, float, float]], dict[str, tuple[list[float], list[float]]]] | None
        ) = None
        self._arm_motions: dict[str, _ArmMotion | _JointMotion | None] = {"left": None, "right": None}
        self._hand_motions: dict[str, _HandMotion | None] = {"left": None, "right": None}

        # Standstill timers.
        self._base_still_for = 0.0
        self._arm_still_for: dict[str, float] = {"left": 0.0, "right": 0.0}
        self._arm_prev_pos: dict[str, np.ndarray] = {"left": np.zeros(3), "right": np.zeros(3)}
        self._arm_check_accum: dict[str, float] = {"left": 0.0, "right": 0.0}
        self._hand_still_for: dict[str, float] = {"left": 0.0, "right": 0.0}

        # Cache site & body ids for fast per-step reads.
        self._tool_site_ids = {s: int(self._model.site(f"{s}_tool").id) for s in SIDES}
        self._pelvis_id = int(self._model.body("pelvis").id)
        self._torso_id = int(self._model.body("torso_link").id)

        # Register active cameras and Studio dynamic camera slots.
        model = self._model
        all_named = [model.camera(i).name for i in range(model.ncam) if model.camera(i).name]
        self._free_studio_slots: list[int] = [
            int(model.camera(cname).id) for cname in all_named if cname.startswith(STUDIO_CAMERA_SLOT_PREFIX)
        ]
        self._slot_cids: set[int] = set(self._free_studio_slots)
        named = [cname for cname in all_named if not cname.startswith(STUDIO_CAMERA_SLOT_PREFIX)]

        overlay_roles = (
            {cname: cspec.role for cname, cspec in camera_overlay.cameras.items() if cspec.enabled}
            if camera_overlay is not None
            else {}
        )
        kinds: dict[str, Literal["camera", "spectator_camera"]] = {}
        for cname in named:
            if cname in overlay_roles:
                kinds[cname] = "camera" if overlay_roles[cname] == "robot" else "spectator_camera"
            elif cname in compiled.resolved_cameras:
                kinds[cname] = "camera" if compiled.resolved_cameras[cname].role == "robot" else "spectator_camera"
            elif compiled.replaced_cameras:
                kinds[cname] = "spectator_camera"
            else:
                # Only G1's singular built-in `head` camera is a robot camera by default; scene cameras are spectators.
                kinds[cname] = "camera" if cname == "head" else "spectator_camera"

        extracted_rig = extract_cameras_from_model(
            model,
            robot_cameras=[cname for cname, kind in kinds.items() if kind == "camera"],
            resolved_meta=compiled.resolved_cameras,
        )
        self._cameras: dict[str, _SimCamera] = {}
        for cname in named:
            spec = compiled.resolved_cameras.get(cname) or resolve_camera(cname, extracted_rig.cameras[cname])
            self._cameras[cname] = _SimCamera(cam_id=int(model.camera(cname).id), kind=kinds[cname], spec=spec)

        self._reset_world()

    def _world_id(self) -> str:
        return f"g1-world-{self._instance}-{self._world}"

    def _reset_world(self) -> None:
        self._controller.reset(settle_s=0.6)
        self._base_motion = None
        self._base_fallback_carry = None
        self._arm_motions = {"left": None, "right": None}
        self._hand_motions = {"left": None, "right": None}
        self._behind = 0.0
        self._lag = 0.0
        self._last = None
        sup = self._controller.support()
        self._base_still_for = SETTLE_S if sup["stable"] else 0.0
        for side in SIDES:
            self._arm_still_for[side] = SETTLE_S
            self._arm_prev_pos[side] = self._data.site_xpos[self._tool_site_ids[side]].copy()
            self._arm_check_accum[side] = 0.0
            self._hand_still_for[side] = SETTLE_S

    def _tool_pose(self, side: str, data: mujoco.MjData | None = None) -> tuple[list[float], list[float]]:
        d = self._data if data is None else data
        sid = self._tool_site_ids[side]
        pos = d.site_xpos[sid].tolist()
        quat = mat3_to_xyzw(d.site_xmat[sid].reshape(3, 3))
        return pos, quat

    def _active_frames(self) -> list[str]:
        return [
            "world",
            "base_heading",
            "pelvis",
            "torso_link",
            "left_tool",
            "right_tool",
            *(name for name, cam in self._cameras.items() if cam.kind == "camera"),
        ]

    # -- Backend protocol --------------------------------------------------

    def describe(self) -> BackendFacts:
        bindings: list[ProfileBinding] = [
            ProfileBinding(
                profile="base.planar_velocity/1",
                target="base",
                role="mobile_base",
                resources=list(self._base_resources),
                modes=["goal", "stream"],
                controller="g1_gr00t_wbc",
                assistance=(
                    "50 Hz GR00T-WholeBodyControl bipedal balance and walking policy driving real leg/waist torques; "
                    "travel is verified against pelvis velocity averaged over one 0.75 s gait cycle"
                    + (FOLLOW_NOTE if self._follows else "")
                ),
                stop_deadline_wall_s=5.0,
                limits=BaseVelocityLimits(
                    profile="base.planar_velocity/1",
                    control_point="pelvis",
                    frames=["base_heading"],
                    max_forward_m_s=0.45,
                    max_left_m_s=0.25,
                    max_yaw_rate_rad_s=0.60,
                    max_goal_duration_s=15.0,
                    min_update_validity_wall_s=0.05,
                    max_update_validity_wall_s=2.0,
                    **BASE_TRACKING,
                    stop_speed_m_s=0.08,
                    stop_yaw_rate_rad_s=0.25,
                    settle_time_s=SETTLE_S,
                ),
                replaceable=True,
            ),
            *(
                ProfileBinding(
                    profile="joints.smooth/1",
                    target=f"{side}_arm",
                    role=f"{side}_arm",
                    resources=[f"{side}_arm"],
                    modes=["goal"],
                    controller="g1_arm_joint_pd",
                    assistance=(
                        "Command shoulder and elbow angles for arm gestures. Set wrist roll, pitch and yaw "
                        "to zero to keep the hand aligned with the forearm. No obstacle planning."
                    ),
                    stop_deadline_wall_s=3.0,
                    limits=JointSmoothLimits(
                        profile="joints.smooth/1",
                        joints=[
                            JointLimit(
                                name=name,
                                unit="rad",
                                min_position=float(self._model.joint(name).range[0]),
                                max_position=float(self._model.joint(name).range[1]),
                                max_velocity=1.5,
                                max_acceleration=3.0,
                            )
                            for name in ARMS[side]
                        ],
                        max_duration_s=30.0,
                        start_position_tolerance=0.10,
                        path_tolerance=0.25,
                        goal_tolerance=0.05,
                        settle_velocity=0.12,
                        settle_time_s=SETTLE_S,
                    ),
                )
                for side in SIDES
            ),
            *(
                ProfileBinding(
                    profile="tool.pose.linear/1",
                    target=f"{side}_hand",
                    role=f"{side}_arm",
                    resources=[f"{side}_arm"],
                    modes=["goal"],
                    controller="g1_arm_ik",
                    assistance=(
                        "damped least-squares 7-DOF arm IK with gravity-compensated PD torque control and "
                        "self-collision repulsion; does not plan around scene obstacles"
                    ),
                    stop_deadline_wall_s=3.0,
                    limits=ToolPoseLimits(**POSE_LIMITS_BASE, control_point=f"{side}_tool"),
                    replaceable=True,
                )
                for side in SIDES
            ),
            ProfileBinding(
                profile="tool.pose.linear/1",
                target=BOTH_HANDS,
                role="both_arms",
                resources=["left_arm", "right_arm"],
                modes=["goal"],
                controller="g1_arm_ik",
                assistance=(
                    "moves left_tool along a straight smoothstep segment and carries right_tool rigidly relative "
                    "to left_tool for bimanual manipulation"
                ),
                stop_deadline_wall_s=3.0,
                limits=ToolPoseLimits(**POSE_LIMITS_BASE, control_point="left_tool"),
                replaceable=True,
            ),
            *(
                ProfileBinding(
                    profile="hand.posture/1",
                    target=f"{side}_hand",
                    role=f"{side}_hand",
                    resources=[f"{side}_hand"],
                    modes=["goal"],
                    controller="g1_dex3_fingers",
                    assistance=(
                        "7-DOF Unitree Dex3-1 compliant finger PD controller; grasping is by real mesh contact "
                        "only, with mirrored left/right joint polarity"
                    ),
                    stop_deadline_wall_s=3.0,
                    limits=HandPostureLimits(
                        profile="hand.posture/1",
                        postures=HAND_POSTURES[side],
                        max_speed_rad_s=FINGER_SLEW_RAD_S,
                        goal_tolerance_rad=0.08,
                        settle_time_s=SETTLE_S,
                    ),
                    replaceable=True,
                )
                for side in SIDES
            ),
        ]

        concurrent = (
            [["left_arm", "right_arm", "left_hand", "right_hand"], ["base", "left_hand", "right_hand"]]
            if self._follows
            else [["base", "left_arm", "right_arm", "left_hand", "right_hand"]]
        )

        sensors: list[SensorInfo] = [
            SensorInfo(
                id="base",
                kind="base_state",
                provenance="simulation_ground_truth",
                description="pelvis pose [x, y, yaw], heading velocity, height, foot support forces, and balance state",
            ),
            *(
                SensorInfo(
                    id=f"{side}_arm",
                    kind="joint_state",
                    provenance="simulation_ground_truth",
                    description=f"{side} 7-DOF arm joints and measured world pose of {side}_tool",
                )
                for side in SIDES
            ),
            *(
                SensorInfo(
                    id=f"{side}_hand",
                    kind="joint_state",
                    provenance="simulation_ground_truth",
                    description=f"{side} 7-DOF Dex3-1 finger joint angles and contact force",
                )
                for side in SIDES
            ),
            *(self._camera_sensor_info(cname, cam) for cname, cam in self._cameras.items()),
        ]

        resources = [
            ResourceSpec(id="base", role="mobile_base", joints=[], controller="g1_gr00t_wbc"),
            *(
                ResourceSpec(id=f"{side}_arm", role=f"{side}_arm", joints=list(ARMS[side]), controller="g1_arm_ik")
                for side in SIDES
            ),
            *(
                ResourceSpec(
                    id=f"{side}_hand",
                    role=f"{side}_hand",
                    joints=list(HAND_JOINTS[side]),
                    controller="g1_dex3_fingers",
                )
                for side in SIDES
            ),
        ]

        management = [
            OperationSpec(name="recover", scope="live"),
            OperationSpec(name="world.reset", scope="context_reset"),
            *(
                [
                    OperationSpec(name="studio.snapshot", scope="live"),
                    OperationSpec(name="studio.restore", scope="live"),
                    OperationSpec(name="studio.set_camera", scope="live"),
                    OperationSpec(name="studio.remove_camera", scope="live"),
                ]
                if self._authoring
                else []
            ),
            *(
                [OperationSpec(name="studio.apply_perturbation", scope="live")]
                if self._authoring and self._hooks is not None and self._hooks.has_perturbations
                else []
            ),
        ]

        return BackendFacts(
            info=BackendInfo(
                kind="g1",
                physics="simulated",
                notice=self._notice,
                versions={"mujoco": mujoco.__version__, "homunculus_g1": "0.1.0"},
            ),
            world_id=self._world_id(),
            mode="whole_body_torque",
            clock_mode=self._clock_mode,
            clocks=[
                ClockInfo(
                    id="mujoco_sim",
                    epoch=self._world_id(),
                    description=(
                        f"simulation time in {self._model.opt.timestep:g} s steps, "
                        f"advanced {'on demand' if self._clock_mode == 'stepped' else 'in real time'}; "
                        "zero at world reset"
                    ),
                )
            ],
            frames=self._active_frames(),
            sensors=sensors,
            revisions=dict(self._revisions),
            resources=resources,
            bindings=bindings,
            concurrent=concurrent,
            management=management,
            period_s=PERIOD_S,
        )

    def apply(self, activity_id: str, contract: GoalCommand) -> None:
        action = contract.action
        now_t = float(self._data.time)
        if isinstance(action, BaseVelocityGoal):
            assert isinstance(contract.judge, VelocityJudge)
            carry = None
            if self._follows:
                start_hands = {s: self._tool_pose(s) for s in SIDES}
                carry = _make_base_carry(self._controller.base_pose(), start_hands)
                self._arm_motions["left"] = None
                self._arm_motions["right"] = None
            self._base_fallback_carry = None
            self._base_motion = _BaseMotion(
                activity_id=activity_id,
                judge=contract.judge,
                started=now_t,
                is_stream=False,
                next_measure_s=now_t + PERIOD_S,
                carry=carry,
            )
            self._controller.command[:] = [action.forward_m_s, action.left_m_s, action.yaw_rate_rad_s]
            self._base_still_for = 0.0
            return

        if isinstance(action, JointSmoothGoal):
            assert isinstance(contract.judge, SmoothJudge)
            side = action.target.removesuffix("_arm")
            self._controller.clear_hand_pose_target(side, hold_measured=True)
            self._arm_motions[side] = _JointMotion(
                activity_id, contract.judge, now_t, [ARMS[side].index(name) for name in contract.judge.joints]
            )
            self._arm_still_for[side] = 0.0
            return

        if isinstance(action, ToolPoseGoal):
            assert isinstance(contract.judge, PoseJudge)
            if action.target == BOTH_HANDS:
                carry_r = _make_dual_hand_carry(self._tool_pose("left"), self._tool_pose("right"))
                motion = _ArmMotion(
                    activity_id=activity_id,
                    primary_side="left",
                    both_hands=True,
                    judge=contract.judge,
                    started=now_t,
                    carry_right=carry_r,
                )
                self._arm_motions["left"] = motion
                self._arm_motions["right"] = motion
                self._arm_still_for["left"] = 0.0
                self._arm_still_for["right"] = 0.0
            else:
                side = "left" if action.target == "left_hand" else "right"
                self._arm_motions[side] = _ArmMotion(
                    activity_id=activity_id,
                    primary_side=side,
                    both_hands=False,
                    judge=contract.judge,
                    started=now_t,
                )
                self._arm_still_for[side] = 0.0
            return

        if isinstance(action, HandPostureGoal):
            assert isinstance(contract.judge, PostureJudge)
            side = "left" if action.target == "left_hand" else "right"
            opening = POSTURE_OPENING[action.posture]
            targets = finger_targets_for_opening(side, opening)
            vec = np.array([targets[j] for j in HAND_JOINTS[side]], dtype=np.float64)
            self._hand_motions[side] = _HandMotion(
                activity_id=activity_id,
                side=side,
                judge=contract.judge,
                target_vec=vec,
                target_opening=opening,
            )
            self._hand_still_for[side] = 0.0
            return

        raise RobotError("unsupported_profile", f"g1 backend cannot execute {type(action).__name__}")

    def track(
        self,
        activity_id: str,
        target: str,
        setpoint: BaseVelocityTarget,
        limits: BaseVelocityLimits,
    ) -> None:
        if target != "base":
            raise RobotError("unsupported_profile", f"g1 stream target {target!r} is not supported")
        now_t = float(self._data.time)
        if (
            self._base_motion is not None
            and self._base_motion.activity_id == activity_id
            and self._base_motion.is_stream
        ):
            self._base_motion.judge.command = setpoint
        else:
            carry = None
            if self._follows:
                start_hands = {s: self._tool_pose(s) for s in SIDES}
                carry = _make_base_carry(self._controller.base_pose(), start_hands)
                self._arm_motions["left"] = None
                self._arm_motions["right"] = None
            judge = VelocityJudge(setpoint, limits, now_t, self._controller.base_pose(), duration_s=None)
            self._base_fallback_carry = None
            self._base_motion = _BaseMotion(
                activity_id=activity_id,
                judge=judge,
                started=now_t,
                is_stream=True,
                next_measure_s=now_t + PERIOD_S,
                carry=carry,
            )
        self._controller.command[:] = [setpoint.forward_m_s, setpoint.left_m_s, setpoint.yaw_rate_rad_s]
        self._base_still_for = 0.0

    def stop(self, resources: Sequence[str]) -> None:
        rset = set(resources)
        if "base" in rset:
            if self._base_motion is not None and self._base_motion.carry is not None:
                self._base_fallback_carry = self._base_motion.carry
            self._base_motion = None
            self._controller.command.fill(0.0)
            self._base_still_for = 0.0
        for side in SIDES:
            arm_rid = f"{side}_arm"
            if arm_rid in rset:
                motion = self._arm_motions[side]
                if isinstance(motion, _ArmMotion) and motion.both_hands:
                    self._arm_motions["left"] = None
                    self._arm_motions["right"] = None
                    for s in SIDES:
                        self._controller.clear_hand_pose_target(s, hold_measured=True)
                        self._arm_still_for[s] = 0.0
                else:
                    self._arm_motions[side] = None
                    if self._base_fallback_carry is None:
                        self._controller.clear_hand_pose_target(side, hold_measured=True)
                    self._arm_still_for[side] = 0.0
            hand_rid = f"{side}_hand"
            if hand_rid in rset:
                self._hand_motions[side] = None
                # Hold fingers at their current measured posture.
                self._controller.set_finger_targets(side, self._data.qpos[self._controller.hand_q[side]].copy())
                self._hand_still_for[side] = 0.0

    def advance(self) -> Feedback:
        model, data = self._model, self._data
        now = self._clock.now()
        if self._last is not None:
            self._behind += max(0.0, now - self._last)
        self._last = now
        if self._clock_mode == "realtime" and self._behind > MAX_CATCH_UP_S:
            self._lag += self._behind - MAX_CATCH_UP_S
            self._behind = MAX_CATCH_UP_S

        step = float(model.opt.timestep)
        n_steps = int(self._behind / step + 1e-9) if self._clock_mode == "stepped" else int(self._behind / step)

        with self._stepping:
            for _ in range(n_steps):
                self._step_activities(step)
                self._controller.step_control()
                mujoco.mj_step(model, data)
                if self._hooks is not None:
                    self._hooks.on_step(model, data)
                self._behind = max(0.0, self._behind - step)
            if n_steps == 0:
                mujoco.mj_camlight(model, data)
            return self._build_feedback()

    def _step_activities(self, dt: float) -> None:
        d = self._data
        t = float(d.time)
        sup = self._controller.support()

        # 1. Base locomotion goal/stream and standstill tracking.
        bm = self._base_motion
        if bm is not None:
            if self._controller.fallen:
                bm.status = ActivityStatus(
                    "failed",
                    {"fallen": True, "pelvis_height_m": sup["pelvis_height_m"]},
                    error="robot_fallen",
                    detail="Unitree G1 lost balance and fell during base motion",
                )
                self._controller.command.fill(0.0)
            else:
                elapsed = t - bm.started
                if not bm.is_stream and bm.judge.duration_s is not None and elapsed >= bm.judge.duration_s - 1e-9:
                    self._controller.command.fill(0.0)
                    self._base_still_for = self._base_still_for + dt if sup["stable"] else 0.0
                else:
                    cmd = bm.judge.command
                    self._controller.command[:] = [cmd.forward_m_s, cmd.left_m_s, cmd.yaw_rate_rad_s]
                    self._base_still_for = 0.0
                if bm.carry is not None:
                    carried = bm.carry(self._controller.base_pose())
                    for s, (cpos, cquat) in carried.items():
                        self._controller.set_hand_pose_target(s, cpos, cquat)
                if t + 1e-9 >= bm.next_measure_s:
                    bm.next_measure_s = t + PERIOD_S
                    bm.status = bm.judge.update(t, self._controller.base_pose(), self._base_still_for)
                    if bm.status.phase == "done":
                        self._controller.command.fill(0.0)
        else:
            self._controller.command.fill(0.0)
            self._base_still_for = self._base_still_for + dt if sup["stable"] else 0.0
            if self._base_fallback_carry is not None:
                carried = self._base_fallback_carry(self._controller.base_pose())
                for s, (cpos, cquat) in carried.items():
                    self._controller.set_hand_pose_target(s, cpos, cquat)
                if self._base_still_for >= SETTLE_S:
                    self._base_fallback_carry = None

        # 2. Dual-arm tool pose goals and standstill tracking.
        visited_ids: set[str] = set()
        for side in SIDES:
            am = self._arm_motions[side]
            if am is not None and am.activity_id not in visited_ids:
                visited_ids.add(am.activity_id)
                if self._controller.fallen:
                    am.status = ActivityStatus(
                        "failed",
                        {"fallen": True},
                        error="robot_fallen",
                        detail="Unitree G1 lost balance and fell during arm motion",
                    )
                elif am.status.phase in ("executing", "finishing"):
                    elapsed = t - am.started
                    if isinstance(am, _JointMotion):
                        ref, _ = am.judge.reference(elapsed)
                        self._controller.arm_joint_targets[side][am.indices] = ref
                        positions = d.qpos[self._controller.arm_q[side][am.indices]]
                        velocities = d.qvel[self._controller.arm_v[side][am.indices]]
                        am.status = am.judge.update(elapsed, positions, velocities, dt)
                    else:
                        ref_pos, ref_quat = am.judge.reference(elapsed)
                        self._controller.set_hand_pose_target(am.primary_side, ref_pos, ref_quat)
                        cur_pos, cur_quat = self._tool_pose(am.primary_side)
                        am.status = am.judge.update(elapsed, cur_pos, cur_quat, dt)
                        if am.both_hands and am.carry_right is not None:
                            ref_r_pos, ref_r_quat = am.carry_right(ref_pos, ref_quat)
                            self._controller.set_hand_pose_target("right", ref_r_pos, ref_r_quat)
                            if am.status.phase in ("executing", "finishing"):
                                cur_r_pos, _ = self._tool_pose("right")
                                r_err = math.dist(cur_r_pos, ref_r_pos)
                                if r_err > am.judge.limits.path_tolerance_m:
                                    am.status = ActivityStatus(
                                        "failed",
                                        {
                                            "right_path_error_m": r_err,
                                            "path_tolerance_m": am.judge.limits.path_tolerance_m,
                                        },
                                        error="path_tolerance_violated",
                                        detail="right hand deviated from carried bimanual pose tolerance",
                                    )

            # Check arm stillness over 0.05 s windows.
            self._arm_check_accum[side] += dt
            if self._arm_check_accum[side] >= 0.05 - 1e-9:
                cur_p = d.site_xpos[self._tool_site_ids[side]]
                moved = float(np.linalg.norm(cur_p - self._arm_prev_pos[side]))
                self._arm_prev_pos[side] = cur_p.copy()
                window = self._arm_check_accum[side]
                self._arm_check_accum[side] = 0.0
                if self._arm_motions[side] is None and moved <= self._arm_still_m:
                    self._arm_still_for[side] += window
                else:
                    self._arm_still_for[side] = 0.0

        # 3. Dual Dex3-1 hand posture goals and standstill tracking.
        for side in SIDES:
            hm = self._hand_motions[side]
            if hm is not None and hm.status.phase in ("executing", "finishing"):
                cur_target = self._controller.finger_joint_targets[side]
                step_lim = FINGER_SLEW_RAD_S * dt
                next_target = cur_target + np.clip(hm.target_vec - cur_target, -step_lim, step_lim)
                self._controller.set_finger_targets(side, next_target)
                self._controller.opening[side] = hm.target_opening
                measured = {
                    name: float(d.qpos[adr])
                    for name, adr in zip(HAND_JOINTS[side], self._controller.hand_q[side], strict=True)
                }
                hm.status = hm.judge.update(measured, dt)

            hv = d.qvel[self._controller.hand_v[side]]
            if self._hand_motions[side] is None and bool(np.all(np.abs(hv) <= FINGER_STILL_RAD_S)):
                self._hand_still_for[side] += dt
            else:
                self._hand_still_for[side] = 0.0

    def _build_feedback(self) -> Feedback:
        d = self._data
        t = float(d.time)
        t_ns = str(round(t * 1e9))
        epoch = self._world_id()

        bx, by, byaw = self._controller.base_pose()
        bv = self._controller.locomotion.base_v
        vx_w, vy_w = float(d.qvel[bv]), float(d.qvel[bv + 1])
        wz = float(d.qvel[bv + 5])
        c, s = math.cos(byaw), math.sin(byaw)
        fwd_v = c * vx_w + s * vy_w
        left_v = -s * vx_w + c * vy_w
        sup = self._controller.support()
        touch = self._controller.hand_touch_forces()

        samples: dict[str, Sample] = {
            "base": Sample(
                source="g1:base",
                provenance="simulation_ground_truth",
                clock_id="mujoco_sim",
                clock_epoch=epoch,
                capture_time_ns=t_ns,
                valid=True,
                values={
                    "positions": {"x_m": bx, "y_m": by, "yaw_rad": byaw},
                    "velocities": {"forward_m_s": fwd_v, "left_m_s": left_v, "yaw_rate_rad_s": wz},
                    "pelvis_height_m": sup["pelvis_height_m"],
                    "support": sup,
                    "fallen": self._controller.fallen,
                    "body_controller": self._controller.locomotion.mode,
                },
            )
        }

        holding: dict[str, dict[str, float]] = {
            "base": {
                "forward_m_s": float(self._controller.command[0]),
                "left_m_s": float(self._controller.command[1]),
                "yaw_rate_rad_s": float(self._controller.command[2]),
            }
        }
        stopped: dict[str, bool] = {
            "base": self._base_motion is None and self._base_still_for >= SETTLE_S,
        }
        activities: dict[str, ActivityStatus] = {}

        if self._base_motion is not None:
            activities[self._base_motion.activity_id] = self._base_motion.status
            if self._base_motion.status.phase == "done":
                self._base_motion = None

        for side in SIDES:
            arm_rid = f"{side}_arm"
            aq = self._controller.arm_q[side]
            av = self._controller.arm_v[side]
            tool_pos, tool_quat = self._tool_pose(side)
            samples[arm_rid] = Sample(
                source=f"g1:{arm_rid}",
                provenance="simulation_ground_truth",
                clock_id="mujoco_sim",
                clock_epoch=epoch,
                capture_time_ns=t_ns,
                valid=True,
                values={
                    "positions": dict(zip(ARMS[side], d.qpos[aq].tolist(), strict=True)),
                    "velocities": dict(zip(ARMS[side], d.qvel[av].tolist(), strict=True)),
                    "actuator_forces": dict(zip(ARMS[side], d.qfrc_actuator[av].tolist(), strict=True)),
                    "tool": {"frame_id": "world", "position_m": tool_pos, "orientation_xyzw": tool_quat},
                },
            )
            holding[arm_rid] = dict(zip(ARMS[side], self._controller.arm_joint_targets[side].tolist(), strict=True))
            stopped[arm_rid] = self._arm_motions[side] is None and self._arm_still_for[side] >= SETTLE_S
            am = self._arm_motions[side]
            if am is not None:
                activities[am.activity_id] = am.status
                if am.status.phase == "done":
                    self._arm_motions[side] = None

            hand_rid = f"{side}_hand"
            hq = self._controller.hand_q[side]
            hv = self._controller.hand_v[side]
            samples[hand_rid] = Sample(
                source=f"g1:{hand_rid}",
                provenance="simulation_ground_truth",
                clock_id="mujoco_sim",
                clock_epoch=epoch,
                capture_time_ns=t_ns,
                valid=True,
                values={
                    "positions": dict(zip(HAND_JOINTS[side], d.qpos[hq].tolist(), strict=True)),
                    "velocities": dict(zip(HAND_JOINTS[side], d.qvel[hv].tolist(), strict=True)),
                    "actuator_forces": dict(zip(HAND_JOINTS[side], d.qfrc_actuator[hv].tolist(), strict=True)),
                    "touch_normal_force_N": touch[side],
                    "requested_opening": self._controller.opening[side],
                },
            )
            holding[hand_rid] = dict(
                zip(HAND_JOINTS[side], self._controller.finger_joint_targets[side].tolist(), strict=True)
            )
            stopped[hand_rid] = self._hand_motions[side] is None and self._hand_still_for[side] >= SETTLE_S
            hm = self._hand_motions[side]
            if hm is not None:
                activities[hm.activity_id] = hm.status
                if hm.status.phase == "done":
                    self._hand_motions[side] = None

        # Live kinematic transforms (world -> base_heading, pelvis, torso_link, tool sites, cameras).
        bh_pos, bh_quat = _base_tf(bx, by, byaw)
        transforms: list[FrameTransform] = [
            FrameTransform(
                parent="world",
                child="base_heading",
                position_m=bh_pos,
                orientation_xyzw=bh_quat,
                calibration="sim_exact",
            ),
            FrameTransform(
                parent="world",
                child="pelvis",
                position_m=d.xpos[self._pelvis_id].tolist(),
                orientation_xyzw=mat3_to_xyzw(d.xmat[self._pelvis_id].reshape(3, 3)),
                calibration="sim_exact",
            ),
            FrameTransform(
                parent="world",
                child="torso_link",
                position_m=d.xpos[self._torso_id].tolist(),
                orientation_xyzw=mat3_to_xyzw(d.xmat[self._torso_id].reshape(3, 3)),
                calibration="sim_exact",
            ),
        ]
        for side in SIDES:
            tpos, tquat = self._tool_pose(side)
            transforms.append(
                FrameTransform(
                    parent="world",
                    child=f"{side}_tool",
                    position_m=tpos,
                    orientation_xyzw=tquat,
                    calibration="sim_exact",
                )
            )
        mujoco.mj_camlight(self._model, d)
        for cname, cam in self._cameras.items():
            if cam.kind != "camera":
                continue
            cpos, cquat = mujoco_camera_world_optical_pose(d, cam.cam_id)
            transforms.append(
                FrameTransform(
                    parent="world",
                    child=cname,
                    position_m=cpos,
                    orientation_xyzw=cquat,
                    calibration="calibrated" if cam.spec.calibration == "calibrated" else "sim_exact",
                )
            )

        return Feedback(
            execution_time_s=t,
            samples=samples,
            activities=activities,
            stopped=stopped,
            holding=holding,
            transforms=transforms,
            lag_s=self._lag,
        )

    # -- Management operations ---------------------------------------------

    def manage(self, operation: str, parameters: dict[str, Any]) -> dict[str, Any]:
        if operation == "recover":
            self.stop(parameters.get("resources", ["base", "left_arm", "right_arm", "left_hand", "right_hand"]))
            return {}
        if operation == "world.reset":
            with self._stepping:
                self._world += 1
                self._reset_world()
            return {"world_id": self._world_id()}
        if self._authoring and operation == "studio.snapshot":
            return self._snapshot_world()
        if self._authoring and operation == "studio.restore":
            raw = parameters.get("snapshot_b64")
            if not isinstance(raw, str) or not raw:
                raise RobotError("invalid_request", "studio.restore requires a non-empty snapshot_b64 string")
            return self._restore_world(raw)
        if self._authoring and operation == "studio.set_camera":
            return self._set_studio_camera(parameters)
        if self._authoring and operation == "studio.remove_camera":
            return self._remove_studio_camera(parameters)
        if (
            self._authoring
            and operation == "studio.apply_perturbation"
            and self._hooks is not None
            and self._hooks.has_perturbations
        ):
            kind = parameters.get("kind")
            if not isinstance(kind, str) or not kind:
                raise RobotError("invalid_request", "studio.apply_perturbation requires a non-empty kind string")
            params = parameters.get("params") or {}
            if not isinstance(params, dict):
                raise RobotError("invalid_request", "studio.apply_perturbation params must be an object")
            with self._stepping:
                try:
                    self._hooks.apply_perturbation(kind, params, self._model, self._data)
                except ValueError as error:
                    raise RobotError("invalid_request", str(error)) from None
                mujoco.mj_forward(self._model, self._data)
            return {"sim_time_s": float(self._data.time)}
        raise RobotError("unsupported_operation", f"the g1 backend has no {operation}", operation=operation)

    def _snapshot_world(self) -> dict[str, Any]:
        with self._stepping:
            mujoco.mj_forward(self._model, self._data)
            state_len = mujoco.mj_stateSize(self._model, SNAPSHOT_STATE_SPEC)
            mj_state = np.empty(state_len, dtype=np.float64)
            mujoco.mj_getState(self._model, self._data, mj_state, SNAPSHOT_STATE_SPEC)
            header = {
                "model_sha256": self._scene_sha256,
                "behind": float(self._behind),
                "lag": float(self._lag),
                "controller": self._controller.snapshot(),
                "base_still_for": float(self._base_still_for),
                "arm_still_for": dict(self._arm_still_for),
                "hand_still_for": dict(self._hand_still_for),
                "hooks": self._hooks.snapshot_extra() if self._hooks is not None else {},
            }
            sim_time = float(self._data.time)
        header_bytes = json.dumps(header, separators=(",", ":")).encode("utf-8")
        blob = SNAPSHOT_MAGIC + struct.pack("<I", len(header_bytes)) + header_bytes + mj_state.tobytes()
        return {
            "snapshot_b64": base64.b64encode(blob).decode("ascii"),
            "sim_time_s": sim_time,
            "model_sha256": self._scene_sha256,
        }

    def _restore_world(self, snapshot_b64: str) -> dict[str, Any]:
        try:
            blob = base64.b64decode(snapshot_b64, validate=True)
        except ValueError:
            raise RobotError("invalid_request", "studio.restore snapshot_b64 is not valid base64") from None
        if len(blob) < 8 or blob[:4] != SNAPSHOT_MAGIC:
            raise RobotError("invalid_request", "studio.restore snapshot has unrecognized header")
        (header_len,) = struct.unpack_from("<I", blob, 4)
        payload_offset = 8 + header_len
        if payload_offset > len(blob):
            raise RobotError("invalid_request", "studio.restore snapshot header is truncated")
        try:
            header = json.loads(blob[8:payload_offset].decode("utf-8"))
        except (UnicodeDecodeError, json.JSONDecodeError):
            raise RobotError("invalid_request", "studio.restore snapshot header is not valid JSON") from None
        if header.get("model_sha256") != self._scene_sha256:
            raise RobotError(
                "stale_context",
                f"snapshot model_sha256 {header.get('model_sha256')!r} does not match "
                f"loaded scene {self._scene_sha256!r}",
            )
        state_len = mujoco.mj_stateSize(self._model, SNAPSHOT_STATE_SPEC)
        raw_state = blob[payload_offset:]
        if len(raw_state) != state_len * 8:
            raise RobotError("invalid_request", "studio.restore snapshot physics state size does not match model")
        mj_state = np.frombuffer(raw_state, dtype=np.float64)
        with self._stepping:
            mujoco.mj_setState(self._model, self._data, mj_state, SNAPSHOT_STATE_SPEC)
            mujoco.mj_forward(self._model, self._data)
            self._controller.restore(header["controller"])
            self._base_motion = None
            self._base_fallback_carry = None
            self._arm_motions = {"left": None, "right": None}
            self._hand_motions = {"left": None, "right": None}
            self._base_still_for = float(header.get("base_still_for", 0.0))
            self._arm_still_for = {s: float(header["arm_still_for"][s]) for s in SIDES}
            self._hand_still_for = {s: float(header["hand_still_for"][s]) for s in SIDES}
            for s in SIDES:
                self._arm_prev_pos[s] = self._data.site_xpos[self._tool_site_ids[s]].copy()
                self._arm_check_accum[s] = 0.0
            self._behind = float(header.get("behind", 0.0))
            self._lag = float(header.get("lag", 0.0))
            self._last = None
            if self._hooks is not None:
                self._hooks.restore_extra(header.get("hooks") or {})
            sim_time = float(self._data.time)
        return {"sim_time_s": sim_time, "world_id": self._world_id()}

    # -- StudioHost protocol -----------------------------------------------

    @property
    def clock(self) -> Clock:
        return self._clock

    def studio_model(self) -> mujoco.MjModel:
        return self._model

    def studio_scene_sha256(self) -> str:
        return self._scene_sha256

    def studio_copy_frame(self, dst: mujoco.MjData) -> None:
        with self._stepping:
            mujoco.mj_copyData(dst, self._model, self._data)

    def studio_preview(
        self,
        dst: mujoco.MjData,
        *,
        target: str | None = None,
        position_m: Sequence[float] | None = None,
        orientation_xyzw: Sequence[float] | None = None,
        joint_positions: Mapping[str, float] | None = None,
    ) -> PreviewResult:
        if not self._authoring:
            raise RobotError("unsupported_operation", "kinematic preview requires authoring=True")
        self.studio_copy_frame(dst)
        pos_err: float | None = None
        ori_err: float | None = None
        reachable = True
        detail: str | None = None

        if joint_positions:
            for name, raw_val in joint_positions.items():
                jid = mujoco.mj_name2id(self._model, mujoco.mjtObj.mjOBJ_JOINT, name)
                if jid < 0 or self._model.jnt_type[jid] not in (
                    mujoco.mjtJoint.mjJNT_HINGE,
                    mujoco.mjtJoint.mjJNT_SLIDE,
                ):
                    continue
                adr = int(self._model.jnt_qposadr[jid])
                val = float(raw_val)
                if self._model.jnt_limited[jid]:
                    lo, hi = float(self._model.jnt_range[jid, 0]), float(self._model.jnt_range[jid, 1])
                    val = float(np.clip(val, lo, hi))
                dst.qpos[adr] = val
        elif position_m is not None:
            side = "right" if target in ("right_hand", "right_arm") else "left"
            pos_err, ori_err = self._controller.ik.solve_preview(dst, side, position_m, orientation_xyzw)
            reachable = pos_err <= 0.02 and (ori_err is None or ori_err <= 0.20)
            if not reachable:
                detail = f"{side}_hand IK residual {pos_err * 1000:.1f} mm"

        mujoco.mj_kinematics(self._model, dst)
        mujoco.mj_comPos(self._model, dst)
        mujoco.mj_camlight(self._model, dst)

        tool_poses: dict[str, Pose] = {}
        for side in SIDES:
            tpos, tquat = self._tool_pose(side, data=dst)
            tool_poses[f"{side}_hand"] = Pose(frame_id="world", position_m=tpos, orientation_xyzw=tquat)

        jpos_out: dict[str, float] = {}
        for side in SIDES:
            for jname, adr in zip(ARMS[side], self._controller.arm_q[side], strict=True):
                jpos_out[jname] = round(float(dst.qpos[adr]), 5)
            for jname, adr in zip(HAND_JOINTS[side], self._controller.hand_q[side], strict=True):
                jpos_out[jname] = round(float(dst.qpos[adr]), 5)

        return PreviewResult(
            reachable=reachable,
            position_error_m=round(pos_err, 5) if pos_err is not None else None,
            orientation_error_rad=round(ori_err, 5) if ori_err is not None else None,
            tool_poses=tool_poses,
            joint_positions=jpos_out,
            detail=detail,
        )

    def _camera_sensor_info(self, name: str, cam: _SimCamera) -> SensorInfo:
        w, h = camera_resolution_for_model(self._model, cam.cam_id)
        fmt = "RGB as JPEG and aligned metric depth" if cam.spec.depth else "RGB as JPEG"
        return SensorInfo(
            id=name,
            kind=cam.kind,
            provenance="simulation_ground_truth",
            description=f"{w}x{h} {fmt}, rendered from camera {name!r}",
            video_fps=VIDEO_FPS,
        )

    def _set_studio_camera(self, parameters: dict[str, Any]) -> dict[str, Any]:
        name = parameters.get("name")
        spec_raw = parameters.get("spec")
        if not isinstance(name, str) or not name or any(ch.isspace() for ch in name):
            raise RobotError("invalid_request", "studio.set_camera requires a valid camera name without whitespace")
        if name.startswith(STUDIO_CAMERA_SLOT_PREFIX):
            raise RobotError("invalid_request", f"camera name {name!r} uses a reserved prefix")
        if not isinstance(spec_raw, dict):
            raise RobotError("invalid_request", "studio.set_camera requires a spec object")
        try:
            spec = CameraSpec.model_validate(spec_raw)
            resolved = resolve_camera(name, spec)
        except Exception as error:
            raise RobotError("invalid_request", f"invalid camera spec for {name!r}: {error}") from None

        with self._stepping:
            existing = self._cameras.get(name)
            if existing is not None:
                cid = existing.cam_id
            else:
                if not self._free_studio_slots:
                    raise RobotError(
                        "limit_exceeded",
                        f"all {STUDIO_CAMERA_SLOTS} dynamic Studio camera slots are in use; "
                        "remove a camera or pass them via --cameras cameras.toml",
                    )
                cid = self._free_studio_slots.pop(0)
            try:
                update_live_camera(self._model, self._data, name, resolved, cam_id=cid)
            except Exception:
                if existing is None and cid in self._slot_cids:
                    self._free_studio_slots.insert(0, cid)
                raise
            kind: Literal["camera", "spectator_camera"] = "camera" if resolved.role == "robot" else "spectator_camera"
            self._cameras[name] = _SimCamera(cam_id=cid, kind=kind, spec=resolved)
            return self._serialize_studio_camera(name, self._data)

    def _remove_studio_camera(self, parameters: dict[str, Any]) -> dict[str, Any]:
        name = parameters.get("name")
        if not isinstance(name, str) or name not in self._cameras:
            raise RobotError("unsupported_sensor", f"no camera named {name!r}")
        with self._stepping:
            cam = self._cameras.pop(name)
            if cam.cam_id in self._slot_cids:
                self._free_studio_slots.append(cam.cam_id)
                self._free_studio_slots.sort()
        return {"removed": name}

    def _serialize_studio_camera(self, name: str, data: mujoco.MjData) -> dict[str, Any]:
        cam = self._cameras[name]
        spec = cam.spec
        w_pos, w_xyzw = mujoco_camera_world_optical_pose(data, cam.cam_id)
        intr = spec.intrinsics
        return {
            "name": name,
            "cam_id": cam.cam_id,
            "role": spec.role,
            "parent_frame": spec.parent_frame,
            "position_m": [round(v, 6) for v in spec.position_m],
            "orientation_xyzw": [round(v, 6) for v in spec.orientation_xyzw],
            "world_position_m": [round(v, 6) for v in w_pos],
            "world_orientation_xyzw": [round(v, 6) for v in w_xyzw],
            "look_at_m": [round(v, 6) for v in spec.look_at_m] if spec.look_at_m is not None else None,
            "roll_deg": round(spec.roll_deg, 3),
            "resolution": [intr.width, intr.height],
            "focal_px": [round(intr.fx, 3), round(intr.fy, 3)],
            "principal_px": [round(intr.cx, 3), round(intr.cy, 3)],
            "fovx_deg": round(intr.fovx_deg, 2),
            "fovy_deg": round(intr.fovy_deg, 2),
            "fovd_deg": round(intr.fovd_deg, 2),
            "preset": spec.preset,
            "depth": spec.depth,
            "depth_range_m": [round(spec.depth_range_m[0], 4), round(spec.depth_range_m[1], 4)],
            "calibration": spec.calibration,
            "spec": spec.to_camera_spec().model_dump(exclude_none=True),
        }

    def studio_cameras(self, preview_data: mujoco.MjData | None = None) -> dict[str, Any]:
        with self._stepping:
            src = preview_data if preview_data is not None else self._data
            mujoco.mj_camlight(self._model, src)
            cams = [self._serialize_studio_camera(name, src) for name in self._cameras]
        bodies = ["world"]
        for bid in range(1, self._model.nbody):
            bname = self._model.body(bid).name
            if bname:
                bodies.append(bname)
        presets = [
            {
                "name": p.name,
                "description": p.description,
                "native_resolution": [p.native_width, p.native_height],
                "native_fovx_deg": p.native_fovx_deg,
                "native_fovy_deg": p.native_fovy_deg,
                "default_depth": p.default_depth,
                "depth_range_m": list(p.depth_range_m),
            }
            for p in LENS_PRESETS.values()
        ]
        return {
            "cameras": cams,
            "parent_frames": bodies,
            "presets": presets,
            "free_slots": len(self._free_studio_slots),
        }

    def studio_camera_rig(self, *, replace: bool = False) -> CameraRig:
        return CameraRig(
            version=1,
            replace=replace,
            cameras={name: cam.spec.to_camera_spec() for name, cam in self._cameras.items()},
        )

    def studio_check_visibility(
        self,
        point_world_m: Sequence[float],
        *,
        preview_data: mujoco.MjData | None = None,
    ) -> list[dict[str, Any]]:
        geomgroup = np.array([1, 1, 1, 0, 0, 0], dtype=np.uint8)
        with self._stepping:
            if preview_data is not None:
                mujoco.mj_copyData(self._vis_data, self._model, preview_data)
            else:
                mujoco.mj_copyData(self._vis_data, self._model, self._data)
            mujoco.mj_camlight(self._model, self._vis_data)
            model, data = self._model, self._vis_data

            def raycast(origin: Sequence[float], unit_dir: Sequence[float]) -> tuple[float, str | None]:
                geomid = np.array([-1], dtype=np.int32)
                dist = float(
                    mujoco.mj_ray(
                        model,
                        data,
                        np.asarray(origin, dtype=np.float64),
                        np.asarray(unit_dir, dtype=np.float64),
                        geomgroup,
                        1,
                        -1,
                        geomid,
                    )
                )
                hit_name = None
                if dist >= 0.0 and int(geomid[0]) >= 0:
                    gid = int(geomid[0])
                    hit_name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid)
                    if not hit_name:
                        bid = int(model.geom_bodyid[gid])
                        hit_name = model.body(bid).name or f"geom_{gid}"
                return dist, hit_name

            reports: list[dict[str, Any]] = []
            for cname, cam in self._cameras.items():
                cid = cam.cam_id
                w, h = camera_resolution_for_model(model, cid)
                focal_px, principal_px = read_mujoco_intrinsics(model, cid, w, h)
                cam_pos, cam_xyzw = mujoco_camera_world_optical_pose(data, cid)
                cam_img = CameraImage(
                    kind="rgb",
                    media_type="image/jpeg",
                    width=w,
                    height=h,
                    clock_id="mujoco_sim",
                    clock_epoch=self._world_id(),
                    capture_time_ns=str(round(data.time * 1e9)),
                    calibration="sim_exact",
                    focal_px=focal_px,
                    principal_px=principal_px,
                    camera_pose=Pose(frame_id="world", position_m=cam_pos, orientation_xyzw=cam_xyzw),
                )
                rep = check_point_visibility(
                    point_world_m,
                    cname,
                    cam_img,
                    depth_range_m=cam.spec.depth_range_m,
                    raycast_fn=raycast,
                )
                entry = rep.to_dict()
                entry["role"] = "robot" if cam.kind == "camera" else "spectator"
                reports.append(entry)
            return reports

    # -- Camera rendering --------------------------------------------------

    def capture(self, sensor: str) -> list[Frame]:
        return self._render_thread.submit(self._render, sensor).result()

    def _get_renderer(self, width: int, height: int, camera: str) -> mujoco.Renderer:
        key = (height, width)
        renderer = self._renderers.get(key)
        if renderer is not None:
            return renderer
        model = self._model
        if width > int(model.vis.global_.offwidth):
            model.vis.global_.offwidth = width
        if height > int(model.vis.global_.offheight):
            model.vis.global_.offheight = height
        try:
            renderer = mujoco.Renderer(model, height=height, width=width)
        except Exception as error:
            raise RobotError(
                "backend_error",
                f"MuJoCo cannot render camera {camera!r} here: {error} (set MUJOCO_GL=egl on headless machines)",
            ) from None
        self._renderers[key] = renderer
        return renderer

    def _render(self, camera: str) -> list[Frame]:
        model = self._model
        with self._stepping:
            cam = self._cameras.get(camera)
            if cam is None:
                raise RobotError("unsupported_sensor", f"no camera named {camera!r}")
            cid = cam.cam_id
            cam_spec = cam.spec
            width, height = camera_resolution_for_model(model, cid)
            mujoco.mj_copyData(self._shown, model, self._data)
            mujoco.mj_camlight(model, self._shown)
            focal_px, principal_px = read_mujoco_intrinsics(model, cid, width, height)
            cam_pos, cam_xyzw = mujoco_camera_world_optical_pose(self._shown, cid)
            world = self._world_id()
            want_depth = bool(cam_spec.depth)
            depth_range = cam_spec.depth_range_m
            cal_status: Literal["calibrated", "sim_exact"] = (
                "calibrated" if cam_spec.calibration == "calibrated" else "sim_exact"
            )

        renderer = self._get_renderer(width, height, camera)
        shown = self._shown
        renderer.update_scene(shown, camera=cid)
        pixels = renderer.render()
        encoded = BytesIO()
        Image.fromarray(pixels).save(encoded, format="JPEG", quality=JPEG_QUALITY)
        image = CameraImage(
            kind="rgb",
            media_type="image/jpeg",
            width=width,
            height=height,
            clock_id="mujoco_sim",
            clock_epoch=world,
            capture_time_ns=str(round(shown.time * 1e9)),
            calibration=cal_status,
            focal_px=focal_px,
            principal_px=principal_px,
            camera_pose=Pose(frame_id="world", position_m=cam_pos, orientation_xyzw=cam_xyzw),
        )
        frames = [Frame(image=image, data=encoded.getvalue())]
        if want_depth:
            renderer.enable_depth_rendering()
            try:
                renderer.update_scene(shown, camera=cid)
                depth_raw = np.asarray(renderer.render(), dtype=np.float32)
            finally:
                renderer.disable_depth_rendering()
            min_d, max_d = depth_range
            depth_clean = np.where(
                np.isfinite(depth_raw) & (depth_raw >= min_d) & (depth_raw <= max_d),
                depth_raw,
                0.0,
            ).astype(np.float32)
            depth_buf = BytesIO()
            np.save(depth_buf, depth_clean, allow_pickle=False)
            frames.append(
                Frame(
                    image=image.model_copy(update={"kind": "depth", "media_type": "application/x-npy"}),
                    data=depth_buf.getvalue(),
                )
            )
        return frames

    def close(self) -> None:
        def free() -> None:
            for renderer in self._renderers.values():
                renderer.close()
            self._renderers.clear()

        self._render_thread.submit(free)
        self._render_thread.shutdown()
