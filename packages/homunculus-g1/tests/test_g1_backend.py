"""End-to-end verification tests for `homunculus-g1` (Unitree G1 EDU + dual Dex3-1 + D435i head camera)."""

from __future__ import annotations

import io
import json
import math
from collections.abc import AsyncIterator, Iterator
from contextlib import asynccontextmanager, contextmanager
from pathlib import Path
from typing import Any

import anyio
import httpx
import mujoco
import numpy as np
from homunculus_g1.backend import G1Backend
from homunculus_g1.controller import HAND_JOINTS
from homunculus_g1.locomotion import POLICY_DIR
from homunculus_g1.onnx_graph import OnnxGraph
from homunculus_g1.scene_attach import D435_PITCH_DOWN_RAD, D435_POS_TORSO_M

from homunculus.cameras import CameraRig, CameraSpec
from homunculus.journal import Journal
from homunculus.models import (
    TERMINAL_GOAL_STATES,
    Authority,
    BaseVelocityGoal,
    BaseVelocityTarget,
    Goal,
    GoalSubmit,
    HandPostureGoal,
    ServiceLimits,
    SessionOpen,
    StreamOpen,
    StreamUpdate,
    ToolPoseDelta,
    ToolPoseGoal,
)
from homunculus.runtime import Principal, Runtime
from homunculus.server import load_backends
from homunculus.smooth import JointSmoothGoal
from homunculus.studio_host import ManualClock, StudioHost


@contextmanager
def _stepped_g1_runtime(
    tmp_path: Path,
    **backend_kwargs: Any,
) -> Iterator[tuple[G1Backend, Runtime, Principal, str, str]]:
    tmp_path.mkdir(parents=True, exist_ok=True)
    clock = ManualClock()
    backend = G1Backend(clock, clock_mode="stepped", **backend_kwargs)
    with backend, Journal(tmp_path / "journal.sqlite", "test-boot") as journal:
        rt = Runtime("g1", backend, journal, boot_id="test-boot", clock=clock, limits=ServiceLimits())
        rt.tick()
        client = Principal("test-client")
        desc = rt.describe()
        session = rt.open_session(
            client,
            SessionOpen(request_id="sess-1", context_id=desc.context_id, lifetime_wall_s=3600.0),
        )
        yield backend, rt, client, session.session_id, desc.context_id


def _run_goal(
    backend: G1Backend,
    rt: Runtime,
    client: Principal,
    session_id: str,
    context_id: str,
    action: Any,
    *,
    req_id: str,
    max_sim_s: float = 12.0,
) -> Goal:
    assert isinstance(backend.clock, ManualClock)
    submitted = rt.submit_goal(
        client,
        GoalSubmit(
            request_id=req_id,
            session_id=session_id,
            context_id=context_id,
            action=action,
            max_wall_s=60.0,
        ),
    )
    dt = rt.period_s
    steps = round(max_sim_s / dt)
    for _ in range(steps):
        backend.clock.advance(dt)
        rt.tick()
        goal = rt.goal(submitted.goal_id)
        if goal.state in TERMINAL_GOAL_STATES:
            # Brief settle ticks so stopped flags update cleanly.
            for _ in range(15):
                backend.clock.advance(dt)
                rt.tick()
            return goal
    return rt.goal(submitted.goal_id)


def test_onnx_graph_balance_and_walk_deterministic() -> None:
    rng = np.random.default_rng(42)
    sample_obs = rng.standard_normal((1, 516)).astype(np.float32) * 0.1
    for mode in ("Balance", "Walk"):
        graph = OnnxGraph(POLICY_DIR / f"GR00T-WholeBodyControl-{mode}.onnx")
        out1 = graph.run(sample_obs)
        out2 = graph.run(sample_obs)
        assert out1.shape == (1, 15)
        assert out1.dtype == np.float32
        assert np.all(np.isfinite(out1))
        assert np.array_equal(out1, out2)


def test_g1_idle_balance_and_singular_d435_head_camera() -> None:
    backends = load_backends("g1", {"clock_mode": "stepped", "authoring": "true"})
    assert list(backends) == ["g1"]
    backend = backends["g1"]
    assert isinstance(backend, G1Backend)
    assert isinstance(backend, StudioHost)
    assert isinstance(backend.clock, ManualClock)

    with backend:
        facts = backend.describe()
        robot_cams = [s.id for s in facts.sensors if s.kind == "camera"]
        spectator_cams = [s.id for s in facts.sensors if s.kind == "spectator_camera"]
        assert robot_cams == ["head"]
        assert spectator_cams == ["overview"]
        assert "overview" not in facts.frames

        # Stand idle for 2.0 s under real 50 Hz GR00T-WBC Balance.
        fb = backend.advance()
        for _ in range(100):
            backend.clock.advance(0.02)
            fb = backend.advance()
        base = fb.samples["base"].values
        assert not base["fallen"]
        assert base["support"]["stable"] is True
        assert base["support"]["upright"] > 0.98
        assert base["support"]["foot_normal_force_N"]["left"] > 80.0
        assert base["support"]["foot_normal_force_N"]["right"] > 80.0
        assert 0.70 < base["pelvis_height_m"] < 0.80

        assert "overview" not in {tf.child for tf in fb.transforms}
        assert {"head", "left_tool", "right_tool"} <= {tf.child for tf in fb.transforms}

        # Verify singular RealSense D435i `head` camera mount, intrinsics, RGB JPEG, and aligned metric depth.
        cam_meta = next(c for c in backend.studio_cameras()["cameras"] if c["name"] == "head")
        assert cam_meta["parent_frame"] == "torso_link"
        assert np.allclose(cam_meta["position_m"], D435_POS_TORSO_M, atol=1e-5)
        assert cam_meta["resolution"] == [848, 480]
        assert 67.0 < cam_meta["fovx_deg"] < 71.5
        assert 41.0 < cam_meta["fovy_deg"] < 44.0

        # Check optical +Z forward axis in torso frame points forward and downward at ~47.6 deg.
        from homunculus.kinematics import quat_to_mat

        rot = np.asarray(quat_to_mat(cam_meta["orientation_xyzw"]), dtype=np.float64)
        z_fwd = rot[:, 2]
        assert math.isclose(float(z_fwd[0]), math.cos(D435_PITCH_DOWN_RAD), abs_tol=1e-4)
        assert math.isclose(float(z_fwd[1]), 0.0, abs_tol=1e-4)
        assert math.isclose(float(z_fwd[2]), -math.sin(D435_PITCH_DOWN_RAD), abs_tol=1e-4)

        frames = backend.capture("head")
        assert len(frames) == 2
        rgb_frame, depth_frame = frames
        assert rgb_frame.image.kind == "rgb"
        assert rgb_frame.image.width == 848 and rgb_frame.image.height == 480
        assert len(rgb_frame.data) > 5000
        assert depth_frame.image.kind == "depth"
        depth_arr = np.load(io.BytesIO(depth_frame.data), allow_pickle=False)
        assert depth_arr.shape == (480, 848)
        valid = depth_arr[depth_arr > 0.0]
        assert valid.size > 0.8 * depth_arr.size
        assert 0.5 < float(valid.min()) < 2.0


def test_g1_walk_goal_and_hands_follow_base(tmp_path: Path) -> None:
    with _stepped_g1_runtime(tmp_path / "walk", hands_follow_base=True) as (backend, rt, client, sess, ctx):
        obs0 = rt.observe()
        x0 = obs0.samples["base"].values["positions"]["x_m"]
        lh0 = obs0.samples["left_arm"].values["tool"]["position_m"][0]
        rh0 = obs0.samples["right_arm"].values["tool"]["position_m"][0]

        goal = _run_goal(
            backend,
            rt,
            client,
            sess,
            ctx,
            BaseVelocityGoal(
                profile="base.planar_velocity/1",
                target="base",
                forward_m_s=0.30,
                left_m_s=0.0,
                yaw_rate_rad_s=0.0,
                duration_s=1.8,
            ),
            req_id="walk-1",
            max_sim_s=8.0,
        )
        assert goal.state == "succeeded", goal

        obs1 = rt.observe()
        base1 = obs1.samples["base"].values
        dx = base1["positions"]["x_m"] - x0
        dlh = obs1.samples["left_arm"].values["tool"]["position_m"][0] - lh0
        drh = obs1.samples["right_arm"].values["tool"]["position_m"][0] - rh0
        assert dx > 0.25, f"expected >0.25 m forward displacement, got {dx:.3f}"
        assert abs(dlh - dx) < 0.08, f"left hand did not follow base: dx={dx:.3f}, dlh={dlh:.3f}"
        assert abs(drh - dx) < 0.08, f"right hand did not follow base: dx={dx:.3f}, drh={drh:.3f}"
        assert not base1["fallen"]
        assert base1["support"]["stable"] is True


def test_g1_base_velocity_stream(tmp_path: Path) -> None:
    with _stepped_g1_runtime(tmp_path / "stream") as (backend, rt, client, sess, ctx):
        assert isinstance(backend.clock, ManualClock)
        obs0 = rt.observe()
        x0 = obs0.samples["base"].values["positions"]["x_m"]
        opened = rt.open_stream(
            client,
            StreamOpen(
                request_id="stream-open",
                session_id=sess,
                context_id=ctx,
                basis_observation_id=obs0.observation_id,
                profile="base.planar_velocity/1",
                target="base",
                update_validity_wall_s=0.5,
                initial_target=BaseVelocityTarget(forward_m_s=0.25, left_m_s=0.0, yaw_rate_rad_s=0.0),
            ),
        )
        for idx in range(7):
            for _ in range(10):
                backend.clock.advance(0.02)
                rt.tick()
            obs_now = rt.observe()
            rt.update_stream(
                client,
                opened.stream_id,
                StreamUpdate(
                    session_id=sess,
                    context_id=ctx,
                    basis_observation_id=obs_now.observation_id,
                    sequence=idx + 1,
                    target=BaseVelocityTarget(forward_m_s=0.25, left_m_s=0.0, yaw_rate_rad_s=0.0),
                ),
            )
        rt.close_stream(client, opened.stream_id, Authority(session_id=sess, context_id=ctx))
        for _ in range(50):
            backend.clock.advance(0.02)
            rt.tick()
        obs1 = rt.observe()
        assert obs1.samples["base"].values["positions"]["x_m"] - x0 > 0.15
        assert not obs1.samples["base"].values["fallen"]


def test_g1_raise_and_lower_arm_with_neutral_wrist(tmp_path: Path) -> None:
    with _stepped_g1_runtime(tmp_path) as (backend, rt, client, sess, ctx):
        start_height = rt.observe().samples["right_arm"].values["tool"]["position_m"][2]
        for name, pitch in (("raise", -1.2), ("lower", 0.35)):
            positions = {
                "right_shoulder_pitch_joint": pitch,
                "right_shoulder_roll_joint": -0.30,
                "right_shoulder_yaw_joint": 0.0,
                "right_elbow_joint": 0.85,
                "right_wrist_roll_joint": 0.0,
                "right_wrist_pitch_joint": 0.0,
                "right_wrist_yaw_joint": 0.0,
            }
            goal = _run_goal(
                backend, rt, client, sess, ctx,
                JointSmoothGoal(profile="joints.smooth/1", target="right_arm", positions=positions),
                req_id=name,
            )
            assert goal.state == "succeeded", goal
            arm = rt.observe().samples["right_arm"].values
            for joint, target in positions.items():
                assert abs(arm["positions"][joint] - target) < 0.05
            height_change = arm["tool"]["position_m"][2] - start_height
            if name == "raise":
                assert height_change > 0.15
            else:
                assert abs(height_change) < 0.03


def test_g1_dual_arms_bimanual_and_dual_dex3_hands(tmp_path: Path) -> None:
    with _stepped_g1_runtime(tmp_path / "manip") as (backend, rt, client, sess, ctx):
        # 1. Close AND open BOTH left and right Dex3-1 hands via hand.posture/1.
        for side in ("left", "right"):
            g_close = _run_goal(
                backend,
                rt,
                client,
                sess,
                ctx,
                HandPostureGoal(profile="hand.posture/1", target=f"{side}_hand", posture="closed"),
                req_id=f"close-{side}",
                max_sim_s=5.0,
            )
            assert g_close.state == "succeeded", (side, g_close)

        obs_closed = rt.observe()
        l_mid = obs_closed.samples["left_hand"].values["positions"]["left_hand_middle_0_joint"]
        r_mid = obs_closed.samples["right_hand"].values["positions"]["right_hand_middle_0_joint"]
        # Verify exact mirrored Dex3-1 sign polarity: left middle flexes negative, right flexes positive.
        assert l_mid < -0.9 and r_mid > 0.9

        for side in ("left", "right"):
            g_open = _run_goal(
                backend,
                rt,
                client,
                sess,
                ctx,
                HandPostureGoal(profile="hand.posture/1", target=f"{side}_hand", posture="open"),
                req_id=f"open-{side}",
                max_sim_s=5.0,
            )
            assert g_open.state == "succeeded", (side, g_open)

        # 2. Move left_hand and right_hand independently in `base_heading` frame.
        for side in ("left", "right"):
            g_arm = _run_goal(
                backend,
                rt,
                client,
                sess,
                ctx,
                ToolPoseGoal(
                    profile="tool.pose.linear/1",
                    target=f"{side}_hand",
                    frame_id="base_heading",
                    delta_pose=ToolPoseDelta(position_m=[0.07, 0.0, 0.05]),
                    speed_m_s=0.10,
                ),
                req_id=f"move-{side}",
                max_sim_s=6.0,
            )
            assert g_arm.state == "succeeded", (side, g_arm)

        # 3. Bimanual rigid carry (`both_hands`) lifting both hands together by +5 cm.
        obs_pre = rt.observe()
        lp0 = np.asarray(obs_pre.samples["left_arm"].values["tool"]["position_m"])
        rp0 = np.asarray(obs_pre.samples["right_arm"].values["tool"]["position_m"])
        sep0 = float(np.linalg.norm(lp0 - rp0))

        g_both = _run_goal(
            backend,
            rt,
            client,
            sess,
            ctx,
            ToolPoseGoal(
                profile="tool.pose.linear/1",
                target="both_hands",
                frame_id="world",
                delta_pose=ToolPoseDelta(position_m=[0.0, 0.0, 0.05]),
                speed_m_s=0.08,
            ),
            req_id="move-both",
            max_sim_s=6.0,
        )
        assert g_both.state == "succeeded", g_both

        obs_post = rt.observe()
        lp1 = np.asarray(obs_post.samples["left_arm"].values["tool"]["position_m"])
        rp1 = np.asarray(obs_post.samples["right_arm"].values["tool"]["position_m"])
        sep1 = float(np.linalg.norm(lp1 - rp1))
        assert lp1[2] - lp0[2] > 0.035
        assert rp1[2] - rp0[2] > 0.035
        assert abs(sep1 - sep0) < 0.025
        assert not obs_post.samples["base"].values["fallen"]


def test_g1_attach_standalone_scene_drop_zone_and_camera_overlay(tmp_path: Path) -> None:
    scene_dir = tmp_path / "factory_scene"
    scene_dir.mkdir()
    scene_xml = scene_dir / "scene.xml"
    scene_xml.write_text(
        """<mujoco model="factory_test_room">
  <compiler angle="radian"/>
  <option timestep="0.002"/>
  <worldbody>
    <light pos="1 1 3" dir="0 0 -1" diffuse="0.8 0.8 0.8"/>
    <geom name="room_floor" type="plane" size="10 10 0.1" rgba="0.7 0.7 0.7 1" contype="1" conaffinity="15"/>
    <body name="workbench" pos="1.2 0.35 0.0">
      <geom name="bench_top" type="box" pos="0 0 0.75" size="0.5 0.3 0.03"
            rgba="0.5 0.35 0.2 1" contype="1" conaffinity="15"/>
    </body>
    <body name="target_block" pos="1.2 0.25 0.81">
      <freejoint name="target_block_joint"/>
      <geom name="block_geom" type="box" size="0.03 0.03 0.03" mass="0.2"
            rgba="0.85 0.15 0.15 1" contype="2" conaffinity="15"/>
    </body>
  </worldbody>
</mujoco>
""",
        encoding="utf-8",
    )
    (scene_dir / "scene_plan.json").write_text(
        json.dumps(
            {
                "scene_id": "factory_test_room",
                "robot_drop_zones": [{"name": "main_drop", "center_xy": [1.2, -0.45], "facing_yaw_deg": 90.0}],
            }
        ),
        encoding="utf-8",
    )

    overlay = CameraRig(
        version=1,
        replace=False,
        cameras={
            "left_wrist": CameraSpec(
                role="robot",
                parent_frame="left_wrist_yaw_link",
                pos_m=[0.04, 0.0, -0.035],
                euler_deg=[0.0, 0.0, 0.0],
                resolution=[320, 240],
                fovy_deg=70.0,
                depth=False,
            )
        },
    )

    tmp_path.mkdir(parents=True, exist_ok=True)
    clock = ManualClock()
    backend = G1Backend(clock, scene=scene_xml, cameras=overlay, clock_mode="stepped", authoring=True)
    with backend:
        facts = backend.describe()
        robot_cams = sorted(s.id for s in facts.sensors if s.kind == "camera")
        assert robot_cams == ["head", "left_wrist"]

        fb = backend.advance()
        for _ in range(50):
            clock.advance(0.02)
            fb = backend.advance()
        pos = fb.samples["base"].values["positions"]
        assert abs(pos["x_m"] - 1.2) < 0.08
        assert abs(pos["y_m"] - (-0.45)) < 0.08
        assert abs(pos["yaw_rad"] - math.pi / 2) < 0.15
        assert fb.samples["base"].values["support"]["stable"] is True

        vis = backend.studio_check_visibility([1.2, 0.25, 0.81])
        head_vis = next(v for v in vis if v["camera"] == "head")
        assert head_vis["in_front"] is True
        assert len(backend.capture("head")) == 2
        assert len(backend.capture("left_wrist")) == 1


def test_g1_studio_host_preview_snapshot_and_session_api(tmp_path: Path) -> None:
    from homunculus_studio.server import create_app
    from homunculus_studio.session import LocalLaunch, StudioSession

    @asynccontextmanager
    async def _client(session: StudioSession) -> AsyncIterator[httpx.AsyncClient]:
        app = create_app(session)
        with session:
            transport = httpx.ASGITransport(app=app)
            async with httpx.AsyncClient(transport=transport, base_url="http://studio") as client:
                yield client

    async def run() -> None:
        session = StudioSession(
            LocalLaunch(backend="g1", clock_mode="stepped"),
            studio_root=tmp_path / "studio",
            session_id="test_g1_studio",
        )
        async with _client(session) as client:
            boot = (await client.get("/api/bootstrap")).json()
            assert boot["description"]["robot_id"] == "g1"
            assert boot["capabilities"]["has_3d_scene"] is True
            assert boot["capabilities"]["has_preview_ik"] is True
            assert boot["capabilities"]["has_checkpoints"] is True
            assert boot["capabilities"]["has_cameras"] is True
            assert boot["capabilities"]["clock_mode"] == "stepped"

            scene_resp = await client.get("/api/scene")
            assert scene_resp.status_code == 200
            assert scene_resp.json()["n_visual"] > 20
            assert (await client.get("/api/meshes.bin")).status_code == 200

            cams_resp = (await client.get("/api/cameras")).json()
            cam_names = [c["name"] for c in cams_resp["cameras"]]
            assert "head" in cam_names and "overview" in cam_names
            assert cams_resp["free_slots"] == 8

            # Non-mutating kinematic IK preview on right_hand.
            rh_pose = boot["observation"]["samples"]["right_arm"]["values"]["tool"]
            target_pos = [rh_pose["position_m"][0] + 0.06, rh_pose["position_m"][1], rh_pose["position_m"][2] + 0.05]
            prev = await client.post(
                "/api/preview",
                json={"target": "right_hand", "position_m": target_pos},
            )
            assert prev.status_code == 200
            assert prev.json()["preview"]["reachable"] is True
            assert (await client.get("/api/bootstrap")).json()["sim_time_s"] == 0.0

            # Execute a real hand.posture/1 goal through Studio -> checkpoint n_0001 -> restore n_0000.
            exec_resp = await client.post(
                "/api/execute",
                json={"action": {"profile": "hand.posture/1", "target": "left_hand", "posture": "closed"}},
            )
            assert exec_resp.status_code == 200
            events = [json.loads(line) for line in exec_resp.text.splitlines() if line.strip()]
            done = [e for e in events if e["type"] == "done"][-1]
            assert done["goal"]["state"] == "succeeded"
            assert done["node"]["node_id"] == "n_0001"

            rest = await client.post("/api/restore", json={"node_id": "n_0000"})
            assert rest.status_code == 200
            assert (await client.get("/api/bootstrap")).json()["sim_time_s"] == 0.0

    anyio.run(run)


def test_g1_snapshot_restore_preserves_hand_and_body_state(tmp_path: Path) -> None:
    with _stepped_g1_runtime(tmp_path / "snap", authoring=True) as (backend, _rt, _c, _s, _ctx):
        assert isinstance(backend.clock, ManualClock)
        snap = backend.manage("studio.snapshot", {})
        dst0 = mujoco.MjData(backend.studio_model())
        backend.studio_copy_frame(dst0)

        backend._controller.set_finger_opening("left", 0.0)
        for _ in range(30):
            backend.clock.advance(0.02)
            backend.advance()

        backend.manage("studio.restore", {"snapshot_b64": snap["snapshot_b64"]})
        dst1 = mujoco.MjData(backend.studio_model())
        backend.studio_copy_frame(dst1)
        assert np.allclose(dst0.qpos, dst1.qpos, atol=1e-12)
        assert len(HAND_JOINTS["left"]) == 7 and len(HAND_JOINTS["right"]) == 7
