"""Scene composition and MuJoCo MjSpec attachment for Unitree G1 EDU.

Supports:
  - Standalone empty studio floor room (when `scene=None`)
  - Attaching G1 EDU into any standalone MuJoCo `scene.xml` (e.g. `mujoco-env-factory` outputs)
  - Automatic spawn placement from sibling `scene_plan.json` -> `robot_drop_zones[0]` when `spawn` is omitted
  - Singular real built-in Intel RealSense D435i `head` camera at exact `unitree_ros` `d435_joint` extrinsic
  - Optional `--cameras cameras.toml` rig overlay and Studio dynamic camera slots
"""

from __future__ import annotations

import hashlib
import json
import math
import os
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import mujoco
import numpy as np

from homunculus.cameras import (
    CameraRig,
    CameraSpec,
    ResolvedCamera,
    apply_cameras_to_spec,
    resolve_camera,
)
from homunculus.kinematics import mat3_to_xyzw
from homunculus.runtime import StartupError
from homunculus.studio_host import STUDIO_CAMERA_SLOT_PREFIX

from .locomotion import BODY_JOINTS, LEFT_ARM_HOME, RIGHT_ARM_HOME

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
G1_XML_PATH = ASSETS_DIR / "unitree_g1" / "g1_edu_29dof_dex3.xml"
POLICY_DIR = ASSETS_DIR / "gr00t_wbc"

# Official unitree_ros (g1_29dof.urdf) `d435_joint` mounting on `torso_link`.
D435_POS_TORSO_M: tuple[float, float, float] = (0.0576235, 0.01753, 0.42987)
D435_PITCH_DOWN_RAD: float = 0.8307767239493009  # 47.60 deg downward tilt

STUDIO_CAMERA_SLOTS = 8
DEFAULT_TIMESTEP_S = 0.002

_DEFAULT_ROOM_XML = """<mujoco model="g1_edu_studio">
  <compiler angle="radian" autolimits="true"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic"
          impratio="10" iterations="80" noslip_iterations="3" tolerance="1e-10"/>
  <visual>
    <global offwidth="1280" offheight="960"/>
    <quality shadowsize="4096" offsamples="4"/>
    <headlight ambient="0.22 0.22 0.24" diffuse="0.18 0.18 0.20" specular="0.10 0.10 0.10"/>
    <map znear="0.01" zfar="30" haze="0.12"/>
    <rgba haze="0.86 0.89 0.93 1"/>
  </visual>
  <statistic center="0 0 0.9" extent="3.5"/>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.82 0.88 0.96" rgb2="0.45 0.55 0.68" width="256" height="256"/>
    <texture name="studio_grid_tex" type="2d" builtin="checker"
             rgb1="0.78 0.77 0.74" rgb2="0.70 0.69 0.66"
             width="512" height="512" mark="edge" markrgb="0.55 0.55 0.54"/>
    <material name="studio_floor_mat" texture="studio_grid_tex" texrepeat="20 20"
              texuniform="true" roughness="0.72" specular="0.12"/>
  </asset>
  <worldbody>
    <light name="studio_key" pos="2.5 -2.2 4.2" dir="-0.5 0.45 -0.85"
           diffuse="0.78 0.76 0.72" specular="0.25 0.25 0.25" castshadow="true"/>
    <light name="studio_fill" pos="-2.8 2.4 3.4" dir="0.55 -0.45 -0.70"
           diffuse="0.34 0.36 0.40" specular="0.08 0.08 0.08" castshadow="false"/>
    <geom name="studio_floor" type="plane" size="25 25 0.1" material="studio_floor_mat"
          contype="1" conaffinity="15" friction="1.0 0.005 0.0001"
          solref="0.004 1" solimp="0.99 0.999 0.0001" condim="4"/>
  </worldbody>
</mujoco>
"""


def d435_head_optical_orientation_xyzw() -> list[float]:
    """Canonical optical-frame (`+X` right, `+Y` down, `+Z` forward) quaternion in `torso_link`."""
    s = math.sin(D435_PITCH_DOWN_RAD)
    c = math.cos(D435_PITCH_DOWN_RAD)
    # Columns are optical +X (right), +Y (down), +Z (forward) in torso_link (+X fwd, +Y left, +Z up).
    rot = [
        [0.0, -s, c],
        [-1.0, 0.0, 0.0],
        [0.0, -c, -s],
    ]
    return mat3_to_xyzw(rot)


def default_g1_cameras(spawn_xy_yaw: tuple[float, float, float]) -> CameraRig:
    """Default G1 EDU camera rig: singular real RealSense D435i `head` + rear-3/4 `overview` spectator."""
    sx, sy, syaw = spawn_xy_yaw
    # Place spectator behind and slightly right of G1 looking over its shoulder into the workspace ahead,
    # avoiding machines, benches, or walls directly in front of the spawn point.
    angle = syaw + math.pi - 0.55
    cam_pos = [round(sx + 1.85 * math.cos(angle), 4), round(sy + 1.85 * math.sin(angle), 4), 1.62]
    look_at = [round(sx + 0.35 * math.cos(syaw), 4), round(sy + 0.35 * math.sin(syaw), 4), 0.90]
    return CameraRig(
        version=1,
        replace=False,
        cameras={
            "head": CameraSpec(
                role="robot",
                parent_frame="torso_link",
                pos_m=list(D435_POS_TORSO_M),
                orientation_xyzw=d435_head_optical_orientation_xyzw(),
                preset="realsense_d435i_color",
                resolution=[848, 480],
                depth=True,
                depth_range_m=[0.20, 4.0],
            ),
            "overview": CameraSpec(
                role="spectator",
                parent_frame="world",
                pos_m=cam_pos,
                look_at_m=look_at,
                resolution=[640, 480],
                fovy_deg=50.0,
                depth=False,
            ),
        },
    )


def resolve_unitree_g1_mesh_dir() -> Path:
    """Locate the 49 Unitree G1 + Dex3-1 STL meshes (env override or `mujoco_menagerie`)."""
    env_override = os.environ.get("HOMUNCULUS_G1_MESH_DIR")
    if env_override:
        p = Path(env_override).expanduser().resolve()
        if (p / "pelvis.STL").is_file():
            return p
        raise StartupError(f"HOMUNCULUS_G1_MESH_DIR={p} does not contain pelvis.STL")
    try:
        import mujoco_menagerie
    except ImportError as error:
        raise StartupError(
            "homunculus-g1 requires `mujoco-menagerie` (or HOMUNCULUS_G1_MESH_DIR) for Unitree G1 STL meshes"
        ) from error
    try:
        menagerie_dir = Path(mujoco_menagerie.get("unitree_g1").path()) / "assets"
    except Exception as error:
        raise StartupError(f"failed to fetch unitree_g1 meshes from mujoco_menagerie: {error}") from error
    if not (menagerie_dir / "pelvis.STL").is_file():
        raise StartupError(f"mujoco_menagerie unitree_g1 assets missing pelvis.STL at {menagerie_dir}")
    return menagerie_dir


def resolve_spawn_from_scene_plan(scene: Path | None) -> tuple[float, float, float, float] | None:
    """Read `(x, y, yaw_rad, floor_z)` from sibling `scene_plan.json` `robot_drop_zones[0]` if present."""
    if scene is None:
        return None
    plan_path = scene.parent / "scene_plan.json"
    if not plan_path.is_file():
        return None
    try:
        plan = json.loads(plan_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    zones = plan.get("robot_drop_zones")
    if not isinstance(zones, list) or not zones:
        return None
    first = zones[0]
    if not isinstance(first, dict):
        return None
    xy = first.get("center_xy")
    if not isinstance(xy, list) or len(xy) < 2:
        return None
    yaw_deg = float(first.get("facing_yaw_deg", 0.0))
    floor_z = float(first.get("floor_z", 0.0))
    return float(xy[0]), float(xy[1]), math.radians(yaw_deg), floor_z


def parse_spawn_option(spawn: str | Sequence[float] | None) -> tuple[float, float, float] | None:
    """Parse `spawn='x y'` or `spawn='x y yaw_deg'` into `(x_m, y_m, yaw_rad)`."""
    if spawn is None:
        return None
    if isinstance(spawn, str):
        parts = [p for p in spawn.replace(",", " ").split() if p]
        try:
            vals = [float(p) for p in parts]
        except ValueError:
            raise StartupError(f"spawn={spawn!r} must be 'x y' or 'x y yaw_deg'") from None
    else:
        vals = [float(v) for v in spawn]
    if len(vals) == 2:
        x, y, yaw_rad = vals[0], vals[1], 0.0
    elif len(vals) == 3:
        x, y, yaw_rad = vals[0], vals[1], math.radians(vals[2])
    else:
        raise StartupError(f"spawn requires 2 (x y) or 3 (x y yaw_deg) numbers, got {spawn!r}")
    if not all(math.isfinite(v) for v in (x, y, yaw_rad)):
        raise StartupError(f"spawn contains non-finite value: {spawn!r}")
    return x, y, yaw_rad


def _compute_standing_pelvis_z(model: mujoco.MjModel, floor_z: float = 0.0) -> float:
    """Compute pelvis Z so the lowest foot capsule rests cleanly tangent to `floor_z` at home stance."""
    cfg = json.loads((POLICY_DIR / "g1_gear_wbc.json").read_text(encoding="utf-8"))
    home = np.concatenate([np.asarray(cfg["default_angles"], dtype=np.float64), LEFT_ARM_HOME, RIGHT_ARM_HOME])
    data = mujoco.MjData(model)
    base_q = int(model.joint("floating_base_joint").qposadr[0])
    data.qpos[base_q : base_q + 3] = [0.0, 0.0, 0.80]
    data.qpos[base_q + 3 : base_q + 7] = [1.0, 0.0, 0.0, 0.0]
    for name, val in zip(BODY_JOINTS, home, strict=True):
        data.qpos[int(model.joint(name).qposadr[0])] = float(val)
    mujoco.mj_kinematics(model, data)

    left_bid = int(model.body("left_ankle_roll_link").id)
    right_bid = int(model.body("right_ankle_roll_link").id)
    lowest_z = float("inf")
    for gid in range(model.ngeom):
        if int(model.geom_bodyid[gid]) not in (left_bid, right_bid):
            continue
        if model.geom_group[gid] != 3:
            continue
        # Foot colliders are horizontal capsules of radius `size[0]` centered at `geom_xpos[gid, 2]`.
        radius = float(model.geom_size[gid, 0])
        lowest_z = min(lowest_z, float(data.geom_xpos[gid, 2]) - radius)

    if not math.isfinite(lowest_z):
        return floor_z + 0.793
    # Add 2 mm clearance so initial contact settles softly under Balance without floor bounce impulse.
    return float(0.80 - lowest_z + floor_z + 0.002)


@dataclass(frozen=True)
class CompiledG1Scene:
    model: mujoco.MjModel
    resolved_cameras: dict[str, ResolvedCamera]
    replaced_cameras: bool
    revisions: dict[str, str]
    scene_sha256: str
    spawn_xyz_yaw: tuple[float, float, float, float]


def _apply_rig_across_specs(
    root_spec: mujoco.MjSpec,
    attached_spec: mujoco.MjSpec,
    rig: CameraRig,
    *,
    base_robot_cameras: Sequence[str],
) -> dict[str, ResolvedCamera]:
    """Apply a CameraRig whose cameras mount on `root_spec` (G1/world) or `attached_spec` (scene bodies)."""
    if rig.replace:
        for spec in (root_spec, attached_spec):
            for cam in list(spec.cameras):
                spec.delete(cam)

    root_cams: dict[str, CameraSpec] = {}
    attached_cams: dict[str, CameraSpec] = {}
    for cname, cspec in rig.cameras.items():
        on_attached = (
            cspec.parent_frame != "world"
            and root_spec.body(cspec.parent_frame) is None
            and attached_spec.body(cspec.parent_frame) is not None
        )
        if on_attached:
            attached_cams[cname] = cspec
        else:
            root_cams[cname] = cspec

    resolved: dict[str, ResolvedCamera] = {}
    if root_cams:
        resolved.update(
            apply_cameras_to_spec(
                root_spec,
                CameraRig(version=1, replace=False, cameras=root_cams),
                base_robot_cameras=base_robot_cameras,
            )
        )
    if attached_cams:
        resolved.update(
            apply_cameras_to_spec(
                attached_spec,
                CameraRig(version=1, replace=False, cameras=attached_cams),
                base_robot_cameras=base_robot_cameras,
            )
        )
    return resolved


def build_g1_model(
    *,
    scene: Path | None = None,
    spawn: tuple[float, float, float] | None = None,
    floor_z: float | None = None,
    camera_overlay: CameraRig | None = None,
    authoring: bool = False,
) -> CompiledG1Scene:
    """Compile Unitree G1 EDU (dual Dex3-1 + RealSense D435i `head`) standalone or inside `scene`."""
    mesh_dir = resolve_unitree_g1_mesh_dir()

    if scene is not None:
        scene = scene.expanduser().resolve()
        if not scene.is_file():
            raise StartupError(f"scene file does not exist: {scene}")
        try:
            scene_spec = mujoco.MjSpec.from_file(str(scene))
        except Exception as error:
            raise StartupError(f"cannot load scene MJCF {scene}: {error}") from error
    else:
        scene_spec = mujoco.MjSpec.from_string(_DEFAULT_ROOM_XML)

    # Resolve spawn & floor_z (explicit option > sibling scene_plan.json robot_drop_zones[0] > origin).
    plan_drop = resolve_spawn_from_scene_plan(scene)
    if spawn is not None:
        xy_yaw = spawn
    elif plan_drop is not None:
        xy_yaw = (plan_drop[0], plan_drop[1], plan_drop[2])
    else:
        xy_yaw = (0.0, 0.0, 0.0)
    resolved_floor_z = floor_z if floor_z is not None else (plan_drop[3] if plan_drop is not None else 0.0)

    # Load G1 spec and rewrite mesh paths to absolute menagerie paths so MjSpec.attach works from any scene folder.
    try:
        g1_spec = mujoco.MjSpec.from_file(str(G1_XML_PATH))
    except Exception as error:
        raise StartupError(f"cannot load bundled G1 MJCF {G1_XML_PATH}: {error}") from error
    for mesh in g1_spec.meshes:
        if mesh.file and not Path(mesh.file).is_absolute():
            mesh.file = str((mesh_dir / mesh.file).resolve())

    if scene_spec.body("pelvis") is not None:
        raise StartupError(f"scene {scene} already contains a body named 'pelvis'; pass a standalone environment XML")

    # Apply G1's singular built-in D435i `head` camera + `overview` spectator camera before attach.
    # Cameras mounted on G1 links or `world` live on `g1_spec`; cameras mounted on scene bodies live on `scene_spec`.
    base_rig = default_g1_cameras(xy_yaw)
    resolved_cameras = _apply_rig_across_specs(g1_spec, scene_spec, base_rig, base_robot_cameras=["head"])
    replaced_any = False
    if camera_overlay is not None:
        overlay_resolved = _apply_rig_across_specs(
            g1_spec,
            scene_spec,
            camera_overlay,
            base_robot_cameras=["head"],
        )
        if camera_overlay.replace:
            resolved_cameras = overlay_resolved
            replaced_any = True
        else:
            resolved_cameras.update(overlay_resolved)

    # Copy scene visual settings (headlight, haze, clip planes, shadow quality) onto root g1_spec.
    g1_spec.visual.headlight.active = scene_spec.visual.headlight.active
    g1_spec.visual.headlight.ambient = scene_spec.visual.headlight.ambient
    g1_spec.visual.headlight.diffuse = scene_spec.visual.headlight.diffuse
    g1_spec.visual.headlight.specular = scene_spec.visual.headlight.specular
    g1_spec.visual.map.znear = scene_spec.visual.map.znear
    g1_spec.visual.map.zfar = scene_spec.visual.map.zfar
    g1_spec.visual.map.haze = scene_spec.visual.map.haze
    g1_spec.visual.rgba.haze = scene_spec.visual.rgba.haze
    g1_spec.visual.quality.shadowsize = max(int(scene_spec.visual.quality.shadowsize), 4096)
    g1_spec.visual.quality.offsamples = max(int(scene_spec.visual.quality.offsamples), 4)
    g1_spec.visual.global_.offwidth = max(int(scene_spec.visual.global_.offwidth), 1280)
    g1_spec.visual.global_.offheight = max(int(scene_spec.visual.global_.offheight), 960)

    # Sync solver, integrator, and memory onto root g1_spec BEFORE attach so MuJoCo emits zero attach
    # conflict warnings and MuJoCo 4.x Track-A `<flexcomp>` scenes (`integrator="discrete"`) compile cleanly.
    scene_dt = float(scene_spec.option.timestep)
    g1_spec.option.timestep = scene_dt if 0.0 < scene_dt <= 0.005 else DEFAULT_TIMESTEP_S
    if scene_spec.option.integrator == mujoco.mjtIntegrator.mjINT_DISCRETE:
        g1_spec.option.integrator = mujoco.mjtIntegrator.mjINT_DISCRETE
        g1_spec.option.noslip_iterations = int(scene_spec.option.noslip_iterations)
        if scene_spec.option.tolerance > 0.0:
            g1_spec.option.tolerance = float(scene_spec.option.tolerance)
    else:
        g1_spec.option.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        if scene_spec.option.tolerance > 0.0:
            g1_spec.option.tolerance = min(float(g1_spec.option.tolerance), float(scene_spec.option.tolerance))
    g1_spec.option.cone = mujoco.mjtCone.mjCONE_ELLIPTIC
    g1_spec.option.solver = scene_spec.option.solver
    g1_spec.option.impratio = max(float(scene_spec.option.impratio), 10.0)
    g1_spec.option.iterations = max(int(scene_spec.option.iterations), 80)
    g1_spec.option.enableflags = int(g1_spec.option.enableflags) | int(scene_spec.option.enableflags)
    if int(scene_spec.memory) > int(g1_spec.memory):
        g1_spec.memory = int(scene_spec.memory)

    # Keep scene_spec aligned with root before attach to avoid spurious parent/child policy warnings.
    scene_spec.option.timestep = g1_spec.option.timestep
    scene_spec.option.integrator = g1_spec.option.integrator
    scene_spec.option.cone = g1_spec.option.cone
    scene_spec.option.solver = g1_spec.option.solver
    scene_spec.option.impratio = g1_spec.option.impratio
    scene_spec.option.iterations = g1_spec.option.iterations
    scene_spec.option.noslip_iterations = g1_spec.option.noslip_iterations
    scene_spec.option.tolerance = g1_spec.option.tolerance
    scene_spec.memory = g1_spec.memory

    # Attach environment onto G1 with `env_` prefix (matching `homunculus.backends.mujoco`), keeping G1 names
    # clean and unprefixed with zero MuJoCo attach warnings.
    attach_frame = g1_spec.worldbody.add_frame()
    g1_spec.attach(scene_spec, prefix="env_", frame=attach_frame)

    if authoring:
        for slot_idx in range(STUDIO_CAMERA_SLOTS):
            g1_spec.worldbody.add_camera(
                name=f"{STUDIO_CAMERA_SLOT_PREFIX}{slot_idx}",
                pos=[xy_yaw[0] + 1.2, xy_yaw[1] - 1.2, 1.2],
                quat=[1.0, 0.0, 0.0, 0.0],
                fovy=58.0,
            )

    try:
        model = g1_spec.compile()
    except Exception as error:
        raise StartupError(f"failed to compile Unitree G1 EDU scene: {error}") from error

    pelvis_z = _compute_standing_pelvis_z(model, floor_z=resolved_floor_z)
    spawn_xyz_yaw = (xy_yaw[0], xy_yaw[1], pelvis_z, xy_yaw[2])

    # Compute stable content hash for Studio scene pack caching & checkpoint validation.
    digest = hashlib.sha256()
    digest.update(G1_XML_PATH.read_bytes())
    digest.update(str(mesh_dir.name).encode("utf-8"))
    if scene is not None:
        digest.update(scene.read_bytes())
    else:
        digest.update(_DEFAULT_ROOM_XML.encode("utf-8"))
    if camera_overlay is not None:
        digest.update(camera_overlay.model_dump_json().encode("utf-8"))
    digest.update(f"spawn={spawn_xyz_yaw}|authoring={authoring}".encode())
    scene_sha256 = digest.hexdigest()

    revisions: dict[str, str] = {
        "embodiment": "unitree_g1_edu_29dof_dex3",
        "locomotion_policy": "GR00T-WholeBodyControl",
        "head_camera": "realsense_d435i_torso_mount",
        "model_sha256": scene_sha256,
    }
    if scene is not None:
        revisions["scene"] = scene.name
        revisions["scene_path"] = str(scene)

    # Ensure every resolved camera also has its concrete ResolvedCamera entry.
    for cname, cam_spec in base_rig.cameras.items():
        if not replaced_any and cname not in resolved_cameras:
            resolved_cameras[cname] = resolve_camera(cname, cam_spec)

    return CompiledG1Scene(
        model=model,
        resolved_cameras=resolved_cameras,
        replaced_cameras=replaced_any,
        revisions=revisions,
        scene_sha256=scene_sha256,
        spawn_xyz_yaw=spawn_xyz_yaw,
    )
