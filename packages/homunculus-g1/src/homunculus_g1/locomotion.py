"""50 Hz GR00T-WholeBodyControl bipedal balance and walk controller for Unitree G1 EDU.

Drives the 15 leg and waist torque actuators from real floating-base IMU angular velocity,
projected gravity, and 29-DOF body joint state. Zero root wrenches, skyhooks, or welds.
"""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from .onnx_graph import OnnxGraph

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
POLICY_DIR = ASSETS_DIR / "gr00t_wbc"

LEGS: tuple[str, ...] = tuple(
    f"{side}_{part}_joint"
    for side in ("left", "right")
    for part in ("hip_pitch", "hip_roll", "hip_yaw", "knee", "ankle_pitch", "ankle_roll")
)
WAIST: tuple[str, ...] = ("waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint")
ARMS: dict[str, tuple[str, ...]] = {
    side: tuple(
        f"{side}_{part}_joint"
        for part in (
            "shoulder_pitch",
            "shoulder_roll",
            "shoulder_yaw",
            "elbow",
            "wrist_roll",
            "wrist_pitch",
            "wrist_yaw",
        )
    )
    for side in ("left", "right")
}
BODY_JOINTS: tuple[str, ...] = (*LEGS, *WAIST, *ARMS["left"], *ARMS["right"])
LOWER_JOINTS: tuple[str, ...] = (*LEGS, *WAIST)

# Neutral standing arm posture (symmetric ready stance, clear of torso and hips).
LEFT_ARM_HOME = np.array([0.35, 0.30, 0.0, 0.85, 0.0, 0.0, 0.0], dtype=np.float64)
RIGHT_ARM_HOME = np.array([0.35, -0.30, 0.0, 0.85, 0.0, 0.0, 0.0], dtype=np.float64)
POLICY_DT = 0.02  # 50 Hz

# Cache parsed ONNX weights across backend instances in the same process.
_POLICY_CACHE: dict[str, OnnxGraph] = {}


def _load_policies() -> dict[str, OnnxGraph]:
    if not _POLICY_CACHE:
        for mode in ("Balance", "Walk"):
            _POLICY_CACHE[mode] = OnnxGraph(POLICY_DIR / f"GR00T-WholeBodyControl-{mode}.onnx")
    return _POLICY_CACHE


class Locomotion:
    """Pretrained 50 Hz GR00T-WBC lower-body torque controller."""

    def __init__(self, model: mujoco.MjModel, data: mujoco.MjData) -> None:
        self.model = model
        self.data = data
        cfg = json.loads((POLICY_DIR / "g1_gear_wbc.json").read_text(encoding="utf-8"))
        self.cfg = cfg

        default_lower = np.asarray(cfg["default_angles"], dtype=np.float64)
        self.home = np.concatenate([default_lower, LEFT_ARM_HOME, RIGHT_ARM_HOME])
        self.nominal = np.concatenate([default_lower, np.zeros(14, dtype=np.float64)])
        self.kp = np.asarray(cfg["kps"], dtype=np.float64)
        self.kd = np.asarray(cfg["kds"], dtype=np.float64)
        self.cmd_scale = np.asarray(cfg["cmd_scale"], dtype=np.float64)
        self.height_cmd = np.asarray([cfg["height_cmd"]], dtype=np.float64)
        self.rpy_cmd = np.asarray(cfg["rpy_cmd"], dtype=np.float64)
        self.ang_vel_scale = float(cfg["ang_vel_scale"])
        self.dof_pos_scale = float(cfg["dof_pos_scale"])
        self.dof_vel_scale = float(cfg["dof_vel_scale"])
        self.action_scale = float(cfg["action_scale"])
        self.history_len = int(cfg["obs_history_len"])

        self.q = np.array([int(model.joint(n).qposadr[0]) for n in BODY_JOINTS], dtype=np.intp)
        self.v = np.array([int(model.joint(n).dofadr[0]) for n in BODY_JOINTS], dtype=np.intp)
        self.a = np.array([int(model.actuator(n).id) for n in BODY_JOINTS], dtype=np.intp)
        self.base_q = int(model.joint("floating_base_joint").qposadr[0])
        self.base_v = int(model.joint("floating_base_joint").dofadr[0])
        self.pelvis_id = int(model.body("pelvis").id)

        self.policies = _load_policies()
        self.previous = np.zeros(15, dtype=np.float32)
        self.history = np.zeros((self.history_len, 86), dtype=np.float32)
        self.target = default_lower.copy()
        self.next_update = POLICY_DT
        self.mode = "Balance"

    def reset(self) -> None:
        self.previous.fill(0.0)
        self.history.fill(0.0)
        self.target = self.home[:15].copy()
        self.next_update = float(self.data.time) + POLICY_DT
        self.mode = "Balance"

    def update(self, command: Sequence[float] | np.ndarray) -> None:
        """Update 50 Hz policy target if due, then write lower-body PD torques to `data.ctrl`."""
        d = self.data
        if d.time + 1e-9 >= self.next_update:
            cmd = np.asarray(command, dtype=np.float64)
            pelvis_rot = d.xmat[self.pelvis_id].reshape(3, 3)
            proj_grav = pelvis_rot.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            obs = np.concatenate(
                [
                    cmd * self.cmd_scale,
                    self.height_cmd,
                    self.rpy_cmd,
                    d.qvel[self.base_v + 3 : self.base_v + 6] * self.ang_vel_scale,
                    proj_grav,
                    (d.qpos[self.q] - self.nominal) * self.dof_pos_scale,
                    d.qvel[self.v] * self.dof_vel_scale,
                    self.previous.astype(np.float64),
                ]
            ).astype(np.float32)
            self.history[:-1] = self.history[1:]
            self.history[-1] = obs
            self.mode = "Balance" if float(np.linalg.norm(cmd)) < 0.05 else "Walk"
            out = self.policies[self.mode].run(self.history.reshape(1, -1))
            self.previous = np.asarray(out[0], dtype=np.float32)
            self.target = self.nominal[:15] + self.action_scale * self.previous.astype(np.float64)
            self.next_update = float(d.time) + POLICY_DT

        q_lower = d.qpos[self.q[:15]]
        v_lower = d.qvel[self.v[:15]]
        d.ctrl[self.a[:15]] = self.kp * (self.target - q_lower) - self.kd * v_lower

    def snapshot(self) -> dict[str, Any]:
        return {
            "previous": self.previous.tolist(),
            "history": self.history.tolist(),
            "target": self.target.tolist(),
            "next_update": float(self.next_update),
            "mode": self.mode,
        }

    def restore(self, state: dict[str, Any]) -> None:
        self.previous = np.asarray(state["previous"], dtype=np.float32)
        self.history = np.asarray(state["history"], dtype=np.float32)
        self.target = np.asarray(state["target"], dtype=np.float64)
        self.next_update = float(state["next_update"])
        self.mode = str(state["mode"])
