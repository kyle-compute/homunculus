"""Whole-body Unitree G1 EDU motor controller: GR00T locomotion + dual-arm IK + dual Dex3-1 hands."""

from __future__ import annotations

import math
from collections.abc import Sequence
from typing import Any

import mujoco
import numpy as np

from .arm_ik import IK_DT, ArmIK
from .locomotion import ARMS, Locomotion

SIDES: tuple[str, str] = ("left", "right")

DEX3_PARTS: tuple[str, ...] = (
    "thumb_0",
    "thumb_1",
    "thumb_2",
    "index_0",
    "index_1",
    "middle_0",
    "middle_1",
)

HAND_JOINTS: dict[str, tuple[str, ...]] = {
    side: tuple(f"{side}_hand_{part}_joint" for part in DEX3_PARTS) for side in SIDES
}

# Calibrated Dex3-1 resting postures measured under slewed finger control (`1.8 rad/s`, empty hand).
# Left hand is the exact kinematic mirror in Y/Z joint polarity:
#   right: thumb_0 [-1.05,1.05], thumb_1 [-1.05,0.72], thumb_2 [-1.75,0], middle/index [0, 1.57/1.75]
#   left:  thumb_0 [-1.05,1.05], thumb_1 [-0.72,1.05], thumb_2 [0,1.75], middle/index [-1.57/-1.75, 0]
_RIGHT_POSTURE_PARTS: dict[str, dict[str, float]] = {
    "open": {
        "thumb_0": -0.554,
        "thumb_1": -0.158,
        "thumb_2": -0.001,
        "middle_0": 0.007,
        "middle_1": 0.001,
        "index_0": 0.008,
        "index_1": 0.001,
    },
    "open_50": {
        "thumb_0": -0.554,
        "thumb_1": -0.582,
        "thumb_2": -0.626,
        "middle_0": 0.548,
        "middle_1": 0.729,
        "index_0": 0.548,
        "index_1": 0.729,
    },
    "open_40": {
        "thumb_0": -0.554,
        "thumb_1": -0.662,
        "thumb_2": -0.754,
        "middle_0": 0.661,
        "middle_1": 0.873,
        "index_0": 0.661,
        "index_1": 0.873,
    },
    "open_30": {
        "thumb_0": -0.554,
        "thumb_1": -0.747,
        "thumb_2": -0.878,
        "middle_0": 0.772,
        "middle_1": 1.017,
        "index_0": 0.772,
        "index_1": 1.017,
    },
    "closed": {
        "thumb_0": -0.657,
        "thumb_1": -0.742,
        "thumb_2": -1.204,
        "middle_0": 1.099,
        "middle_1": 1.452,
        "index_0": 0.927,
        "index_1": 1.375,
    },
}

_LEFT_CLOSED_PARTS: dict[str, float] = {
    "thumb_0": -0.640,
    "thumb_1": 0.718,
    "thumb_2": 1.201,
    "middle_0": -1.099,
    "middle_1": -1.452,
    "index_0": -0.925,
    "index_1": -1.309,
}


def _mirror_to_left(right_parts: dict[str, float]) -> dict[str, float]:
    return {
        "thumb_0": right_parts["thumb_0"],
        "thumb_1": -right_parts["thumb_1"],
        "thumb_2": -right_parts["thumb_2"],
        "middle_0": -right_parts["middle_0"],
        "middle_1": -right_parts["middle_1"],
        "index_0": -right_parts["index_0"],
        "index_1": -right_parts["index_1"],
    }


HAND_POSTURES: dict[str, dict[str, dict[str, float]]] = {
    "right": {
        posture: {f"right_hand_{part}_joint": val for part, val in parts.items()}
        for posture, parts in _RIGHT_POSTURE_PARTS.items()
    },
    "left": {
        posture: {
            f"left_hand_{part}_joint": val
            for part, val in (_LEFT_CLOSED_PARTS if posture == "closed" else _mirror_to_left(parts)).items()
        }
        for posture, parts in _RIGHT_POSTURE_PARTS.items()
    },
}

POSTURE_OPENING: dict[str, float] = {
    "open": 1.0,
    "open_50": 0.5,
    "open_40": 0.4,
    "open_30": 0.3,
    "closed": 0.0,
}

# Arm gravity-compensated PD gains & Dex3-1 compliant finger PD gains (matching validated G1 tasks).
ARM_KP = 200.0
ARM_KD = 8.0
FINGER_KP = 6.0
FINGER_KD = 0.12


def finger_targets_for_opening(side: str, opening: float) -> dict[str, float]:
    """Map continuous opening in `[0, 1]` to mirrored 7-DOF Dex3-1 joint targets."""
    close = 1.0 - max(0.0, min(1.0, float(opening)))
    sign = 1.0 if side == "right" else -1.0
    parts = {
        "thumb_0": -0.55,
        "thumb_1": sign * -(0.15 + 0.85 * close),
        "thumb_2": sign * (-1.25 * close),
        "middle_0": sign * (1.10 * close),
        "middle_1": sign * (1.45 * close),
        "index_0": sign * (1.10 * close),
        "index_1": sign * (1.45 * close),
    }
    return {f"{side}_hand_{part}_joint": val for part, val in parts.items()}


class G1Controller:
    """Whole-body motor controller for Unitree G1 EDU with dual Dex3-1 hands."""

    def __init__(
        self,
        model: mujoco.MjModel,
        data: mujoco.MjData,
        *,
        spawn_xyz_yaw: tuple[float, float, float, float],
    ) -> None:
        self.model = model
        self.data = data
        self.spawn_xyz_yaw = spawn_xyz_yaw
        self.locomotion = Locomotion(model, data)
        self.ik = ArmIK(model)

        self.arm_q = self.ik.q
        self.arm_v = self.ik.v
        self.arm_a = {
            s: np.array([int(model.actuator(n).id) for n in names], dtype=np.intp) for s, names in ARMS.items()
        }
        self.hand_q = {
            s: np.array([int(model.joint(n).qposadr[0]) for n in HAND_JOINTS[s]], dtype=np.intp) for s in SIDES
        }
        self.hand_v = {
            s: np.array([int(model.joint(n).dofadr[0]) for n in HAND_JOINTS[s]], dtype=np.intp) for s in SIDES
        }
        self.hand_a = {
            s: np.array([int(model.actuator(n).id) for n in HAND_JOINTS[s]], dtype=np.intp) for s in SIDES
        }
        self.hand_low = {
            s: np.array([float(model.jnt_range[model.joint(n).id, 0]) for n in HAND_JOINTS[s]]) for s in SIDES
        }
        self.hand_high = {
            s: np.array([float(model.jnt_range[model.joint(n).id, 1]) for n in HAND_JOINTS[s]]) for s in SIDES
        }

        self.pelvis_id = int(model.body("pelvis").id)
        self.foot_body_ids = {
            "left": int(model.body("left_ankle_roll_link").id),
            "right": int(model.body("right_ankle_roll_link").id),
        }
        self.robot_body_ids = self._collect_robot_bodies(model, self.pelvis_id)
        self.hand_body_ids = {
            s: self._collect_descendants(model, int(model.body(f"{s}_wrist_yaw_link").id)) for s in SIDES
        }

        self.command = np.zeros(3, dtype=np.float64)
        self.arm_targets: dict[str, tuple[np.ndarray, np.ndarray] | None] = {"left": None, "right": None}
        self.arm_joint_targets: dict[str, np.ndarray] = {
            s: np.zeros(len(ARMS[s]), dtype=np.float64) for s in SIDES
        }
        self.finger_joint_targets: dict[str, np.ndarray] = {
            s: np.zeros(len(HAND_JOINTS[s]), dtype=np.float64) for s in SIDES
        }
        self.opening: dict[str, float] = {"left": 1.0, "right": 1.0}
        self.next_ik = 0.0
        self.fallen = False

        self._contact_buf = np.zeros(6, dtype=np.float64)

    @staticmethod
    def _collect_descendants(model: mujoco.MjModel, root_id: int) -> set[int]:
        out: set[int] = set()
        for bid in range(1, model.nbody):
            cur = bid
            while cur > 0:
                if cur == root_id:
                    out.add(bid)
                    break
                cur = int(model.body_parentid[cur])
        return out

    @classmethod
    def _collect_robot_bodies(cls, model: mujoco.MjModel, pelvis_id: int) -> set[int]:
        return cls._collect_descendants(model, pelvis_id)

    def reset(self, *, settle_s: float = 0.6) -> None:
        """Reset G1 to standing ready posture at `spawn_xyz_yaw` and settle cleanly under GR00T balance."""
        mujoco.mj_resetData(self.model, self.data)
        x, y, z, yaw = self.spawn_xyz_yaw
        base_q = self.locomotion.base_q
        self.data.qpos[base_q : base_q + 3] = [x, y, z]
        self.data.qpos[base_q + 3 : base_q + 7] = [math.cos(0.5 * yaw), 0.0, 0.0, math.sin(0.5 * yaw)]
        self.data.qpos[self.locomotion.q] = self.locomotion.home
        for side in SIDES:
            self.opening[side] = 1.0
            targets = finger_targets_for_opening(side, 1.0)
            vec = np.array([targets[j] for j in HAND_JOINTS[side]], dtype=np.float64)
            self.data.qpos[self.hand_q[side]] = vec
            self.finger_joint_targets[side] = vec.copy()
            self.arm_joint_targets[side] = self.data.qpos[self.arm_q[side]].copy()
            self.arm_targets[side] = None

        mujoco.mj_forward(self.model, self.data)
        self.ik.rest_q = self.data.qpos.copy()
        self.command.fill(0.0)
        self.fallen = False
        self.locomotion.reset()
        self.next_ik = float(self.data.time)

        # Brief physics settle under Balance policy so feet load naturally with zero residual bounce.
        if settle_s > 0.0:
            n_settle = max(1, round(settle_s / self.model.opt.timestep))
            for _ in range(n_settle):
                self.step_control()
                mujoco.mj_step(self.model, self.data)
            # Reset simulation clock to 0.0 after initial standing settle while keeping settled qpos/policy state.
            self.data.time = 0.0
            self.locomotion.next_update = 0.02
            self.next_ik = 0.0
            mujoco.mj_forward(self.model, self.data)
            self.ik.rest_q = self.data.qpos.copy()
            for side in SIDES:
                self.arm_joint_targets[side] = self.data.qpos[self.arm_q[side]].copy()

    def base_pose(self) -> tuple[float, float, float]:
        """Return `(x_m, y_m, yaw_rad)` of the pelvis in world frame."""
        pos = self.data.xpos[self.pelvis_id]
        mat = self.data.xmat[self.pelvis_id]
        return float(pos[0]), float(pos[1]), math.atan2(float(mat[3]), float(mat[0]))

    def set_hand_pose_target(
        self,
        side: str,
        position_m: Sequence[float],
        orientation_xyzw: Sequence[float],
    ) -> None:
        self.arm_targets[side] = (
            np.asarray(position_m, dtype=np.float64).copy(),
            np.asarray(orientation_xyzw, dtype=np.float64).copy(),
        )

    def clear_hand_pose_target(self, side: str, *, hold_measured: bool = True) -> None:
        self.arm_targets[side] = None
        if hold_measured:
            self.arm_joint_targets[side] = self.data.qpos[self.arm_q[side]].copy()

    def set_finger_opening(self, side: str, opening: float) -> None:
        self.opening[side] = max(0.0, min(1.0, float(opening)))
        targets = finger_targets_for_opening(side, self.opening[side])
        vec = np.array([targets[j] for j in HAND_JOINTS[side]], dtype=np.float64)
        self.finger_joint_targets[side] = np.clip(vec, self.hand_low[side], self.hand_high[side])

    def set_finger_targets(self, side: str, targets: dict[str, float] | np.ndarray) -> None:
        if isinstance(targets, dict):
            vec = np.array([targets[j] for j in HAND_JOINTS[side]], dtype=np.float64)
        else:
            vec = np.asarray(targets, dtype=np.float64)
        self.finger_joint_targets[side] = np.clip(vec, self.hand_low[side], self.hand_high[side])

    def step_control(self) -> None:
        """Run one physics-step control update and write all 43 motor torques to `data.ctrl`."""
        d = self.data
        if d.time + 1e-9 >= self.next_ik:
            for side in SIDES:
                target = self.arm_targets[side]
                if target is not None:
                    pos, quat_xyzw = target
                    self.arm_joint_targets[side] = self.ik.step(side, d.qpos, pos, quat_xyzw)
            self.next_ik = float(d.time) + IK_DT

        self.locomotion.update(self.command)

        for side in SIDES:
            q_idx = self.arm_q[side]
            v_idx = self.arm_v[side]
            d.ctrl[self.arm_a[side]] = (
                ARM_KP * (self.arm_joint_targets[side] - d.qpos[q_idx])
                - ARM_KD * d.qvel[v_idx]
                + d.qfrc_bias[v_idx]
            )
            hq = self.hand_q[side]
            hv = self.hand_v[side]
            d.ctrl[self.hand_a[side]] = (
                FINGER_KP * (self.finger_joint_targets[side] - d.qpos[hq]) - FINGER_KD * d.qvel[hv]
            )

        pelvis_z = float(d.xpos[self.pelvis_id, 2])
        upright = float(d.xmat[self.pelvis_id, 8])
        if pelvis_z < 0.50 or upright < 0.65:
            self.fallen = True

    def support(self) -> dict[str, Any]:
        """Floor-agnostic bipedal support metrics across any standalone scene."""
        forces = {"left": 0.0, "right": 0.0}
        m, d = self.model, self.data
        left_bid = self.foot_body_ids["left"]
        right_bid = self.foot_body_ids["right"]
        for i in range(int(d.ncon)):
            c = d.contact[i]
            b1 = int(m.geom_bodyid[c.geom1])
            b2 = int(m.geom_bodyid[c.geom2])
            # Count any contact between a foot and any non-robot support surface with upward normal.
            if abs(float(c.frame[2])) <= 0.7:
                continue
            foot_side: str | None = None
            b1_ext = b1 not in self.robot_body_ids
            b2_ext = b2 not in self.robot_body_ids
            if (b1 == left_bid and b2_ext) or (b2 == left_bid and b1_ext):
                foot_side = "left"
            elif (b1 == right_bid and b2_ext) or (b2 == right_bid and b1_ext):
                foot_side = "right"
            if foot_side is None:
                continue
            mujoco.mj_contactForce(m, d, i, self._contact_buf)
            forces[foot_side] += max(0.0, float(self._contact_buf[0]))

        bv = self.locomotion.base_v
        linear = float(np.linalg.norm(d.qvel[bv : bv + 3]))
        angular = float(np.linalg.norm(d.qvel[bv + 3 : bv + 6]))
        upright = float(d.xmat[self.pelvis_id, 8])
        stable = (
            min(forces.values()) > 5.0
            and linear < 0.08
            and angular < 0.25
            and upright > 0.98
            and not self.fallen
        )
        return {
            "foot_normal_force_N": forces,
            "linear_speed_m_s": linear,
            "angular_speed_rad_s": angular,
            "upright": upright,
            "pelvis_height_m": float(d.xpos[self.pelvis_id, 2]),
            "fallen": self.fallen,
            "stable": stable,
        }

    def hand_touch_forces(self) -> dict[str, float]:
        """Sum normal contact force on each hand against non-self bodies."""
        touch = {"left": 0.0, "right": 0.0}
        m, d = self.model, self.data
        for i in range(int(d.ncon)):
            c = d.contact[i]
            b1 = int(m.geom_bodyid[c.geom1])
            b2 = int(m.geom_bodyid[c.geom2])
            for side in SIDES:
                hb = self.hand_body_ids[side]
                if (b1 in hb and b2 not in hb) or (b2 in hb and b1 not in hb):
                    mujoco.mj_contactForce(m, d, i, self._contact_buf)
                    touch[side] += max(0.0, float(self._contact_buf[0]))
        return touch

    def snapshot(self) -> dict[str, Any]:
        return {
            "locomotion": self.locomotion.snapshot(),
            "command": self.command.tolist(),
            "arm_targets": {
                s: ([t[0].tolist(), t[1].tolist()] if t is not None else None)
                for s, t in self.arm_targets.items()
            },
            "arm_joint_targets": {s: v.tolist() for s, v in self.arm_joint_targets.items()},
            "finger_joint_targets": {s: v.tolist() for s, v in self.finger_joint_targets.items()},
            "opening": dict(self.opening),
            "next_ik": float(self.next_ik),
            "fallen": bool(self.fallen),
        }

    def restore(self, state: dict[str, Any]) -> None:
        self.locomotion.restore(state["locomotion"])
        self.command = np.asarray(state["command"], dtype=np.float64)
        for s in SIDES:
            raw_t = state["arm_targets"][s]
            self.arm_targets[s] = (
                (np.asarray(raw_t[0], dtype=np.float64), np.asarray(raw_t[1], dtype=np.float64))
                if raw_t is not None
                else None
            )
            self.arm_joint_targets[s] = np.asarray(state["arm_joint_targets"][s], dtype=np.float64)
            self.finger_joint_targets[s] = np.asarray(state["finger_joint_targets"][s], dtype=np.float64)
            self.opening[s] = float(state["opening"][s])
        self.next_ik = float(state["next_ik"])
        self.fallen = bool(state["fallen"])
