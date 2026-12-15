"""Pure MuJoCo + NumPy damped-least-squares dual-arm differential IK with self-collision repulsion.

Requires zero external QP solver wheels (runs identically on Python 3.12-3.15+).
"""

from __future__ import annotations

import math
from collections.abc import Sequence

import mujoco
import numpy as np

from .locomotion import ARMS

IK_DT = 0.02  # 50 Hz IK update cadence
MAX_ARM_JOINT_VEL = 1.6  # rad/s per-step differential clamp
SELF_COL_MARGIN_M = 0.012
SELF_COL_INFLUENCE_M = 0.045


def _mat3_to_rotvec_error(current_mat: np.ndarray, target_mat: np.ndarray) -> np.ndarray:
    """World-frame rotation vector `w` such that `exp([w]_x) @ current_mat = target_mat`."""
    r_err = target_mat @ current_mat.T
    tr = float(np.trace(r_err))
    cos_theta = max(-1.0, min(1.0, (tr - 1.0) * 0.5))
    theta = math.acos(cos_theta)
    if theta < 1e-7:
        return 0.5 * np.array(
            [
                r_err[2, 1] - r_err[1, 2],
                r_err[0, 2] - r_err[2, 0],
                r_err[1, 0] - r_err[0, 1],
            ],
            dtype=np.float64,
        )
    if theta > math.pi - 1e-4:
        # Near 180 deg: extract axis from symmetric part (r_err + I) / 2.
        diag = np.maximum(0.0, np.diag(r_err) + 1.0)
        axis = np.sqrt(0.5 * diag)
        if r_err[2, 1] - r_err[1, 2] < 0.0:
            axis[0] = -axis[0]
        if r_err[0, 2] - r_err[2, 0] < 0.0:
            axis[1] = -axis[1]
        if r_err[1, 0] - r_err[0, 1] < 0.0:
            axis[2] = -axis[2]
        nrm = float(np.linalg.norm(axis))
        return (theta / max(nrm, 1e-12)) * axis
    scale = theta / (2.0 * math.sin(theta))
    return scale * np.array(
        [
            r_err[2, 1] - r_err[1, 2],
            r_err[0, 2] - r_err[2, 0],
            r_err[1, 0] - r_err[0, 1],
        ],
        dtype=np.float64,
    )


def xyzw_to_mat3(q_xyzw: Sequence[float]) -> np.ndarray:
    """Convert unit `[x, y, z, w]` quaternion to a 3x3 rotation matrix."""
    x, y, z, w = (float(v) for v in q_xyzw)
    n = math.sqrt(x * x + y * y + z * z + w * w)
    if n < 1e-12:
        return np.eye(3, dtype=np.float64)
    x, y, z, w = x / n, y / n, z / n, w / n
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - z * w), 2.0 * (x * z + y * w)],
            [2.0 * (x * y + z * w), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - x * w)],
            [2.0 * (x * z - y * w), 2.0 * (y * z + x * w), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


class ArmIK:
    """7-DOF damped least-squares Jacobian IK per arm with nullspace posture and self-collision avoidance."""

    def __init__(self, model: mujoco.MjModel) -> None:
        self.model = model
        self._data = mujoco.MjData(model)
        self.rest_q = model.qpos0.copy()
        self.q = {
            s: np.array([int(model.joint(n).qposadr[0]) for n in names], dtype=np.intp) for s, names in ARMS.items()
        }
        self.v = {
            s: np.array([int(model.joint(n).dofadr[0]) for n in names], dtype=np.intp) for s, names in ARMS.items()
        }
        self.site_id = {s: int(model.site(f"{s}_tool").id) for s in ARMS}
        self.low = {
            s: np.array([float(model.jnt_range[model.joint(n).id, 0]) for n in names]) for s, names in ARMS.items()
        }
        self.high = {
            s: np.array([float(model.jnt_range[model.joint(n).id, 1]) for n in names]) for s, names in ARMS.items()
        }

        # Precompute arm <-> torso/head/pelvis/opposite-arm collision geom pairs for soft repulsion.
        self._col_pairs = self._build_self_collision_pairs(model)
        self._jacp = np.zeros((3, model.nv), dtype=np.float64)
        self._jacr = np.zeros((3, model.nv), dtype=np.float64)
        self._col_jac = np.zeros((3, model.nv), dtype=np.float64)

    @staticmethod
    def _build_self_collision_pairs(model: mujoco.MjModel) -> dict[str, list[tuple[int, int, int]]]:
        """Return `(arm_geom_id, arm_body_id, other_geom_id)` pairs checked during IK."""

        def under(bid: int, root: int) -> bool:
            cur = bid
            while cur > 0:
                if cur == root:
                    return True
                cur = int(model.body_parentid[cur])
            return False

        pelvis_id = int(model.body("pelvis").id)
        excluded = {int(sig) for sig in model.exclude_signature}
        # Only primitive (non-mesh) collision geoms on torso/head/pelvis/arms keep mj_geomDistance ultra fast.
        robot_geoms = [
            gid
            for gid in range(model.ngeom)
            if (model.geom_contype[gid] or model.geom_conaffinity[gid])
            and model.geom_type[gid] != mujoco.mjtGeom.mjGEOM_MESH
            and under(int(model.geom_bodyid[gid]), pelvis_id)
        ]

        out: dict[str, list[tuple[int, int, int]]] = {}
        for side in ARMS:
            shoulder_id = int(model.body(f"{side}_shoulder_pitch_link").id)
            wrist_id = int(model.body(f"{side}_wrist_yaw_link").id)
            arm_geoms = [
                gid
                for gid in robot_geoms
                if under(int(model.geom_bodyid[gid]), shoulder_id)
                and not under(int(model.geom_bodyid[gid]), wrist_id)
            ]
            other_geoms = [gid for gid in robot_geoms if not under(int(model.geom_bodyid[gid]), shoulder_id)]
            pairs: list[tuple[int, int, int]] = []
            for ag in arm_geoms:
                ab = int(model.geom_bodyid[ag])
                for og in other_geoms:
                    ob = int(model.geom_bodyid[og])
                    lo, hi = (ab, ob) if ab < ob else (ob, ab)
                    if ab == ob or ((lo << 16) + hi) in excluded:
                        continue
                    pairs.append((ag, ab, og))
            out[side] = pairs
        return out

    def _ik_iteration(
        self,
        data: mujoco.MjData,
        side: str,
        target_pos: np.ndarray,
        target_mat: np.ndarray | None,
        *,
        rot_weight: float,
        damping: float,
        nullspace_gain: float,
        step_limit: float,
        avoid_self_collision: bool,
    ) -> tuple[float, float]:
        """Apply one damped-least-squares Jacobian step directly onto `data.qpos[q_idx]`."""
        m = self.model
        q_idx = self.q[side]
        v_idx = self.v[side]
        sid = self.site_id[side]

        cur_pos = data.site_xpos[sid].copy()
        cur_mat = data.site_xmat[sid].reshape(3, 3).copy()
        pos_err_vec = target_pos - cur_pos
        pos_err = float(np.linalg.norm(pos_err_vec))

        self._jacp.fill(0.0)
        self._jacr.fill(0.0)
        mujoco.mj_jacSite(m, data, self._jacp, self._jacr, sid)
        jp = self._jacp[:, v_idx]

        if target_mat is not None and rot_weight > 0.0:
            rot_err_vec = _mat3_to_rotvec_error(cur_mat, target_mat)
            rot_err = float(np.linalg.norm(rot_err_vec))
            jr = self._jacr[:, v_idx]
            jac = np.vstack([jp, rot_weight * jr])
            err = np.concatenate([pos_err_vec, rot_weight * rot_err_vec])
        else:
            rot_err = 0.0
            jac = jp
            err = pos_err_vec

        # Damped least-squares: dq = J^T (J J^T + lambda^2 I)^-1 err
        jjt = jac @ jac.T + (damping * damping) * np.eye(jac.shape[0], dtype=np.float64)
        j_pinv = jac.T @ np.linalg.solve(jjt, np.eye(jac.shape[0], dtype=np.float64))
        dq = j_pinv @ err

        # Nullspace posture attraction toward comfortable rest_q.
        null_proj = np.eye(len(v_idx), dtype=np.float64) - j_pinv @ jac
        dq_posture = nullspace_gain * (self.rest_q[q_idx] - data.qpos[q_idx])
        dq = dq + null_proj @ dq_posture

        # Smooth self-collision clearance push when arm capsules approach torso/head/pelvis/opposite arm.
        if avoid_self_collision:
            fromto = np.zeros(6, dtype=np.float64)
            for ag, ab, og in self._col_pairs[side]:
                dist = float(mujoco.mj_geomDistance(m, data, ag, og, SELF_COL_INFLUENCE_M, fromto))
                if dist < SELF_COL_INFLUENCE_M:
                    p_arm = fromto[:3]
                    p_other = fromto[3:6]
                    diff = p_arm - p_other
                    nrm = float(np.linalg.norm(diff))
                    if nrm > 1e-8:
                        normal = diff / nrm
                        penetration = max(0.0, SELF_COL_MARGIN_M - dist)
                        prox = max(0.0, SELF_COL_INFLUENCE_M - dist) / SELF_COL_INFLUENCE_M
                        push_mag = 0.5 * penetration + 0.008 * prox * prox
                        self._col_jac.fill(0.0)
                        mujoco.mj_jac(m, data, self._col_jac, None, p_arm, ab)
                        j_col = normal @ self._col_jac[:, v_idx]
                        dq = dq + (push_mag * j_col) / (float(j_col @ j_col) + 1e-4)

        dq = np.clip(dq, -step_limit, step_limit)
        data.qpos[q_idx] = np.clip(data.qpos[q_idx] + dq, self.low[side], self.high[side])
        mujoco.mj_kinematics(m, data)
        mujoco.mj_comPos(m, data)
        return pos_err, rot_err

    def step(
        self,
        side: str,
        qpos: np.ndarray,
        position_m: Sequence[float],
        orientation_xyzw: Sequence[float] | None = None,
        *,
        max_iters: int = 4,
    ) -> np.ndarray:
        """Compute next 50 Hz velocity-bounded arm joint target from current full `qpos`."""
        d = self._data
        d.qpos[:] = qpos
        q_idx = self.q[side]
        q_start = np.clip(qpos[q_idx], self.low[side], self.high[side])
        d.qpos[q_idx] = q_start
        mujoco.mj_kinematics(self.model, d)
        mujoco.mj_comPos(self.model, d)

        target_pos = np.asarray(position_m, dtype=np.float64)
        target_mat = xyzw_to_mat3(orientation_xyzw) if orientation_xyzw is not None else None

        max_delta = MAX_ARM_JOINT_VEL * IK_DT
        for _ in range(max_iters):
            pos_err, rot_err = self._ik_iteration(
                d,
                side,
                target_pos,
                target_mat,
                rot_weight=0.25 if target_mat is not None else 0.0,
                damping=0.035,
                nullspace_gain=0.04,
                step_limit=max_delta,
                avoid_self_collision=True,
            )
            if pos_err < 1e-3 and (target_mat is None or rot_err < 0.01):
                break

        # Enforce total per-step velocity bound relative to starting qpos.
        delta = np.clip(d.qpos[q_idx] - q_start, -max_delta, max_delta)
        return np.clip(q_start + delta, self.low[side], self.high[side])

    def solve_preview(
        self,
        dst: mujoco.MjData,
        side: str,
        position_m: Sequence[float],
        orientation_xyzw: Sequence[float] | None = None,
        *,
        max_iters: int = 35,
    ) -> tuple[float, float | None]:
        """Solve multi-iteration kinematic IK directly into caller-owned `dst` for Studio preview."""
        mujoco.mj_kinematics(self.model, dst)
        mujoco.mj_comPos(self.model, dst)
        target_pos = np.asarray(position_m, dtype=np.float64)
        target_mat = xyzw_to_mat3(orientation_xyzw) if orientation_xyzw is not None else None
        for _ in range(max_iters):
            pos_err, rot_err = self._ik_iteration(
                dst,
                side,
                target_pos,
                target_mat,
                rot_weight=0.35 if target_mat is not None else 0.0,
                damping=0.025,
                nullspace_gain=0.03,
                step_limit=0.12,
                avoid_self_collision=True,
            )
            if pos_err < 1e-3 and (target_mat is None or rot_err < 0.01):
                break
        sid = self.site_id[side]
        final_pos_err = float(np.linalg.norm(dst.site_xpos[sid] - target_pos))
        final_rot_err = (
            float(np.linalg.norm(_mat3_to_rotvec_error(dst.site_xmat[sid].reshape(3, 3), target_mat)))
            if target_mat is not None
            else None
        )
        return final_pos_err, final_rot_err
