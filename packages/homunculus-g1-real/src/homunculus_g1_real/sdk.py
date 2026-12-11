"""Run under the robot's Unitree SDK Python. The private pipe is inherited from Homunculus."""

from __future__ import annotations

import fcntl
import json
import math
import sys
import threading
import time
from multiprocessing.connection import Connection

ODOM_TOPIC = "rt/odommodestate"
LOWSTATE_TOPIC = "rt/lowstate"
ARM_SDK_TOPIC = "rt/arm_sdk"
DEX3_CMD_TOPIC = "rt/dex3/{side}/cmd"
DEX3_STATE_TOPIC = "rt/dex3/{side}/state"
FRESH_S = 0.25
PULSE_S = 0.25
WALK_MODES = (500, 501, 801, 802)
UPPER_BODY_PROBE_S = 0.5


class Odometry:
    def __init__(self):
        self.latest = None
        self.stamp_ns = 0
        self.ready = threading.Event()

    def receive(self, msg):
        stamp = msg.stamp.sec * 10**9 + msg.stamp.nanosec
        if stamp and stamp <= self.stamp_ns:
            return
        self.stamp_ns = stamp
        roll, pitch, yaw = msg.imu_state.rpy
        x, y = msg.position[:2]
        vx, vy = msg.velocity[:2]
        fields = (x, y, yaw, roll, pitch, vx, vy, msg.yaw_speed)
        error = None
        if msg.error_code or not all(map(math.isfinite, fields)):
            error = "odometry fault or non-finite measurement"
        self.latest = {
            "received_s": time.monotonic(),
            "error": error,
            "pose": None if error else (x, y, yaw),
            "tilt": None if error else (roll, pitch),
            "speed": None if error else (math.hypot(vx, vy), msg.yaw_speed),
        }
        self.ready.set()


class _MotorSnapshot:
    """Thread-safe latest joint positions/velocities received on a LowState_ or HandState_ DDS topic."""

    def __init__(self, count: int):
        self._count = count
        self.latest: dict | None = None
        self.ready = threading.Event()

    def receive(self, msg):
        motors = msg.motor_state[: self._count]
        q = [float(m.q) for m in motors]
        dq = [float(m.dq) for m in motors]
        error = None if all(map(math.isfinite, (*q, *dq))) else "non-finite motor measurement"
        self.latest = {
            "received_s": time.monotonic(),
            "error": error,
            "q": None if error else q,
            "dq": None if error else dq,
        }
        self.ready.set()


def fsm_id(loco):
    if hasattr(loco, "GetFsmId"):
        code, mode = loco.GetFsmId()
    else:
        # Older factory images register read-only RPC 7001 but omit its Python method.
        code, reply = loco._Call(7001, "{}")
        mode = json.loads(reply)["data"] if code == 0 else None
    if code != 0:
        raise RuntimeError(f"Unitree GetFsmId returned {code}")
    return mode


def run(pipe, interface):
    from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber
    from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient
    from unitree_sdk2py.idl.unitree_go.msg.dds_ import SportModeState_

    ChannelFactoryInitialize(0, interface)
    loco = LocoClient()
    loco.Init()
    loco.SetTimeout(0.2)
    odom = Odometry()
    sub = ChannelSubscriber(ODOM_TOPIC, SportModeState_)
    sub.Init(odom.receive, 1)

    # Read-only optional discovery of rt/lowstate (arms) and rt/dex3/{left,right}/state (hands).
    subs_to_close = [sub]
    lowstate_snap: _MotorSnapshot | None = None
    arm_pub = None
    lowcmd_ctor = None
    crc_calc = None
    hand_snaps: dict[str, _MotorSnapshot] = {}
    hand_pubs: dict[str, object] = {}
    handcmd_ctor = None

    try:
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_
        from unitree_sdk2py.utils.crc import CRC

        lowstate_snap = _MotorSnapshot(29)
        arm_sub = ChannelSubscriber(LOWSTATE_TOPIC, LowState_)
        arm_sub.Init(lowstate_snap.receive, 1)
        subs_to_close.append(arm_sub)
        arm_pub = ChannelPublisher(ARM_SDK_TOPIC, LowCmd_)
        arm_pub.Init()
        lowcmd_ctor = unitree_hg_msg_dds__LowCmd_
        crc_calc = CRC()
    except ImportError:
        pass

    try:
        from unitree_sdk2py.idl.default import unitree_hg_msg_dds__HandCmd_
        from unitree_sdk2py.idl.unitree_hg.msg.dds_ import HandCmd_, HandState_

        handcmd_ctor = unitree_hg_msg_dds__HandCmd_
        for side in ("left", "right"):
            snap = _MotorSnapshot(7)
            hsub = ChannelSubscriber(DEX3_STATE_TOPIC.format(side=side), HandState_)
            hsub.Init(snap.receive, 1)
            subs_to_close.append(hsub)
            hpub = ChannelPublisher(DEX3_CMD_TOPIC.format(side=side), HandCmd_)
            hpub.Init()
            hand_snaps[side] = snap
            hand_pubs[side] = hpub
    except ImportError:
        pass

    moving = False
    arm_weight_active = False
    last_weight_slot = 29
    try:
        if not odom.ready.wait(5.0):
            raise RuntimeError(f"no {ODOM_TOPIC} on {interface} in 5 seconds")
        arms_live = lowstate_snap is not None and lowstate_snap.ready.wait(UPPER_BODY_PROBE_S)
        hands_live = [side for side, snap in hand_snaps.items() if snap.ready.wait(UPPER_BODY_PROBE_S)]
        mode = None
        mode_error = None
        mode_read_s = float("-inf")
        pipe.send((True, {"arms": arms_live, "hands": hands_live}))
        while True:
            try:
                command = pipe.recv()
            except EOFError:
                return
            try:
                if command is None:
                    poll_interval = 2.0 if mode_error is not None else 0.5
                    if time.monotonic() - mode_read_s > poll_interval:
                        try:
                            mode = fsm_id(loco)
                            mode_error = None
                        except RuntimeError as error:
                            mode, mode_error = None, str(error)
                        mode_read_s = time.monotonic()
                    result = dict(odom.latest, fsm_id=mode, fsm_error=mode_error)
                elif isinstance(command, tuple) and command and isinstance(command[0], str):
                    op = command[0]
                    if op == "arm_read":
                        if lowstate_snap is None or lowstate_snap.latest is None:
                            raise RuntimeError(f"no {LOWSTATE_TOPIC} measurement available")
                        result = dict(lowstate_snap.latest)
                    elif op == "arm_write":
                        if arm_pub is None or lowcmd_ctor is None or crc_calc is None:
                            raise RuntimeError(f"{ARM_SDK_TOPIC} publisher unavailable")
                        _, motor_positions, kp, kd, weight, weight_slot = command
                        cmd = lowcmd_ctor()
                        # Unitree rt/arm_sdk blends all 17 upper-body joints (arms 15..28 + waist 12..14).
                        # Hold waist joints at their latest measured angles whenever not explicitly commanded
                        # so the 3-DOF waist never goes limp while arm_sdk weight > 0.
                        merged = dict(motor_positions)
                        if lowstate_snap is not None and lowstate_snap.latest and lowstate_snap.latest.get("q"):
                            meas_q = lowstate_snap.latest["q"]
                            for waist_idx in (12, 13, 14):
                                merged.setdefault(waist_idx, float(meas_q[waist_idx]))
                        for idx, q in merged.items():
                            mc = cmd.motor_cmd[int(idx)]
                            mc.mode = 1
                            mc.q = float(q)
                            mc.dq = 0.0
                            mc.kp = float(kp)
                            mc.kd = float(kd)
                            mc.tau = 0.0
                        cmd.motor_cmd[int(weight_slot)].q = float(weight)
                        cmd.crc = crc_calc.Crc(cmd)
                        arm_pub.Write(cmd)
                        arm_weight_active = float(weight) > 0.0
                        last_weight_slot = int(weight_slot)
                        result = None
                    elif op == "hand_read":
                        _, side = command
                        snap = hand_snaps.get(side)
                        if snap is None or snap.latest is None:
                            raise RuntimeError(f"no {DEX3_STATE_TOPIC.format(side=side)} measurement available")
                        result = dict(snap.latest)
                    elif op == "hand_write":
                        _, side, motor_positions, kp, kd = command
                        hpub = hand_pubs.get(side)
                        if hpub is None or handcmd_ctor is None:
                            raise RuntimeError(f"{DEX3_CMD_TOPIC.format(side=side)} publisher unavailable")
                        hcmd = handcmd_ctor()
                        for idx, q in motor_positions.items():
                            motor_idx = int(idx)
                            mc = hcmd.motor_cmd[motor_idx]
                            # Dex3 RIS_Mode_t bitfield: id (bits 0..3) | status=1 (bits 4..6) | timeout=0 (bit 7).
                            mc.mode = (motor_idx & 0x0F) | (0x01 << 4)
                            mc.q = float(q)
                            mc.dq = 0.0
                            mc.kp = float(kp)
                            mc.kd = float(kd)
                            mc.tau = 0.0
                        hpub.Write(hcmd)
                        result = None
                    else:
                        raise RuntimeError(f"unknown sdk command {op!r}")
                else:
                    velocity, expires = command
                    duration = PULSE_S
                    if any(velocity):
                        mode = fsm_id(loco)
                        mode_read_s = time.monotonic()
                        if mode not in WALK_MODES:
                            raise RuntimeError(
                                f"Unitree FSM {mode} is outside the supported walking modes {WALK_MODES}"
                            )
                        sample = odom.latest
                        if mode_read_s - sample["received_s"] > FRESH_S or sample["error"]:
                            raise RuntimeError(f"missing fresh, valid {ODOM_TOPIC}")
                        if max(map(abs, sample["tilt"])) > 0.45:
                            raise RuntimeError("roll or pitch exceeds 0.45 rad")
                        duration = min(PULSE_S, expires - mode_read_s)
                        if duration <= 0:
                            raise RuntimeError("velocity request expired before dispatch")
                        moving = True  # A failed acknowledgement can still mean the command was delivered.
                    code = loco.SetVelocity(*velocity, duration)
                    if code != 0:
                        raise RuntimeError(f"Unitree SetVelocity returned {code}")
                    moving = any(velocity)
                    result = None
            except Exception as error:
                pipe.send((False, str(error)))
            else:
                pipe.send((True, result))
    finally:
        try:
            if moving:
                loco.SetVelocity(0.0, 0.0, 0.0, PULSE_S)
            if arm_weight_active and arm_pub is not None and lowcmd_ctor is not None and crc_calc is not None:
                release = lowcmd_ctor()
                release.motor_cmd[last_weight_slot].q = 0.0
                release.crc = crc_calc.Crc(release)
                arm_pub.Write(release)
        finally:
            for s in subs_to_close:
                s.Close()


if __name__ == "__main__":
    with Connection(int(sys.argv[1])) as channel:
        try:
            # Shares ownership with the existing robot-side G1 knee CLI.
            with open("/tmp/g1-cli-body.lock", "a") as body_lock:
                fcntl.flock(body_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                run(channel, sys.argv[2])
        except (EOFError, BrokenPipeError):
            pass
        except Exception as exc:
            channel.send((False, str(exc)))
