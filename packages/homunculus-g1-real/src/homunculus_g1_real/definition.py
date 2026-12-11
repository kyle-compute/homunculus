"""The G1 EDU definition: what it is (body.toml) and how Unitree's controllers behave (unitree.toml).

Every environment that plays the G1 reads these two files, so a command means the same thing on the real
robot and in a simulator. `load()` reads both and checks them against each other: every arm and hand joint
in body.toml must have a motor in unitree.toml, in the order the firmware expects.
"""

from __future__ import annotations

import tomllib
from dataclasses import dataclass
from pathlib import Path

from pydantic import Field, ValidationError, model_validator

from homunculus import rigs
from homunculus.models import (
    BaseVelocityLimits,
    HandPostureLimits,
    JointLimit,
    JointTrajectoryLimits,
    Model,
)
from homunculus.runtime import StartupError
from homunculus.smooth import JointSmoothLimits

HERE = Path(__file__).parent
UNITREE_TOML = HERE / "unitree.toml"


class Motors(Model):
    body: list[str] = Field(min_length=29, max_length=29)
    arm_weight_slot: int = Field(ge=29, le=34)
    hand: list[str] = Field(min_length=7, max_length=7)


class Topics(Model):
    arm_command: str
    body_state: str
    hand_command: str
    hand_state: str


class Walking(Model):
    modes: list[int] = Field(min_length=1)
    lost_time_s: float = Field(ge=0)
    lost_time_range_s: list[float] = Field(min_length=2, max_length=2)


class Arms(Model):
    rate_hz: float = Field(gt=0, le=500)
    kp: float = Field(gt=0, le=100)
    kd: float = Field(ge=0, le=10)
    blend_s: float = Field(gt=0)
    only_when_standing: bool


class Hands(Model):
    rate_hz: float = Field(gt=0, le=500)
    kp: float = Field(gt=0, le=10)
    kd: float = Field(ge=0, le=2)
    max_torque_nm: float = Field(gt=0)


class Unitree(Model):
    """How the real G1's built-in controllers behave (unitree.toml)."""

    motors: Motors
    topics: Topics
    walking: Walking
    arms: Arms
    hands: Hands

    @model_validator(mode="after")
    def _unique(self) -> Unitree:
        for label, names in (("motors.body", self.motors.body), ("motors.hand", self.motors.hand)):
            if len(set(names)) != len(names):
                raise ValueError(f"{label} names a motor twice")
        return self


@dataclass(frozen=True)
class G1Definition:
    body: rigs.Rig
    unitree: Unitree

    def base_limits(self) -> BaseVelocityLimits:
        """Walking limits for base.planar_velocity/1, straight from body.toml [base]."""
        if self.body.base is None:
            raise StartupError("body.toml has no [base]")
        return BaseVelocityLimits(
            profile="base.planar_velocity/1",
            control_point="base",
            frames=["base_heading"],
            min_update_validity_wall_s=0.1,
            max_update_validity_wall_s=1.0,
            **self.body.base.model_dump(exclude={"link"}),
        )

    def arm_motors(self, side: str) -> list[int]:
        """Firmware motor index of each joint of one arm, in body.toml order."""
        return [self.unitree.motors.body.index(joint) for joint in self.body.arms[side].joints]

    def hand_motors(self, side: str) -> list[int]:
        """Dex3 motor index of each joint of one hand, in body.toml order."""
        names = [joint.removeprefix(f"{side}_hand_").removesuffix("_joint") for joint in self.body.hands[side].joints]
        return [self.unitree.motors.hand.index(name) for name in names]

    def _arm_joint_limits(self, side: str) -> list[JointLimit]:
        arm = self.body.arms[side]
        if arm.lower is None or arm.upper is None:
            raise StartupError(f"body.toml arms.{side} must declare lower and upper joint limits")
        return [
            JointLimit(
                name=name,
                unit="rad",
                min_position=lo,
                max_position=hi,
                max_velocity=arm.max_velocity,
                max_acceleration=arm.max_acceleration,
            )
            for name, lo, hi in zip(arm.joints, arm.lower, arm.upper, strict=True)
        ]

    def arm_smooth_limits(self, side: str) -> JointSmoothLimits:
        """C2 quintic limits for joints.smooth/1 on left_arm / right_arm, straight from body.toml."""
        return JointSmoothLimits(
            profile="joints.smooth/1",
            joints=self._arm_joint_limits(side),
            max_duration_s=15.0,
            start_position_tolerance=0.08,
            path_tolerance=0.25,
            goal_tolerance=0.05,
            settle_velocity=0.06,
            settle_time_s=0.2,
            max_settle_wait_s=2.0,
        )

    def arm_trajectory_limits(self, side: str) -> JointTrajectoryLimits:
        """Fixed-waypoint limits for joints.trajectory/1 on left_arm / right_arm, straight from body.toml."""
        return JointTrajectoryLimits(
            profile="joints.trajectory/1",
            joints=self._arm_joint_limits(side),
            max_points=64,
            max_duration_s=15.0,
            start_position_tolerance=0.08,
            start_velocity_tolerance=0.25,
            path_tolerance=0.25,
            goal_tolerance=0.05,
            settle_velocity=0.06,
            settle_time_s=0.2,
            max_settle_wait_s=2.0,
        )

    def hand_posture_limits(self, side: str) -> HandPostureLimits:
        """Discrete grip posture limits for hand.posture/1 on left_hand / right_hand, straight from body.toml."""
        hand = self.body.hands[side]
        return HandPostureLimits(
            profile="hand.posture/1",
            postures={
                name: dict(zip(hand.joints, angles, strict=True))
                for name, angles in hand.postures.items()
            },
            max_speed_rad_s=hand.max_speed_rad_s,
            goal_tolerance_rad=0.12,
            settle_time_s=0.2,
        )


def _check(body: rigs.Rig, unitree: Unitree) -> None:
    motors = unitree.motors
    for side, arm in body.arms.items():
        missing = [joint for joint in arm.joints if joint not in motors.body]
        if missing:
            raise ValueError(f"arms.{side} names joints with no motor in unitree.toml: {missing}")
    for side, hand in body.hands.items():
        prefix = f"{side}_hand_"
        names = [joint.removeprefix(prefix).removesuffix("_joint") for joint in hand.joints]
        if any(not joint.startswith(prefix) for joint in hand.joints) or names != motors.hand:
            raise ValueError(
                f"hands.{side} joints must be {[f'{prefix}{name}_joint' for name in motors.hand]} "
                f"(the Dex3 motor order), not {hand.joints}"
            )


def load(folder: Path = HERE, unitree_path: Path = UNITREE_TOML) -> G1Definition:
    """Read body.toml and unitree.toml and check that they agree. Mistakes are refused with the reason."""
    body = rigs.load(folder)
    try:
        unitree = Unitree.model_validate(tomllib.loads(unitree_path.read_text(encoding="utf-8")))
        _check(body, unitree)
    except tomllib.TOMLDecodeError as error:
        raise StartupError(f"{unitree_path} is not TOML: {error}") from None
    except ValidationError as error:
        first = error.errors()[0]
        loc = ".".join(str(part) for part in first["loc"])
        raise StartupError(f"{unitree_path}: {loc + ': ' if loc else ''}{first['msg']}") from None
    except ValueError as error:
        raise StartupError(f"{folder / 'body.toml'} and {unitree_path} disagree: {error}") from None
    return G1Definition(body=body, unitree=unitree)
