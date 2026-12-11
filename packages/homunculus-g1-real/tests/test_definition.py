from pathlib import Path

import pytest
from homunculus_g1_real import definition, sdk

from homunculus.runtime import StartupError

HERE = definition.HERE


@pytest.fixture(scope="module")
def g1():
    return definition.load()


def test_arm_motors_match_unitree_numbering(g1):
    # unitree_mujoco g1_joint_index_dds.md: left arm 15-21, right arm 22-28.
    assert g1.arm_motors("left") == list(range(15, 22))
    assert g1.arm_motors("right") == list(range(22, 29))


def test_hand_motors_follow_dex3_order(g1):
    # Dex3: thumb_0, thumb_1, thumb_2, index_0, index_1, middle_0, middle_1.
    assert g1.hand_motors("left") == list(range(7))
    assert g1.hand_motors("right") == list(range(7))


def test_both_sides_have_the_same_grips(g1):
    assert set(g1.body.hands["left"].postures) == set(g1.body.hands["right"].postures) == {"open", "pinch", "closed"}


def test_base_limits_come_from_body_toml(g1):
    limits = g1.base_limits()
    assert limits.max_forward_m_s == g1.body.base.max_forward_m_s == 0.35
    assert limits.settle_time_s == g1.body.base.settle_time_s


def test_walking_modes_agree_with_the_sdk_bridge(g1):
    # sdk.py runs under the robot's own Python and cannot import the definition, so it keeps a copy.
    assert tuple(g1.unitree.walking.modes) == sdk.WALK_MODES


def test_the_backend_uses_the_definition():
    from homunculus_g1_real import backend

    assert backend.DEFINITION.base_limits() == backend.LIMITS


def _copy(tmp_path: Path, body_edit=None, unitree_edit=None) -> tuple[Path, Path]:
    body = (HERE / "body.toml").read_text()
    unitree = (HERE / "unitree.toml").read_text()
    (tmp_path / "body.toml").write_text(body_edit(body) if body_edit else body)
    (tmp_path / "unitree.toml").write_text(unitree_edit(unitree) if unitree_edit else unitree)
    return tmp_path, tmp_path / "unitree.toml"


def test_an_arm_joint_without_a_motor_is_refused(tmp_path):
    folder, unitree = _copy(tmp_path, unitree_edit=lambda s: s.replace('"left_elbow_joint"', '"left_elbow"'))
    with pytest.raises(StartupError, match="no motor"):
        definition.load(folder, unitree)


def test_hand_joints_out_of_motor_order_are_refused(tmp_path):
    swap = lambda s: s.replace(  # noqa: E731
        '"left_hand_index_0_joint", "left_hand_index_1_joint", "left_hand_middle_0_joint", "left_hand_middle_1_joint"',
        '"left_hand_middle_0_joint", "left_hand_middle_1_joint", "left_hand_index_0_joint", "left_hand_index_1_joint"',
    )
    folder, unitree = _copy(tmp_path, body_edit=swap)
    with pytest.raises(StartupError, match="Dex3 motor order"):
        definition.load(folder, unitree)


def test_a_grip_outside_the_joint_range_is_refused(tmp_path):
    folder, unitree = _copy(
        tmp_path, body_edit=lambda s: s.replace("closed = [0.0, 0.6, 1.2,", "closed = [0.0, 0.6, 2.5,")
    )
    with pytest.raises(StartupError, match="outside"):
        definition.load(folder, unitree)


def test_overly_stiff_arms_are_refused(tmp_path):
    folder, unitree = _copy(tmp_path, unitree_edit=lambda s: s.replace("kp = 40.0", "kp = 400.0"))
    with pytest.raises(StartupError, match=r"arms\.kp"):
        definition.load(folder, unitree)
