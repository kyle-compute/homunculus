"""Tests for M6: canonical G1 rig discovery, describe parity, and measurement-script verdict parity."""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
from homunculus_g1_real import backend, definition
from test_contract import Harness, refused
from test_upper_body import FakeArmBus, FakeHandBus
from test_walk import WalkingController

from homunculus import absorb as absorb_mod
from homunculus import rigs
from homunculus.models import HandPostureGoal, SensorInfo
from homunculus.move import BaseMoveGoal
from homunculus.smooth import JointSmoothGoal


def _build_env(tmp_path, monkeypatch, *, label: str, lag_s: float, physics: str):
    """Build one G1 environment backed by the canonical body.toml + unitree.toml."""
    folder = tmp_path / label
    folder.mkdir(parents=True, exist_ok=True)
    holder: dict[str, object] = {}

    def build(clock):
        monkeypatch.setattr(backend, "time", SimpleNamespace(monotonic=clock.now))
        walk = WalkingController(clock, lag_s=lag_s)
        arm_bus = FakeArmBus(clock)
        hand_bus = FakeHandBus(clock)
        head = SimpleNamespace(
            info=lambda: SensorInfo(
                id="head",
                kind="camera",
                provenance="sensed" if physics == "real" else "simulation_ground_truth",
                description="D435i RGB-D head camera",
            ),
            close=lambda: None,
        )
        holder["walk"] = walk
        g1 = backend.G1Real(walk, head, arm_bus=arm_bus, hand_bus=hand_bus, threaded_arms=False, clock=clock.now)
        if physics != "real":
            # Simulate a secondary G1 environment sharing the exact same G1Definition + rules.
            orig_describe = g1.describe

            def sim_describe():
                facts = orig_describe()
                facts.info = facts.info.model_copy(update={"kind": "g1_sim", "physics": "simulated"})
                return facts

            g1.describe = sim_describe  # type: ignore[method-assign]
        return g1

    return Harness(folder / "journal.sqlite", "g1-edu", backend=build), holder


def _run_measurement_script(h: Harness, walk: WalkingController) -> dict[str, object]:
    """Run the Part 2.4 measurement script and capture verdicts + achieved travel."""
    results: dict[str, object] = {}

    # 1. Closed-loop forward walks (0.3 m and 0.6 m).
    for dist in (0.3, 0.6):
        g = h.finish(h.submit(BaseMoveGoal(profile="base.planar_move/1", target="base", forward_m=dist)), 10.0)
        results[f"move_{dist}"] = (g.state, g.result.measurements["achieved"]["forward_m"] if g.result else None)

    # 2. In-place 30 deg turn.
    g_turn = h.finish(
        h.submit(BaseMoveGoal(profile="base.planar_move/1", target="base", turn_rad=math.radians(30.0))), 10.0
    )
    results["turn_30"] = (g_turn.state, g_turn.result.measurements["achieved"]["turn_rad"] if g_turn.result else None)

    # 3. Over-limit move must be refused identically.
    results["too_far"] = refused(
        lambda: h.submit(BaseMoveGoal(profile="base.planar_move/1", target="base", forward_m=5.0))
    )

    # 4. Arm smooth move + Dex3 hand pinch while standing.
    g_arm = h.finish(
        h.submit(
            JointSmoothGoal(
                profile="joints.smooth/1",
                target="left_arm",
                positions={"left_shoulder_pitch_joint": -0.4, "left_elbow_joint": 0.5},
            )
        ),
        6.0,
    )
    results["arm_smooth"] = g_arm.state

    g_hand = h.finish(h.submit(HandPostureGoal(profile="hand.posture/1", target="left_hand", posture="pinch")), 4.0)
    results["hand_pinch"] = g_hand.state

    # 5. Dropping out of walking mode refuses arm motion identically.
    walk.fsm = 1
    h.run(0.1)
    g_arm_bad = h.finish(
        h.submit(
            JointSmoothGoal(profile="joints.smooth/1", target="right_arm", positions={"right_elbow_joint": 0.3})
        ),
        2.0,
    )
    results["arm_outside_walk"] = g_arm_bad.state
    return results


def test_canonical_g1_definition_and_catalog_registration() -> None:
    entry = absorb_mod.find_catalog_entry("g1")
    assert entry is not None and entry.name == "g1-edu"
    assert "g1-edu" in entry.rigs
    assert "g1_real" in entry.backends

    folder = rigs.find("g1-edu")
    loaded = rigs.load(folder)
    canonical = definition.load().body
    assert loaded == canonical


def test_describe_and_measurement_script_parity_across_real_and_sim(tmp_path, monkeypatch) -> None:
    h_real, holder_real = _build_env(tmp_path, monkeypatch, label="real", lag_s=0.30, physics="real")
    h_sim, holder_sim = _build_env(tmp_path, monkeypatch, label="sim", lag_s=0.25, physics="simulated")

    with h_real as real, h_sim as sim:
        real.run(0.5)
        sim.run(0.5)
        real.open()
        sim.open()

        # 1. Exact describe parity on everything except environment metadata (kind, physics, notice).
        d_real = real.runtime.describe()
        d_sim = sim.runtime.describe()
        assert d_real.backend.physics == "real" and d_sim.backend.physics == "simulated"
        assert [r.id for r in d_real.resources] == [r.id for r in d_sim.resources]
        assert d_real.concurrent_groups == d_sim.concurrent_groups
        assert d_real.frames == d_sim.frames
        assert [(p.profile, p.target, p.modes, p.limits) for p in d_real.profiles] == [
            (p.profile, p.target, p.modes, p.limits) for p in d_sim.profiles
        ]

        # 2. Same measurement script produces identical verdicts and <5 cm accuracy in both.
        v_real = _run_measurement_script(real, holder_real["walk"])  # type: ignore[arg-type]
        v_sim = _run_measurement_script(sim, holder_sim["walk"])  # type: ignore[arg-type]

        for key in ("too_far", "arm_smooth", "hand_pinch", "arm_outside_walk"):
            assert v_real[key] == v_sim[key], f"verdict mismatch on {key}: {v_real[key]} vs {v_sim[key]}"
        assert v_real["arm_smooth"] == "succeeded"
        assert v_real["hand_pinch"] == "succeeded"
        assert v_real["too_far"] == "limit_exceeded"
        assert v_real["arm_outside_walk"] == "failed"

        for dist in (0.3, 0.6):
            state_r, ach_r = v_real[f"move_{dist}"]  # type: ignore[misc]
            state_s, ach_s = v_sim[f"move_{dist}"]  # type: ignore[misc]
            assert state_r == state_s == "succeeded"
            assert ach_r == pytest.approx(dist, abs=0.05)
            assert ach_s == pytest.approx(dist, abs=0.05)

        t_state_r, t_ach_r = v_real["turn_30"]  # type: ignore[misc]
        t_state_s, t_ach_s = v_sim["turn_30"]  # type: ignore[misc]
        assert t_state_r == t_state_s == "succeeded"
        assert t_ach_r == pytest.approx(math.radians(30.0), abs=math.radians(3.0))
        assert t_ach_s == pytest.approx(math.radians(30.0), abs=math.radians(3.0))
