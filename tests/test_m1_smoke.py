"""Minimal smoke tests for Module 1 (contracts, SafetyGate, SimAdapter, recorder)."""

from __future__ import annotations

import json
from pathlib import Path

import imageio
import pytest

from robot_mem.contracts import (
    GraspCall,
    MoveToCall,
    PlaceCall,
    RobotEnvAdapter,
)
from robot_mem.sim import RolloutRecorder, SimAdapter


@pytest.fixture(scope="module")
def adapter() -> SimAdapter:
    sim = SimAdapter(camera_height=160, camera_width=200)
    yield sim
    sim.close()


def test_deterministic_seed_reset_and_json_contract(adapter: SimAdapter) -> None:
    assert isinstance(adapter, RobotEnvAdapter)

    s1 = adapter.reset(seed=7)
    s2 = adapter.reset(seed=7)
    s3 = adapter.reset(seed=3)

    assert s1.objects["red_cube"].pos_xyz == s2.objects["red_cube"].pos_xyz
    assert s1.objects["red_cube"].quat_xyzw == s2.objects["red_cube"].quat_xyzw
    assert s1.objects["red_cube"].pos_xyz != s3.objects["red_cube"].pos_xyz
    assert "table" in s1.objects["red_cube"].contact_with

    # SceneState must be 100% JSON-serializable geometric + contact truth
    dumped = json.loads(s1.model_dump_json())
    assert dumped["scene_id"] == "tabletop_pick_place_seed_7"
    assert set(dumped["objects"].keys()) >= {"red_cube", "bin"}


def test_safety_gate_precondition_before_reset() -> None:
    fresh = SimAdapter(camera_height=120, camera_width=160)
    try:
        res = fresh.execute_skill({"skill": "move_to", "target_xyz": [0.0, 0.0, 1.0]})
        assert not res.ok
        assert res.status == "REJECTED_BY_SAFETY"
        assert res.safety_error is not None
        assert res.safety_error.code == "PRECONDITION_FAILED"
        assert res.verifier_signal == "safety_rejected"
        assert res.steps_taken == 0
    finally:
        fresh.close()


def test_safety_gate_rejections(adapter: SimAdapter) -> None:
    adapter.reset(seed=0)
    steps_before = adapter.get_scene_state().sim_steps

    # 1. RAW_CONTROL_FORBIDDEN (top-level and nested)
    r_raw = adapter.execute_skill(
        {"skill": "move_to", "target_xyz": [0.0, 0.0, 1.0], "ctrl": [0.0] * 7}
    )
    assert r_raw.status == "REJECTED_BY_SAFETY"
    assert r_raw.skill is None
    assert r_raw.raw_call is not None and "ctrl" in r_raw.raw_call
    assert r_raw.safety_error is not None
    assert r_raw.safety_error.code == "RAW_CONTROL_FORBIDDEN"
    assert r_raw.steps_taken == 0

    r_nested = adapter.execute_skill(
        {"skill": "grasp", "target": "red_cube", "extra": [{"TORQUE": 5.0}]}
    )
    assert r_nested.status == "REJECTED_BY_SAFETY"
    assert r_nested.skill is None
    assert r_nested.safety_error is not None
    assert r_nested.safety_error.code == "RAW_CONTROL_FORBIDDEN"

    # 2. UNKNOWN_SKILL
    r_unknown = adapter.execute_skill({"skill": "fly_away", "target": "red_cube"})
    assert r_unknown.status == "REJECTED_BY_SAFETY"
    assert r_unknown.skill is None
    assert r_unknown.safety_error is not None
    assert r_unknown.safety_error.code == "UNKNOWN_SKILL"

    # 3. SCHEMA_INVALID for NaN (and SkillResult remains valid JSON)
    r_nan = adapter.execute_skill(
        {"skill": "move_to", "target_xyz": [float("nan"), 0.0, 1.0]}
    )
    assert r_nan.status == "REJECTED_BY_SAFETY"
    assert r_nan.skill is None
    assert r_nan.raw_call is not None
    assert r_nan.safety_error is not None
    assert r_nan.safety_error.code == "SCHEMA_INVALID"
    json.loads(r_nan.model_dump_json())

    # 4. OUT_OF_WORKSPACE
    r_oob = adapter.execute_skill(MoveToCall(target_xyz=(0.95, 0.0, 1.0)))
    assert r_oob.status == "REJECTED_BY_SAFETY"
    assert r_oob.safety_error is not None
    assert r_oob.safety_error.code == "OUT_OF_WORKSPACE"
    assert r_oob.safety_error.bounds is not None
    assert set(r_oob.safety_error.bounds.keys()) == {"x", "y", "z"}

    # 5. VELOCITY_LIMIT_EXCEEDED & PARAM_OUT_OF_BOUNDS
    r_vel = adapter.execute_skill(
        {"skill": "push_aside", "target": "red_cube", "dx": 0.05, "dy": 0.0, "speed_scale": 0.95}
    )
    assert r_vel.status == "REJECTED_BY_SAFETY"
    assert r_vel.safety_error is not None
    assert r_vel.safety_error.code == "VELOCITY_LIMIT_EXCEEDED"
    assert r_vel.safety_error.bounds == {"speed_scale": [0.1, 0.8]}

    r_param = adapter.execute_skill(GraspCall(target="red_cube", z_offset=0.25))
    assert r_param.status == "REJECTED_BY_SAFETY"
    assert r_param.safety_error is not None
    assert r_param.safety_error.code == "PARAM_OUT_OF_BOUNDS"
    assert r_param.safety_error.bounds == {"z_offset": [-0.03, 0.05]}

    # 6. OBJECT_NOT_FOUND
    r_missing = adapter.execute_skill(GraspCall(target="missing_cube"))
    assert r_missing.status == "REJECTED_BY_SAFETY"
    assert r_missing.safety_error is not None
    assert r_missing.safety_error.code == "OBJECT_NOT_FOUND"

    # 7. PRECONDITION_FAILED for place when gripper is empty
    r_place_empty = adapter.execute_skill(PlaceCall(destination="bin"))
    assert r_place_empty.status == "REJECTED_BY_SAFETY"
    assert r_place_empty.safety_error is not None
    assert r_place_empty.safety_error.code == "PRECONDITION_FAILED"

    # Zero physics steps may run for rejected calls
    assert adapter.get_scene_state().sim_steps == steps_before


def test_scripted_pick_and_place_with_mp4_recording(
    adapter: SimAdapter, tmp_path: Path
) -> None:
    mp4_path = tmp_path / "m1_smoke_rollout.mp4"
    with RolloutRecorder(mp4_path, fps=20, capture_every=2) as recorder:
        adapter.attach_recorder(recorder)
        try:
            adapter.reset(seed=0)
            r_grasp = adapter.execute_skill(GraspCall(target="red_cube"))
            assert r_grasp.ok and r_grasp.status == "SUCCESS"
            assert r_grasp.verifier_signal == "ok"
            assert r_grasp.state_after.robot.holding == "red_cube"

            r_place = adapter.execute_skill(PlaceCall(destination="bin"))
            assert r_place.ok and r_place.status == "SUCCESS"
            assert r_place.verifier_signal == "ok"
            assert r_place.task_success is True
            assert r_place.state_after.goal.success is True
        finally:
            adapter.attach_recorder(None)

    assert mp4_path.exists()
    assert mp4_path.stat().st_size > 0
    reader = imageio.get_reader(str(mp4_path))
    try:
        frames = [frame for frame in reader]
    finally:
        reader.close()
    assert len(frames) > 10
    assert frames[0].ndim == 3 and frames[0].shape[2] == 3
