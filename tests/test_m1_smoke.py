"""Focused smoke & security regression tests for Module 1."""

from __future__ import annotations

import json
from pathlib import Path

import imageio
import numpy as np
import pytest
from pydantic import BaseModel, ValidationError

from robot_mem.contracts import (
    GoalSpec,
    GraspCall,
    MoveToCall,
    ObjectState,
    PlaceCall,
    PushAsideCall,
    RobotEnvAdapter,
    RobotState,
    SceneState,
    SkillResult,
)
from robot_mem.sim import RolloutRecorder, SafetyGate, SimAdapter
from robot_mem.sim.env import RESET_SETTLE_STEPS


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
    assert s1.objects["red_cube"].movable is True
    assert s1.objects["bin"].movable is False

    # Reset accounting: sim_steps starts cleanly at 0 after RESET_SETTLE_STEPS internal ticks
    assert s1.sim_steps == 0
    assert adapter.last_reset_settle_steps == RESET_SETTLE_STEPS
    assert adapter._env.episode_steps == 0

    r_move = adapter.execute_skill(MoveToCall(target_xyz=(0.0, 0.0, 1.0)))
    assert r_move.ok
    assert r_move.steps_taken > 0
    assert r_move.state_after.sim_steps == r_move.steps_taken
    assert adapter._env.episode_steps == r_move.steps_taken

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

    # 1. RAW_CONTROL_FORBIDDEN (top-level, nested, homoglyph, invisible Cf, nested BaseModel)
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

    # Fullwidth homoglyph '\uff43\uff54\uff52\uff4c' ("ctrl") and zero-width space '\u200b'
    r_homoglyph = adapter.execute_skill(
        {"skill": "move_to", "target_xyz": [0.0, 0.0, 1.0], "\uff43\uff54\uff52\uff4c": [1.0]}
    )
    assert r_homoglyph.status == "REJECTED_BY_SAFETY"
    assert r_homoglyph.safety_error is not None
    assert r_homoglyph.safety_error.code == "RAW_CONTROL_FORBIDDEN"

    r_cf = adapter.execute_skill(
        {"skill": "move_to", "target_xyz": [0.0, 0.0, 1.0], "\u200bqfrc_applied": [1.0]}
    )
    assert r_cf.status == "REJECTED_BY_SAFETY"
    assert r_cf.safety_error is not None
    assert r_cf.safety_error.code == "RAW_CONTROL_FORBIDDEN"

    class _NestedPayload(BaseModel):
        gripper_ctrl: float = 1.0

    r_model_nested = adapter.execute_skill(
        {"skill": "move_to", "target_xyz": [0.0, 0.0, 1.0], "nested": _NestedPayload()}
    )
    assert r_model_nested.status == "REJECTED_BY_SAFETY"
    assert r_model_nested.safety_error is not None
    assert r_model_nested.safety_error.code == "RAW_CONTROL_FORBIDDEN"

    # 2. UNKNOWN_SKILL
    r_unknown = adapter.execute_skill({"skill": "fly_away", "target": "red_cube"})
    assert r_unknown.status == "REJECTED_BY_SAFETY"
    assert r_unknown.skill is None
    assert r_unknown.safety_error is not None
    assert r_unknown.safety_error.code == "UNKNOWN_SKILL"

    # 3. SCHEMA_INVALID for NaN, huge int overflow (10**400), lone surrogate (\ud800), 10**5000 int
    r_nan = adapter.execute_skill(
        {"skill": "move_to", "target_xyz": [float("nan"), 0.0, 1.0]}
    )
    assert r_nan.status == "REJECTED_BY_SAFETY"
    assert r_nan.skill is None
    assert r_nan.raw_call is not None
    assert r_nan.safety_error is not None
    assert r_nan.safety_error.code == "SCHEMA_INVALID"
    json.loads(r_nan.model_dump_json())

    r_overflow = adapter.execute_skill(
        {"skill": "move_to", "target_xyz": [10**400, 0.0, 1.0]}
    )
    assert r_overflow.status == "REJECTED_BY_SAFETY"
    assert r_overflow.skill is None
    assert r_overflow.safety_error is not None
    assert r_overflow.safety_error.code == "SCHEMA_INVALID"
    json.loads(r_overflow.model_dump_json())

    r_surrogate = adapter.execute_skill(
        {"skill": "move_to", "target_xyz": [0.0, 0.0, 1.0], "\ud800key": "\ud800val", "big": 10**5000}
    )
    assert r_surrogate.status == "REJECTED_BY_SAFETY"
    assert r_surrogate.skill is None
    assert r_surrogate.safety_error is not None
    assert r_surrogate.safety_error.code == "SCHEMA_INVALID"
    parsed_json = json.loads(r_surrogate.model_dump_json())
    assert parsed_json["raw_call"]["big"] == "<int-out-of-range>"

    # Lone UTF-16 surrogates in valid schema string fields (Grasp/Place/PushAside)
    for bad_payload in (
        {"skill": "grasp", "target": "\ud800bad"},
        {"skill": "place", "destination": "\ud800bin"},
        {"skill": "push_aside", "target": "\ud800cube", "dx": 0.05, "dy": 0.0},
    ):
        r_bad_str = adapter.execute_skill(bad_payload)
        assert r_bad_str.status == "REJECTED_BY_SAFETY"
        assert r_bad_str.skill is None
        assert r_bad_str.safety_error is not None
        assert r_bad_str.safety_error.code == "SCHEMA_INVALID"
        json.loads(r_bad_str.model_dump_json())

    # 4. OUT_OF_WORKSPACE
    r_oob = adapter.execute_skill(MoveToCall(target_xyz=(0.95, 0.0, 1.0)))
    assert r_oob.status == "REJECTED_BY_SAFETY"
    assert r_oob.safety_error is not None
    assert r_oob.safety_error.code == "OUT_OF_WORKSPACE"
    assert r_oob.safety_error.bounds is not None
    assert set(r_oob.safety_error.bounds.keys()) == {"x", "y", "z"}

    # 5. VELOCITY_LIMIT_EXCEEDED & PARAM_OUT_OF_BOUNDS (including zero-vector push_aside)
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

    r_zero_push = adapter.execute_skill(PushAsideCall(target="red_cube", dx=0.0, dy=0.0))
    assert r_zero_push.status == "REJECTED_BY_SAFETY"
    assert r_zero_push.safety_error is not None
    assert r_zero_push.safety_error.code == "PARAM_OUT_OF_BOUNDS"

    # 6. OBJECT_NOT_FOUND
    r_missing = adapter.execute_skill(GraspCall(target="missing_cube"))
    assert r_missing.status == "REJECTED_BY_SAFETY"
    assert r_missing.safety_error is not None
    assert r_missing.safety_error.code == "OBJECT_NOT_FOUND"

    # 7. PRECONDITION_FAILED: place when empty, grasp/push immovable static bin
    r_place_empty = adapter.execute_skill(PlaceCall(destination="bin"))
    assert r_place_empty.status == "REJECTED_BY_SAFETY"
    assert r_place_empty.safety_error is not None
    assert r_place_empty.safety_error.code == "PRECONDITION_FAILED"

    r_grasp_bin = adapter.execute_skill(GraspCall(target="bin"))
    assert r_grasp_bin.status == "REJECTED_BY_SAFETY"
    assert r_grasp_bin.safety_error is not None
    assert r_grasp_bin.safety_error.code == "PRECONDITION_FAILED"

    r_push_bin = adapter.execute_skill(PushAsideCall(target="bin", dx=0.05, dy=0.0))
    assert r_push_bin.status == "REJECTED_BY_SAFETY"
    assert r_push_bin.safety_error is not None
    assert r_push_bin.safety_error.code == "PRECONDITION_FAILED"

    # Zero physics steps may run for rejected calls
    assert adapter.get_scene_state().sim_steps == steps_before


def test_safety_gate_workspace_ceiling_and_runtime_guards() -> None:
    # Tight z_max=0.92: PlaceCall including held_half_z must be rejected if it exceeds ceiling,
    # and grasp/move_to runtime steps must never push EE above z_max once inside workspace.
    tight_gate = SafetyGate(
        workspace_bounds={"x": [-0.30, 0.30], "y": [-0.35, 0.35], "z": [0.80, 0.92]}
    )
    # Direct unit checks on clamp_action / check_force bool & negative rejection
    with pytest.raises(ValueError):
        tight_gate.clamp_action(np.zeros(7), True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        tight_gate.clamp_action([True, 0, 0, 0, 0, 0, 0], 0.5)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        tight_gate.clamp_action([np.bool_(True), 0, 0, 0, 0, 0, 0], 0.5)  # type: ignore[arg-type]
    assert tight_gate.check_force(True) is not None  # type: ignore[arg-type]
    assert tight_gate.check_force(np.bool_(True)) is not None  # type: ignore[arg-type]
    assert tight_gate.check_force(-1.0) is not None

    with SimAdapter(safety_gate=tight_gate, camera_height=120, camera_width=160) as sim:
        sim.reset(seed=0)
        # First move inside the tight workspace ceiling (down from home z~1.018 to 0.89)
        r_down = sim.execute_skill(MoveToCall(target_xyz=(0.0, 0.0, 0.89)))
        assert r_down.ok
        assert r_down.state_after.robot.ee_xyz[2] <= 0.925

        # Grasp cube under tight z_max=0.92 -> lift must stay strictly within z_max on every step
        max_ee_z = [0.0]
        orig_step = sim._step_checked

        def _tracked_step(action: np.ndarray, speed: float):
            err = orig_step(action, speed)
            z = float(sim._env.get_ee_pose()[0][2])
            if z > max_ee_z[0]:
                max_ee_z[0] = z
            return err

        sim._step_checked = _tracked_step  # type: ignore[method-assign]
        try:
            r_grasp = sim.execute_skill(GraspCall(target="red_cube"))
        finally:
            sim._step_checked = orig_step  # type: ignore[method-assign]

        assert r_grasp.ok
        assert max_ee_z[0] <= 0.92
        assert r_grasp.state_after.robot.ee_xyz[2] <= 0.92

        # While holding red_cube, push_aside must be rejected (holding != None)
        r_push_hold = sim.execute_skill(PushAsideCall(target="red_cube", dx=0.05, dy=0.0))
        assert r_push_hold.status == "REJECTED_BY_SAFETY"
        assert r_push_hold.safety_error is not None
        assert r_push_hold.safety_error.code == "PRECONDITION_FAILED"

        # PlaceCall with surface_z=0.808 + release_height=0.10 + held_half_z=0.022 = 0.930 > 0.92
        r_place_hi = sim.execute_skill(PlaceCall(destination="bin", release_height=0.10))
        assert r_place_hi.status == "REJECTED_BY_SAFETY"
        assert r_place_hi.safety_error is not None
        assert r_place_hi.safety_error.code == "OUT_OF_WORKSPACE"


def test_recorder_and_keyframe_path_hardening(tmp_path: Path, adapter: SimAdapter) -> None:
    with pytest.raises(ValueError):
        RolloutRecorder(tmp_path / "../escape.mp4")
    with pytest.raises(ValueError):
        RolloutRecorder(tmp_path / "out.mp4", root_dir=tmp_path / "sub")
    with pytest.raises(ValueError):
        RolloutRecorder(tmp_path / "-flag.mp4")
    with pytest.raises(ValueError):
        RolloutRecorder(tmp_path / "bad.avi")
    with pytest.raises(ValueError):
        RolloutRecorder("bad\x00name.mp4")
    with pytest.raises(ValueError):
        RolloutRecorder(tmp_path / "ok.mp4", fps=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        RolloutRecorder(tmp_path / "ok.mp4", capture_every=False)  # type: ignore[arg-type]

    # Valid contained path succeeds construction & close
    rec = RolloutRecorder("rollout.mp4", root_dir=tmp_path)
    assert rec.output_path == (tmp_path / "rollout.mp4").resolve()
    rec.close()

    # SkillResult.keyframe_path rejects traversal and null bytes
    state = adapter.reset(seed=0)
    with pytest.raises(ValidationError):
        SkillResult(
            ok=True,
            skill=None,
            status="SUCCESS",
            verifier_signal="ok",
            steps_taken=0,
            duration_ms=1.0,
            state_after=state,
            task_success=False,
            keyframe_path="../secret.png",
        )
    with pytest.raises(ValidationError):
        SkillResult(
            ok=True,
            skill=None,
            status="SUCCESS",
            verifier_signal="ok",
            steps_taken=0,
            duration_ms=1.0,
            state_after=state,
            task_success=False,
            keyframe_path="frame\x00.png",
        )


def test_scripted_pick_and_place_with_mp4_recording(
    adapter: SimAdapter, tmp_path: Path
) -> None:
    mp4_path = tmp_path / "m1_smoke_rollout.mp4"
    with RolloutRecorder(mp4_path, fps=20, capture_every=2, root_dir=tmp_path) as recorder:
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


def test_force_limit_immediate_halt_without_extra_step() -> None:
    # Low force threshold (1.0 N < ~3.9 N Panda wrist baseline) triggers on step 1
    strict_gate = SafetyGate(max_force_norm=1.0)
    with SimAdapter(safety_gate=strict_gate, camera_height=120, camera_width=160) as sim:
        s0 = sim.reset(seed=0)
        assert s0.sim_steps == 0
        assert sim._env.episode_steps == 0

        res = sim.execute_skill(MoveToCall(target_xyz=(0.0, 0.0, 1.02)))
        assert not res.ok
        assert res.status == "EXECUTION_FAILED"
        assert res.verifier_signal == "collision_force_exceeded"
        assert res.safety_error is not None
        assert res.safety_error.code == "FORCE_LIMIT_EXCEEDED"
        # Immediate halt must execute ZERO extra forward physics steps after threshold detection
        assert res.steps_taken == 1
        assert res.state_after.sim_steps == 1
        assert sim._env.episode_steps == 1
        assert np.allclose(sim._env.sim.data.ctrl, 0.0)
        arm_vel_idxs = sim._env.robots[0]._ref_joint_vel_indexes
        assert np.allclose(sim._env.sim.data.qvel[arm_vel_idxs], 0.0)


def test_nudge_object_bounds_and_validation(adapter: SimAdapter) -> None:
    s0 = adapter.reset(seed=0)
    orig_pos = s0.objects["red_cube"].pos_xyz

    # Valid small nudge inside workspace succeeds
    s1 = adapter.nudge_object("red_cube", (0.02, 0.0, 0.0))
    assert abs((s1.objects["red_cube"].pos_xyz[0] - orig_pos[0]) - 0.02) < 1e-4

    # Invalid inputs and out-of-bounds nudges fail closed without mutating cube position
    before_pos = s1.objects["red_cube"].pos_xyz
    with pytest.raises(ValueError):
        adapter.nudge_object("bin", (0.01, 0.0, 0.0))  # static fixture
    with pytest.raises(ValueError):
        adapter.nudge_object("red_cube", (True, 0.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        adapter.nudge_object("red_cube", (np.bool_(False), 0.0, 0.0))  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        adapter.nudge_object("red_cube", (float("nan"), 0.0, 0.0))
    with pytest.raises(ValueError):
        adapter.nudge_object("red_cube", (0.30, 0.0, 0.0))  # > max_delta_m=0.25
    with pytest.raises(ValueError):
        adapter.nudge_object("red_cube", (0.0, 0.0, -0.10))  # below table z_min=0.80
    assert adapter.get_scene_state().objects["red_cube"].pos_xyz == before_pos


def test_scene_state_quaternion_and_consistency_validators(adapter: SimAdapter) -> None:
    valid = adapter.reset(seed=0)

    # Degenerate zero and non-unit quaternions must be rejected
    with pytest.raises(ValidationError):
        ObjectState(
            name="red_cube",
            pos_xyz=(0.0, 0.0, 0.82),
            quat_xyzw=(0.0, 0.0, 0.0, 0.0),
            bbox_xyz=(0.044, 0.044, 0.044),
            in_gripper=False,
            contact_with=[],
        )
    with pytest.raises(ValidationError):
        RobotState(
            ee_xyz=(0.0, 0.0, 1.0),
            ee_quat_xyzw=(2.0, 0.0, 0.0, 0.0),
            gripper_width=0.08,
            holding=None,
            ee_force_norm=3.0,
        )

    # Cross-field consistency: dangling robot.holding must fail
    bad_robot_dangling = valid.robot.model_copy(update={"holding": "ghost_cube"})
    with pytest.raises(ValidationError):
        SceneState(
            scene_id=valid.scene_id,
            seed=valid.seed,
            step=valid.step,
            sim_steps=valid.sim_steps,
            objects=valid.objects,
            robot=bad_robot_dangling,
            goal=valid.goal,
        )

    # Cross-field consistency: holding object with in_gripper=False must fail
    bad_robot_mismatch = valid.robot.model_copy(update={"holding": "red_cube"})
    with pytest.raises(ValidationError):
        SceneState(
            scene_id=valid.scene_id,
            seed=valid.seed,
            step=valid.step,
            sim_steps=valid.sim_steps,
            objects=valid.objects,
            robot=bad_robot_mismatch,
            goal=valid.goal,
        )

    # Cross-field consistency: missing goal.target_object or goal.destination must fail
    bad_goal = GoalSpec(
        instruction=valid.goal.instruction,
        target_object="missing_cube",
        destination="bin",
        destination_xyz=valid.goal.destination_xyz,
        success=False,
    )
    with pytest.raises(ValidationError):
        SceneState(
            scene_id=valid.scene_id,
            seed=valid.seed,
            step=valid.step,
            sim_steps=valid.sim_steps,
            objects=valid.objects,
            robot=valid.robot,
            goal=bad_goal,
        )
