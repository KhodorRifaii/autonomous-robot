"""Phase 3A tests for M4 Bounded Residual Skill Environment (ResidualSkillEnv).

Covers:
- Additive contracts (RESIDUAL_* constants & frozen strict ResidualEnvSpec)
- Shared pure helpers: extract_residual_obs, action_to_param_deltas,
  apply_residual_to_skill_call, nominal_skill_for_state
- Fail-closed SafetyGate & adversarial input rejection (NaN/Inf/bool/NFKC raw keys)
- Gymnasium 1.4 & Stable-Baselines3 check_env(env, warn=True) parity
- Deterministic reset(seed=...) across single and multi-scenario switching
- Tiny CPU PPO .learn(total_timesteps=32) + SAC instantiation smoke test
- Clean idempotent close() teardown
"""

from __future__ import annotations

import math
import warnings

import numpy as np
import pytest
from pydantic import ValidationError
from stable_baselines3 import PPO, SAC
from stable_baselines3.common.env_checker import check_env

import robot_mem.sim as sim_pkg
from robot_mem.contracts import (
    RESIDUAL_ACTION_DIM,
    RESIDUAL_ACTION_NAMES,
    RESIDUAL_ACTION_SCALES,
    RESIDUAL_ENV_SCHEMA_VERSION,
    RESIDUAL_OBS_DIM,
    VERIFIER_SIGNALS,
    GoalSpec,
    GraspCall,
    MoveToCall,
    ObjectState,
    PerturbationConfig,
    PlaceCall,
    PushAsideCall,
    ResidualEnvSpec,
    RobotState,
    SceneState,
)
from robot_mem.planner.scene_graph import build_scene_graph
from robot_mem.sim.residual_env import (
    ResidualSkillEnv,
    action_to_param_deltas,
    apply_residual_to_skill_call,
    extract_residual_obs,
    nominal_skill_for_state,
)
from robot_mem.sim.safety import PARAM_BOUNDS, SPEED_BOUNDS, SafetyGate


def _make_scene_state(
    *,
    scene_id: str = "tabletop_pick_place_seed_0",
    holding: str | None = None,
    ee_xyz: tuple[float, float, float] = (0.0, 0.0, 1.05),
    ee_force_norm: float = 12.0,
    target_pos: tuple[float, float, float] = (0.02, -0.08, 0.822),
    dest_pos: tuple[float, float, float] = (0.0, 0.18, 0.804),
    include_obstacle: bool = False,
    obstacle_pos: tuple[float, float, float] = (0.02, -0.08, 0.884),
    obstacle_movable: bool = True,
    target_present: bool = True,
) -> SceneState:
    objects: dict[str, ObjectState] = {
        "bin": ObjectState(
            name="bin",
            pos_xyz=dest_pos,
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            bbox_xyz=(0.18, 0.18, 0.008),
            in_gripper=False,
            contact_with=["table"],
            movable=False,
        )
    }
    if target_present:
        objects["red_cube"] = ObjectState(
            name="red_cube",
            pos_xyz=target_pos,
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            bbox_xyz=(0.044, 0.044, 0.044),
            in_gripper=(holding == "red_cube"),
            contact_with=[] if holding == "red_cube" else ["table"],
            movable=True,
        )
    if include_obstacle:
        objects["obstacle"] = ObjectState(
            name="obstacle",
            pos_xyz=obstacle_pos,
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            bbox_xyz=(0.068, 0.108, 0.080),
            in_gripper=(holding == "obstacle"),
            contact_with=["table"],
            movable=obstacle_movable,
        )
    return SceneState(
        scene_id=scene_id if target_present else "uninitialized",
        seed=0,
        step=0,
        sim_steps=0,
        objects=objects,
        robot=RobotState(
            ee_xyz=ee_xyz,
            ee_quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            gripper_width=0.04 if holding else 0.08,
            holding=holding,
            ee_force_norm=ee_force_norm,
        ),
        goal=GoalSpec(
            instruction="Pick up red_cube and place it inside bin.",
            target_object="red_cube",
            destination="bin",
            destination_xyz=dest_pos,
            success=False,
        ),
    )


class TestResidualContractsAndExports:
    def test_constants_and_reexports(self) -> None:
        assert RESIDUAL_ENV_SCHEMA_VERSION == "residual_skill_env_v1"
        assert RESIDUAL_OBS_DIM == 35
        assert RESIDUAL_ACTION_DIM == 6
        assert RESIDUAL_ACTION_NAMES == (
            "z_offset_delta",
            "speed_scale_delta",
            "approach_pitch_deg_delta",
            "push_dx_delta",
            "push_dy_delta",
            "release_height_delta",
        )
        assert RESIDUAL_ACTION_SCALES == {
            "z_offset_delta": 0.025,
            "speed_scale_delta": 0.35,
            "approach_pitch_deg_delta": 20.0,
            "push_dx_delta": 0.10,
            "push_dy_delta": 0.10,
            "release_height_delta": 0.03,
        }

        expected_sim_exports = (
            "RESIDUAL_ENV_SCHEMA_VERSION",
            "RESIDUAL_OBS_DIM",
            "RESIDUAL_ACTION_DIM",
            "RESIDUAL_ACTION_NAMES",
            "RESIDUAL_ACTION_SCALES",
            "ResidualEnvSpec",
            "ResidualSkillEnv",
            "extract_residual_obs",
            "action_to_param_deltas",
            "apply_residual_to_skill_call",
            "nominal_skill_for_state",
        )
        for name in expected_sim_exports:
            assert hasattr(sim_pkg, name), f"robot_mem.sim missing export {name!r}"
            assert name in sim_pkg.__all__, f"{name!r} missing from robot_mem.sim.__all__"

    def test_residual_env_spec_frozen_and_strict(self) -> None:
        spec = ResidualEnvSpec()
        assert spec.schema_version == RESIDUAL_ENV_SCHEMA_VERSION
        assert spec.obs_dim == 35
        assert spec.action_dim == 6
        assert spec.action_names == RESIDUAL_ACTION_NAMES
        assert spec.obs_clip_low == -10.0
        assert spec.obs_clip_high == 10.0

        with pytest.raises(ValidationError):
            spec.obs_dim = 40  # type: ignore[misc]
        with pytest.raises(ValidationError):
            ResidualEnvSpec(extra_field=1)  # type: ignore[call-arg]
        with pytest.raises(ValidationError):
            ResidualEnvSpec(obs_clip_low=float("nan"))
        with pytest.raises(ValidationError):
            ResidualEnvSpec(obs_clip_high=float("inf"))
        with pytest.raises(ValidationError):
            ResidualEnvSpec(obs_dim=True)  # type: ignore[arg-type]
        with pytest.raises(ValidationError):
            ResidualEnvSpec(obs_clip_low=5.0, obs_clip_high=5.0)
        with pytest.raises(ValidationError):
            ResidualEnvSpec(action_dim=6, action_names=("a", "b"))


class TestExtractResidualObs:
    def test_layout_dtype_bounds_and_parity(self) -> None:
        state = _make_scene_state(
            holding="red_cube",
            ee_xyz=(0.05, -0.04, 0.96),
            ee_force_norm=300.0,
            target_pos=(0.05, -0.04, 0.95),
            dest_pos=(0.0, 0.18, 0.804),
        )
        sg = build_scene_graph(state)
        obs_auto = extract_residual_obs(
            state,
            None,
            last_verifier_signal="object_slipped_during_lift",
            step_index=3,
            max_steps=8,
        )
        obs_given = extract_residual_obs(
            state,
            sg,
            last_verifier_signal="object_slipped_during_lift",
            step_index=3,
            max_steps=8,
        )

        assert obs_auto.shape == (RESIDUAL_OBS_DIM,)
        assert obs_auto.dtype == np.float32
        assert np.all(np.isfinite(obs_auto))
        assert np.all((obs_auto >= -10.0) & (obs_auto <= 10.0))
        assert np.array_equal(obs_auto, obs_given)

        np.testing.assert_allclose(obs_auto[0:3], [0.05, -0.04, 0.96], atol=1e-6)
        assert obs_auto[3] == pytest.approx(0.04)
        assert obs_auto[4] == pytest.approx(1.0)
        assert obs_auto[5] == pytest.approx(2.0)  # clipped 300 / 120 -> 2.0
        np.testing.assert_allclose(obs_auto[6:9], [0.05, -0.04, 0.95], atol=1e-6)
        np.testing.assert_allclose(obs_auto[9:12], [0.0, 0.0, -0.01], atol=1e-6)
        np.testing.assert_allclose(obs_auto[12:15], [0.0, 0.18, 0.804], atol=1e-6)
        np.testing.assert_allclose(obs_auto[15:18], [-0.05, 0.22, -0.146], atol=1e-6)
        assert obs_auto[18] == pytest.approx(0.0)
        np.testing.assert_allclose(obs_auto[19:22], [0.0, 0.0, 0.0], atol=1e-6)
        assert obs_auto[22] == pytest.approx(3.0 / 8.0)

        sig_idx = VERIFIER_SIGNALS.index("object_slipped_during_lift")
        expected_one_hot = np.zeros(len(VERIFIER_SIGNALS), dtype=np.float32)
        expected_one_hot[sig_idx] = 1.0
        np.testing.assert_array_equal(obs_auto[23:35], expected_one_hot)

    def test_blocked_obstacle_and_unknown_signal_and_no_oracle_leakage(self) -> None:
        state_a = _make_scene_state(
            scene_id="tabletop_pick_place_seed_0",
            include_obstacle=True,
            target_pos=(0.0, -0.08, 0.822),
            obstacle_pos=(0.01, -0.08, 0.884),
        )
        state_b = _make_scene_state(
            scene_id="tabletop_slippery_grasp_seed_0",
            include_obstacle=True,
            target_pos=(0.0, -0.08, 0.822),
            obstacle_pos=(0.01, -0.08, 0.884),
        )
        obs_a = extract_residual_obs(state_a, last_verifier_signal="unknown_signal", step_index=10, max_steps=8)
        obs_b = extract_residual_obs(state_b, last_verifier_signal="unknown_signal", step_index=10, max_steps=8)

        assert np.array_equal(obs_a, obs_b)
        assert obs_a[18] == pytest.approx(1.0)
        np.testing.assert_allclose(obs_a[19:22], [0.01, 0.0, 0.062], atol=1e-6)
        assert obs_a[22] == pytest.approx(1.0)
        np.testing.assert_array_equal(obs_a[23:35], np.zeros(12, dtype=np.float32))

    def test_missing_target_fallback(self) -> None:
        state = _make_scene_state(target_present=False)
        obs = extract_residual_obs(state)
        assert obs.shape == (RESIDUAL_OBS_DIM,)
        assert obs.dtype == np.float32
        np.testing.assert_allclose(obs[6:12], np.zeros(6), atol=1e-6)
        np.testing.assert_allclose(obs[15:22], np.zeros(7), atol=1e-6)

    def test_large_step_index_and_max_steps_no_overflow(self) -> None:
        state = _make_scene_state()
        obs = extract_residual_obs(state, step_index=10**400, max_steps=8)
        assert obs[22] == pytest.approx(1.0)
        assert np.all(np.isfinite(obs))

        obs_huge_max = extract_residual_obs(state, step_index=10**400, max_steps=2 * 10**400)
        assert obs_huge_max[22] == pytest.approx(0.5)
        assert np.all(np.isfinite(obs_huge_max))

        obs_neg = extract_residual_obs(state, step_index=-5, max_steps=8)
        assert obs_neg[22] == pytest.approx(0.0)

    def test_straddling_arch_overhang_fallback_and_skip_rules(self) -> None:
        # Mimics real blocking_obstacle geometry where arch z_min <= cube z_max so
        # scene_graph emits near(obstacle) without blocked_top_by(obstacle).
        arch_state = _make_scene_state(
            include_obstacle=True,
            target_pos=(0.0367, -0.0748, 0.8219),
            obstacle_pos=(0.0367, -0.0748, 0.8399),
            obstacle_movable=True,
        )
        sg = build_scene_graph(arch_state)
        assert all(
            not r.startswith("blocked_top_by(")
            for r in sg["objects"]["red_cube"]["relations"]
        )
        obs = extract_residual_obs(arch_state, sg)
        assert obs[18] == pytest.approx(1.0)
        nom = nominal_skill_for_state(arch_state, sg)
        assert isinstance(nom, PushAsideCall)
        assert nom.target == "obstacle"

        # Immovable overhanging obstacle still sets obs[18]=1.0 but nominal skips push
        immovable_arch = _make_scene_state(
            include_obstacle=True,
            target_pos=(0.0367, -0.0748, 0.8219),
            obstacle_pos=(0.0367, -0.0748, 0.8399),
            obstacle_movable=False,
        )
        assert extract_residual_obs(immovable_arch)[18] == pytest.approx(1.0)
        assert isinstance(nominal_skill_for_state(immovable_arch), GraspCall)

        # Held obstacle is skipped
        held_arch = _make_scene_state(
            holding="obstacle",
            target_pos=(0.0367, -0.0748, 0.8219),
            include_obstacle=True,
            obstacle_pos=(0.0367, -0.0748, 0.8399),
        )
        assert extract_residual_obs(held_arch)[18] == pytest.approx(0.0)


class TestActionAndResidualHelpers:
    def test_action_to_param_deltas_scaling_clipping_and_filtering(self) -> None:
        raw = np.array([2.0, -0.5, 0.5, -2.0, 0.25, 1.0], dtype=np.float32)
        full = action_to_param_deltas(raw)
        assert set(full.keys()) == {
            "z_offset",
            "speed_scale",
            "approach_pitch_deg",
            "dx",
            "dy",
            "release_height",
        }
        assert full["z_offset"] == pytest.approx(0.025)
        assert full["speed_scale"] == pytest.approx(-0.175)
        assert full["approach_pitch_deg"] == pytest.approx(10.0)
        assert full["dx"] == pytest.approx(-0.10)
        assert full["dy"] == pytest.approx(0.025)
        assert full["release_height"] == pytest.approx(0.03)

        assert set(action_to_param_deltas(raw, skill_name="grasp").keys()) == {
            "z_offset",
            "speed_scale",
            "approach_pitch_deg",
        }
        assert set(action_to_param_deltas(raw, skill_name="place").keys()) == {
            "speed_scale",
            "release_height",
        }
        assert set(action_to_param_deltas(raw, skill_name="push_aside").keys()) == {
            "dx",
            "dy",
            "speed_scale",
        }
        assert set(action_to_param_deltas(raw, skill_name="move_to").keys()) == {
            "speed_scale",
        }

    @pytest.mark.parametrize(
        "bad_action",
        [
            [float("nan"), 0.0, 0.0, 0.0, 0.0, 0.0],
            [0.0, float("inf"), 0.0, 0.0, 0.0, 0.0],
            [0.0, 0.0, float("-inf"), 0.0, 0.0, 0.0],
            [True, 0.0, 0.0, 0.0, 0.0, 0.0],
            np.array([False, True, False, False, False, False], dtype=np.bool_),
            np.zeros((5,), dtype=np.float32),
            np.zeros((2, 3), dtype=np.float32),
            [10**400, 0.0, 0.0, 0.0, 0.0, 0.0],
            "not_an_action",
            b"123456",
            bytearray(b"123456"),
            memoryview(b"123456"),
        ],
    )
    def test_action_to_param_deltas_rejects_invalid_inputs(self, bad_action: object) -> None:
        with pytest.raises(ValueError):
            action_to_param_deltas(bad_action)  # type: ignore[arg-type]

    def test_action_to_param_deltas_rejects_unknown_skill(self) -> None:
        with pytest.raises(ValueError):
            action_to_param_deltas(np.zeros(6, dtype=np.float32), skill_name="set_torque")

    def test_apply_residual_per_skill_and_zero_push_guard(self) -> None:
        # Grasp: angled iff clamped pitch > 0, clamped into PARAM_BOUNDS / SPEED_BOUNDS
        base_grasp = GraspCall(target="red_cube", z_offset=0.0, approach_pitch_deg=0.0, speed_scale=0.5)
        angled = apply_residual_to_skill_call(
            base_grasp,
            {"z_offset": -0.5, "approach_pitch_deg": 15.0, "speed_scale": 10.0},
        )
        assert isinstance(angled, GraspCall)
        assert angled.z_offset == pytest.approx(PARAM_BOUNDS["z_offset"][0])
        assert angled.approach_pitch_deg == pytest.approx(15.0)
        assert angled.approach == "angled"
        assert angled.speed_scale == pytest.approx(SPEED_BOUNDS["grasp"][1])

        top_down = apply_residual_to_skill_call(
            angled,
            {"approach_pitch_deg": -50.0, "speed_scale": -5.0},
        )
        assert isinstance(top_down, GraspCall)
        assert top_down.approach_pitch_deg == pytest.approx(0.0)
        assert top_down.approach == "top_down"
        assert top_down.speed_scale == pytest.approx(SPEED_BOUNDS["grasp"][0])

        # Place: honors place_speed_scale and release_height
        base_place = PlaceCall(destination="bin", release_height=0.04, speed_scale=0.5)
        placed = apply_residual_to_skill_call(
            base_place,
            {"release_height": -0.02, "place_speed_scale": -0.2},
        )
        assert isinstance(placed, PlaceCall)
        assert placed.release_height == pytest.approx(0.02)
        assert placed.speed_scale == pytest.approx(0.3)

        # PushAside: zero-vector guard preserves original (dx, dy) when cancelled
        base_push = PushAsideCall(target="obstacle", dx=0.10, dy=0.0, speed_scale=0.4)
        cancelled = apply_residual_to_skill_call(
            base_push,
            np.array([0.0, 0.0, 0.0, -1.0, 0.0, 0.0], dtype=np.float32),
        )
        assert isinstance(cancelled, PushAsideCall)
        assert cancelled.dx == pytest.approx(0.10)
        assert cancelled.dy == pytest.approx(0.0)
        assert math.hypot(cancelled.dx, cancelled.dy) >= 1e-3

        shifted = apply_residual_to_skill_call(
            base_push,
            {"dx": 0.05, "dy": -0.04, "speed_scale": 1.0},
        )
        assert isinstance(shifted, PushAsideCall)
        assert shifted.dx == pytest.approx(0.15)
        assert shifted.dy == pytest.approx(-0.04)
        assert shifted.speed_scale == pytest.approx(SPEED_BOUNDS["push_aside"][1])

        # MoveTo: speed_scale only
        base_move = MoveToCall(target_xyz=(0.0, 0.0, 1.0), speed_scale=0.5)
        moved = apply_residual_to_skill_call(base_move, np.array([1.0, -1.0, 1.0, 1.0, 1.0, 1.0], dtype=np.float32))
        assert isinstance(moved, MoveToCall)
        assert moved.speed_scale == pytest.approx(0.15)

        # PushAside: zero/near-zero base vector still rejected even when safety_gate=None
        for zero_dx, zero_dy in ((0.0, 0.0), (1e-4, 0.0)):
            zero_push = PushAsideCall(target="obstacle", dx=zero_dx, dy=zero_dy, speed_scale=0.4)
            with pytest.raises(ValueError, match="PushAsideCall"):
                apply_residual_to_skill_call(zero_push, {}, safety_gate=None)
            with pytest.raises(ValueError, match="PushAsideCall"):
                apply_residual_to_skill_call(
                    zero_push,
                    np.zeros(RESIDUAL_ACTION_DIM, dtype=np.float32),
                    safety_gate=None,
                )

    @pytest.mark.parametrize(
        "bad_residual",
        [
            {"ctrl": 0.1},
            {"qfrc_applied": 0.1},
            {"torque": 0.1},
            {"\uff43\uff54\uff52\uff4c": 0.1},  # fullwidth NFKC homoglyph "ctrl"
            {"c\u200btrl": 0.1},  # zero-width Cf char inside "ctrl"
            {"unknown_param": 0.1},
            {"z_offset": True},
            {"z_offset": float("nan")},
            {"z_offset": float("inf")},
            {"z_offset": 10**400},
        ],
    )
    def test_apply_residual_rejects_forbidden_and_invalid_residuals(self, bad_residual: dict[str, object]) -> None:
        base_grasp = GraspCall(target="red_cube")
        with pytest.raises(ValueError):
            apply_residual_to_skill_call(base_grasp, bad_residual)  # type: ignore[arg-type]

    def test_apply_residual_rejects_bad_base_and_enforces_safety_gate(self) -> None:
        with pytest.raises(ValueError):
            apply_residual_to_skill_call({"skill": "grasp", "target": "red_cube", "ctrl": [0.0] * 7}, {})
        with pytest.raises(ValueError):
            apply_residual_to_skill_call({"skill": "raw_motor", "target": "red_cube"}, {})

        # Reject model_construct bypasses carrying NaN or injected forbidden attributes
        forged_nan = GraspCall.model_construct(
            skill="grasp",
            target="red_cube",
            approach="top_down",
            z_offset=float("nan"),
            approach_pitch_deg=0.0,
            speed_scale=0.5,
        )
        with pytest.raises(ValueError):
            apply_residual_to_skill_call(forged_nan, {})

        forged_ctrl = GraspCall.model_construct(
            skill="grasp",
            target="red_cube",
            approach="top_down",
            z_offset=0.0,
            approach_pitch_deg=0.0,
            speed_scale=0.5,
        )
        object.__setattr__(forged_ctrl, "\uff43\uff54\uff52\uff4c", [0.0] * 7)
        with pytest.raises(ValueError):
            apply_residual_to_skill_call(forged_ctrl, {})

        state = _make_scene_state()
        strict_gate = SafetyGate(workspace_bounds={"x": [-0.30, 0.30], "y": [-0.35, 0.35], "z": [0.95, 1.30]})
        with pytest.raises(ValueError):
            apply_residual_to_skill_call(
                GraspCall(target="red_cube"),
                np.zeros(6, dtype=np.float32),
                safety_gate=strict_gate,
                scene_state=state,
            )

        with pytest.raises(ValueError):
            apply_residual_to_skill_call(
                GraspCall(target="red_cube"),
                np.zeros(6, dtype=np.float32),
                safety_gate=strict_gate,
                scene_state=None,
            )

        ok_gate = SafetyGate()
        validated = apply_residual_to_skill_call(
            GraspCall(target="red_cube"),
            np.zeros(6, dtype=np.float32),
            safety_gate=ok_gate,
            scene_state=state,
        )
        assert isinstance(validated, GraspCall)

    def test_nominal_skill_for_state_branches(self) -> None:
        # 1. Holding target -> place
        holding_state = _make_scene_state(holding="red_cube")
        place_call = nominal_skill_for_state(holding_state)
        assert isinstance(place_call, PlaceCall)
        assert place_call.destination == "bin"

        # 2. Blocked by movable obstacle on left -> push +X toward center
        blocked_left = _make_scene_state(
            include_obstacle=True,
            target_pos=(-0.05, -0.08, 0.822),
            obstacle_pos=(-0.05, -0.08, 0.884),
        )
        push_right = nominal_skill_for_state(blocked_left)
        assert isinstance(push_right, PushAsideCall)
        assert push_right.target == "obstacle"
        assert push_right.dx == pytest.approx(0.10)
        assert push_right.dy == pytest.approx(0.0)
        assert push_right.speed_scale == pytest.approx(0.4)

        # 3. Blocked by movable obstacle on right -> push -X toward center
        blocked_right = _make_scene_state(
            include_obstacle=True,
            target_pos=(0.05, -0.08, 0.822),
            obstacle_pos=(0.05, -0.08, 0.884),
        )
        push_left = nominal_skill_for_state(blocked_right)
        assert isinstance(push_left, PushAsideCall)
        assert push_left.dx == pytest.approx(-0.10)

        # 4. Unblocked -> grasp
        clean_state = _make_scene_state()
        grasp_call = nominal_skill_for_state(clean_state)
        assert isinstance(grasp_call, GraspCall)
        assert grasp_call.target == "red_cube"
        assert grasp_call.z_offset == pytest.approx(0.0)
        assert grasp_call.speed_scale == pytest.approx(0.5)


class TestResidualSkillEnvIntegration:
    def test_sb3_check_env_clean_and_perturbation_zero_warnings(self) -> None:
        for scenario, render_mode in (("clean", "rgb_array"), ("slippery_grasp", None)):
            env = ResidualSkillEnv(
                scenario=scenario,  # type: ignore[arg-type]
                max_steps=4,
                camera_height=64,
                camera_width=64,
                render_mode=render_mode,
            )
            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    check_env(
                        env,
                        warn=True,
                        skip_render_check=(render_mode is None),
                    )
                sb3_warnings = [
                    str(w.message)
                    for w in caught
                    if "stable_baselines3" in (w.filename or "")
                    or "gymnasium" in (w.filename or "")
                ]
                assert not sb3_warnings, f"Unexpected SB3/Gym warnings on {scenario}: {sb3_warnings}"
            finally:
                env.close()

    def test_deterministic_reset_multi_scenario_render_and_close(self) -> None:
        env = ResidualSkillEnv(
            scenarios=("clean", "blocking_obstacle"),
            max_steps=4,
            camera_height=64,
            camera_width=80,
            render_mode="rgb_array",
        )
        try:
            obs1, info1 = env.reset(seed=7)
            obs2, info2 = env.reset(seed=7)
            assert obs1.shape == (RESIDUAL_OBS_DIM,)
            assert obs1.dtype == np.float32
            assert np.array_equal(obs1, obs2)
            assert info1 == info2
            assert info1["seed"] == 7
            assert info1["schema_version"] == RESIDUAL_ENV_SCHEMA_VERSION
            assert info1["scenario"] in ("clean", "blocking_obstacle")

            frame = env.render()
            assert frame is not None
            assert frame.shape == (64, 80, 3)
            assert frame.dtype == np.uint8

            # Exercise multi-scenario switching without OpenGL leaks and verify blocking_obstacle obs
            seen_scenarios = {info1["scenario"]}
            for s in range(1, 8):
                obs_s, info_s = env.reset(seed=s)
                seen_scenarios.add(info_s["scenario"])
                if info_s["scenario"] == "blocking_obstacle":
                    # Obstacle arch is present and observable via blocker_rel_xyz [19:22]
                    assert float(np.linalg.norm(obs_s[19:22])) > 1e-3
                if len(seen_scenarios) == 2 and info_s["scenario"] == "blocking_obstacle":
                    break
            assert len(seen_scenarios) == 2
        finally:
            env.close()
            env.close()  # idempotent

        with pytest.raises(RuntimeError):
            env.step(np.zeros(RESIDUAL_ACTION_DIM, dtype=np.float32))
        with pytest.raises(RuntimeError):
            env.render()

    def test_fail_closed_step_inputs_and_safety_gate_rejection(self) -> None:
        tight_gate = SafetyGate(
            workspace_bounds={"x": [-0.30, 0.30], "y": [-0.35, 0.35], "z": [0.95, 1.30]}
        )
        env = ResidualSkillEnv(
            scenario="clean",
            max_steps=2,
            safety_gate=tight_gate,
            camera_height=64,
            camera_width=64,
        )
        try:
            env.reset(seed=0)
            for bad in (
                np.array([np.nan, 0, 0, 0, 0, 0], dtype=np.float32),
                np.array([0, np.inf, 0, 0, 0, 0], dtype=np.float32),
                np.array([True, False, False, False, False, False], dtype=np.bool_),
                [True, 0.0, 0.0, 0.0, 0.0, 0.0],
                memoryview(b"123456"),
                np.zeros((4,), dtype=np.float32),
            ):
                with pytest.raises(ValueError):
                    env.step(bad)  # type: ignore[arg-type]

            # Valid action still passes through SafetyGate and gets rejected on tight Z bound
            obs, reward, terminated, truncated, info = env.step(np.zeros(6, dtype=np.float32))
            assert obs.shape == (RESIDUAL_OBS_DIM,)
            assert info["safety_violation"] is True
            assert info["verifier_signal"] == "safety_rejected"
            assert info["task_success"] is False
            assert reward <= -2.0
            assert terminated is False
            assert truncated is False

            # Second step hits max_steps -> truncated=True, terminated=False
            _, _, terminated2, truncated2, _ = env.step(np.zeros(6, dtype=np.float32))
            assert terminated2 is False
            assert truncated2 is True
            assert env.render() is None
        finally:
            env.close()

    def test_clean_zero_residual_terminates_and_ppo_sac_smoke(self) -> None:
        env = ResidualSkillEnv(
            perturbation=PerturbationConfig(scenario="clean"),
            max_steps=4,
            camera_height=64,
            camera_width=64,
        )
        try:
            obs, _ = env.reset(seed=0)
            assert obs.shape == (RESIDUAL_OBS_DIM,)
            terminated = False
            truncated = False
            for _ in range(4):
                obs, reward, terminated, truncated, info = env.step(
                    np.zeros(RESIDUAL_ACTION_DIM, dtype=np.float32)
                )
                assert math.isfinite(reward)
                if terminated or truncated:
                    break
            assert terminated is True
            assert truncated is False
            assert info["task_success"] is True

            # Tiny CPU PPO .learn(total_timesteps=32) smoke test
            ppo = PPO(
                "MlpPolicy",
                env,
                device="cpu",
                n_steps=16,
                batch_size=8,
                n_epochs=2,
                seed=0,
                verbose=0,
            )
            ppo.learn(total_timesteps=32)

            # SAC instantiation + deterministic predict smoke test
            sac = SAC(
                "MlpPolicy",
                env,
                device="cpu",
                buffer_size=64,
                learning_starts=2,
                batch_size=4,
                seed=0,
                verbose=0,
            )
            obs_eval, _ = env.reset(seed=1)
            pred_action, _ = sac.predict(obs_eval, deterministic=True)
            assert pred_action.shape == (RESIDUAL_ACTION_DIM,)
            assert np.all(np.isfinite(pred_action))
        finally:
            env.close()

    def test_init_rejects_invalid_scenarios_and_camera_bounds(self) -> None:
        for bad_scenarios in (
            123,
            {"clean"},
            {"clean": 1},
            "clean",
            b"clean",
            bytearray(b"clean"),
            memoryview(b"clean"),
            [],
            (),
        ):
            with pytest.raises(ValueError):
                ResidualSkillEnv(scenarios=bad_scenarios)  # type: ignore[arg-type]

        for bad_h, bad_w in (
            (0, 160),
            (120, 0),
            (-1, 160),
            (4097, 160),
            (120, 4097),
            (True, 160),
            (120, 160.5),
        ):
            with pytest.raises(ValueError):
                ResidualSkillEnv(camera_height=bad_h, camera_width=bad_w)  # type: ignore[arg-type]

        env_max = ResidualSkillEnv(camera_height=4096, camera_width=4096)
        env_max.close()

    def test_blocking_obstacle_real_env_push_grasp_place_solves(self) -> None:
        env = ResidualSkillEnv(
            scenario="blocking_obstacle",
            max_steps=6,
            camera_height=64,
            camera_width=64,
        )
        try:
            obs0, info0 = env.reset(seed=0)
            assert info0["scenario"] == "blocking_obstacle"
            assert obs0[18] == pytest.approx(1.0)
            assert env._state is not None
            nom0 = nominal_skill_for_state(env._state, env._scene_graph)
            assert isinstance(nom0, PushAsideCall)
            assert nom0.target == "obstacle"

            # Step 1: push_aside with residual push_dx_delta to clear gripper finger span
            push_dx_action = -0.8 if nom0.dx < 0.0 else 0.8
            obs1, _, term1, trunc1, info1 = env.step(
                np.array([0.0, 0.0, 0.0, push_dx_action, 0.0, 0.0], dtype=np.float32)
            )
            assert info1["skill_name"] == "push_aside"
            assert term1 is False
            assert trunc1 is False
            assert obs1[18] == pytest.approx(0.0)
            assert isinstance(nominal_skill_for_state(env._state, env._scene_graph), GraspCall)

            # Step 2: grasp target cube
            obs2, _, term2, trunc2, info2 = env.step(
                np.zeros(RESIDUAL_ACTION_DIM, dtype=np.float32)
            )
            assert info2["skill_name"] == "grasp"
            assert term2 is False
            assert trunc2 is False
            assert obs2[4] == pytest.approx(1.0)
            assert isinstance(nominal_skill_for_state(env._state, env._scene_graph), PlaceCall)

            # Step 3: place target cube inside bin -> task_success=True
            obs3, _, term3, trunc3, info3 = env.step(
                np.zeros(RESIDUAL_ACTION_DIM, dtype=np.float32)
            )
            assert info3["skill_name"] == "place"
            assert term3 is True
            assert trunc3 is False
            assert info3["task_success"] is True
            assert obs3[18] == pytest.approx(0.0)
        finally:
            env.close()
