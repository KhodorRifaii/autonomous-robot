"""Phase 3B tests for M4 Residual RL Policy & M5 4-Arm Controlled Ablation."""

from __future__ import annotations

import asyncio
import csv
import hashlib
import json
import os
import stat
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robot_mem.contracts import (
    RESIDUAL_ACTION_DIM,
    RESIDUAL_ENV_SCHEMA_VERSION,
    RESIDUAL_OBS_DIM,
    GoalSpec,
    GraspCall,
    ObjectState,
    PlaceCall,
    RobotState,
    SceneState,
    SkillCall,
)
from robot_mem.planner.providers import MockPlannerProvider
from robot_mem.planner.system2 import EpisodeStepLog, EpisodeTrace, System2Planner, run_episode
from robot_mem.sim.safety import FORBIDDEN_RAW_KEYS, SafetyGate

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"


def _make_scene_state(
    *,
    holding: str | None = None,
    include_obstacle: bool = False,
) -> SceneState:
    objects: dict[str, ObjectState] = {
        "bin": ObjectState(
            name="bin",
            pos_xyz=(0.0, 0.18, 0.804),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            bbox_xyz=(0.18, 0.18, 0.008),
            in_gripper=False,
            contact_with=["table"],
            movable=False,
        ),
        "red_cube": ObjectState(
            name="red_cube",
            pos_xyz=(0.02, -0.08, 0.822),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            bbox_xyz=(0.044, 0.044, 0.044),
            in_gripper=(holding == "red_cube"),
            contact_with=[] if holding == "red_cube" else ["table"],
            movable=True,
        ),
    }
    if include_obstacle:
        objects["obstacle"] = ObjectState(
            name="obstacle",
            pos_xyz=(0.02, -0.08, 0.884),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            bbox_xyz=(0.068, 0.108, 0.080),
            in_gripper=False,
            contact_with=["table"],
            movable=True,
        )
    return SceneState(
        scene_id="tabletop_pick_place_seed_0",
        seed=0,
        step=0,
        sim_steps=0,
        objects=objects,
        robot=RobotState(
            ee_xyz=(0.0, 0.0, 1.05),
            ee_quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            gripper_width=0.04 if holding else 0.08,
            holding=holding,
            ee_force_norm=10.0,
        ),
        goal=GoalSpec(
            instruction="Pick up red_cube and place it inside bin.",
            target_object="red_cube",
            destination="bin",
            destination_xyz=(0.0, 0.18, 0.804),
            success=False,
        ),
    )


def _make_trace(
    *,
    seed: int = 0,
    scenario: str = "blocking_obstacle",
    task_success: bool = True,
    had_failure: bool = False,
    steps_executed: int = 2,
    safety_violations: int = 0,
    latency_ms: float = 5.0,
) -> EpisodeTrace:
    steps = [
        EpisodeStepLog(
            seed=seed,
            step_index=idx,
            scene_graph={},
            skill_call={"skill": "grasp", "target": "red_cube"},
            skill_result={"ok": True},
            provider_meta={"provider": "mock", "model": "test", "latency_ms": latency_ms},
        )
        for idx in range(steps_executed)
    ]
    return EpisodeTrace(
        seed=seed,
        scene_id=f"seed_{seed}",
        scenario=scenario,
        task_success=task_success,
        first_try_success=bool(task_success and not had_failure),
        had_failure=had_failure,
        recovered_after_failure=bool(had_failure and task_success),
        steps_executed=steps_executed,
        safety_violations=safety_violations,
        total_planner_latency_ms=round(latency_ms * steps_executed, 2),
        avg_planner_latency_ms=latency_ms,
        providers_used=["mock:test"],
        steps=steps,
    )


def test_train_and_load_ppo_bundle_atomic_0600_and_json_obs_norm(tmp_path: Path) -> None:
    from robot_mem.learning.residual_policy import (
        PolicyManifest,
        ResidualPolicyAdapter,
        train_residual_policy,
    )

    bundle_dir = tmp_path / "ppo_bundle"
    result = train_residual_policy(
        output_dir=bundle_dir,
        algorithm="ppo",
        device="cpu",
        scenarios=("blocking_obstacle",),
        total_timesteps=32,
        seed=1000,
        train_seed_start=1000,
        normalize_obs=True,
        root_dir=tmp_path,
    )

    assert result.model_path.exists()
    assert result.manifest_path.exists()
    # No pickle VecNormalize files saved on disk
    assert list(bundle_dir.glob("*.pkl")) == []
    assert stat.S_IMODE(os.lstat(result.model_path).st_mode) == 0o600
    assert stat.S_IMODE(os.lstat(result.manifest_path).st_mode) == 0o600

    manifest_raw = json.loads(result.manifest_path.read_text(encoding="utf-8"))
    manifest = PolicyManifest.model_validate(manifest_raw)
    assert manifest.algorithm == "ppo"
    assert manifest.env_schema_version == RESIDUAL_ENV_SCHEMA_VERSION
    assert manifest.obs_dim == RESIDUAL_OBS_DIM
    assert manifest.action_dim == RESIDUAL_ACTION_DIM
    assert manifest.normalize_obs is True
    assert len(manifest.obs_mean) == RESIDUAL_OBS_DIM
    assert len(manifest.obs_var) == RESIDUAL_OBS_DIM
    assert manifest.train_seed == 1000
    assert manifest.train_seed_start == 1000
    assert manifest.total_timesteps == 32

    actual_sha = hashlib.sha256(result.model_path.read_bytes()).hexdigest()
    assert manifest.model_sha256 == actual_sha

    adapter = ResidualPolicyAdapter.load(bundle_dir, device="cpu", root_dir=tmp_path)
    state = _make_scene_state()

    # Exact frozen JSON observation normalization parity with VecNormalize._normalize_obs
    from robot_mem.sim import extract_residual_obs

    raw_obs = extract_residual_obs(state, last_verifier_signal="ok", step_index=0, max_steps=8)
    expected_norm = np.clip(
        (raw_obs.astype(np.float64) - np.asarray(manifest.obs_mean, dtype=np.float64))
        / np.sqrt(np.asarray(manifest.obs_var, dtype=np.float64) + manifest.epsilon),
        -manifest.clip_obs,
        manifest.clip_obs,
    ).astype(np.float32)
    np.testing.assert_allclose(adapter._normalize_obs(raw_obs), expected_norm, rtol=0.0, atol=1e-6)

    action = adapter.predict_action(state, last_verifier_signal="ok", step_index=0, max_steps=8)
    assert isinstance(action, np.ndarray)
    assert action.shape == (RESIDUAL_ACTION_DIM,)
    assert action.dtype == np.float32
    assert np.all(np.isfinite(action))
    assert np.all((action >= -1.0) & (action <= 1.0))

    # predict_param_delta validates via clamp_recovery_patch and maps speed_scale -> place_speed_scale
    grasp_delta = adapter.predict_param_delta("grasp", state)
    assert set(grasp_delta.keys()) <= {"z_offset", "speed_scale", "approach_pitch_deg"}
    assert set(grasp_delta.keys()).isdisjoint(FORBIDDEN_RAW_KEYS)

    place_delta = adapter.predict_param_delta("place", _make_scene_state(holding="red_cube"))
    assert "place_speed_scale" in place_delta
    assert "speed_scale" not in place_delta
    assert set(place_delta.keys()).isdisjoint(FORBIDDEN_RAW_KEYS)

    # refine_skill_call passes SafetyGate and emits zero raw motor keys
    gate = SafetyGate()
    base_grasp = GraspCall(target="red_cube", z_offset=0.0, speed_scale=0.5)
    refined = adapter.refine_skill_call(base_grasp, state, safety_gate=gate)
    assert isinstance(refined, GraspCall)
    assert set(refined.model_dump().keys()).isdisjoint(FORBIDDEN_RAW_KEYS)

    held_state = _make_scene_state(holding="red_cube")
    base_place = PlaceCall(destination="bin", release_height=0.04, speed_scale=0.5)
    refined_place = adapter.refine_skill_call(base_place, held_state, safety_gate=gate)
    assert isinstance(refined_place, PlaceCall)
    assert set(refined_place.model_dump().keys()).isdisjoint(FORBIDDEN_RAW_KEYS)


def test_train_and_load_sac_bundle_without_obs_norm(tmp_path: Path) -> None:
    from robot_mem.learning.residual_policy import ResidualPolicyAdapter, train_residual_policy

    bundle_dir = tmp_path / "sac_bundle"
    result = train_residual_policy(
        output_dir=bundle_dir,
        algorithm="sac",
        device="cpu",
        scenarios=("slippery_grasp",),
        total_timesteps=16,
        seed=1001,
        train_seed_start=1000,
        normalize_obs=False,
        root_dir=tmp_path,
    )

    assert result.manifest.algorithm == "sac"
    assert result.manifest.normalize_obs is False
    assert result.manifest.obs_mean == []
    assert result.manifest.obs_var == []
    assert stat.S_IMODE(os.lstat(result.model_path).st_mode) == 0o600
    assert stat.S_IMODE(os.lstat(result.manifest_path).st_mode) == 0o600

    adapter = ResidualPolicyAdapter.load(bundle_dir, device="cpu", root_dir=tmp_path)
    action = adapter.predict_action(_make_scene_state())
    assert action.shape == (RESIDUAL_ACTION_DIM,)
    assert np.all(np.isfinite(action))


def test_policy_loader_fail_closed_security_checks(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import stable_baselines3
    from robot_mem.learning.residual_policy import ResidualPolicyAdapter, train_residual_policy

    bundle_dir = tmp_path / "valid_bundle"
    train_residual_policy(
        output_dir=bundle_dir,
        algorithm="ppo",
        device="cpu",
        scenarios=("blocking_obstacle",),
        total_timesteps=16,
        seed=1000,
        train_seed_start=1000,
        normalize_obs=True,
        root_dir=tmp_path,
    )

    # 1. Bare /tmp rejected on both save and load
    with pytest.raises(ValueError):
        train_residual_policy(output_dir="/tmp", total_timesteps=16)
    with pytest.raises(ValueError):
        ResidualPolicyAdapter.load("/tmp")

    # 2. root_dir escape rejected on both save and load
    other_root = tmp_path / "allowed_only"
    other_root.mkdir()
    with pytest.raises(ValueError):
        train_residual_policy(output_dir=bundle_dir, total_timesteps=16, root_dir=other_root)
    with pytest.raises(ValueError):
        ResidualPolicyAdapter.load(bundle_dir, root_dir=other_root)

    # 3. Symlinked bundle directory rejected
    sym_dir = tmp_path / "sym_bundle"
    sym_dir.symlink_to(bundle_dir)
    with pytest.raises(ValueError):
        ResidualPolicyAdapter.load(sym_dir, root_dir=tmp_path)

    # 4. Symlinked manifest.json rejected
    sym_manifest_dir = tmp_path / "sym_manifest_dir"
    sym_manifest_dir.mkdir()
    (sym_manifest_dir / "manifest.json").symlink_to(bundle_dir / "manifest.json")
    (sym_manifest_dir / "model.zip").write_bytes((bundle_dir / "model.zip").read_bytes())
    with pytest.raises(ValueError):
        ResidualPolicyAdapter.load(sym_manifest_dir, root_dir=tmp_path)

    # 5. Hard-linked model.zip rejected
    hl_dir = tmp_path / "hardlink_dir"
    hl_dir.mkdir()
    (hl_dir / "manifest.json").write_bytes((bundle_dir / "manifest.json").read_bytes())
    os.link(bundle_dir / "model.zip", hl_dir / "model.zip")
    try:
        with pytest.raises(ValueError):
            ResidualPolicyAdapter.load(hl_dir, root_dir=tmp_path)
    finally:
        (hl_dir / "model.zip").unlink()

    # 6. SHA-256 tamper fails closed BEFORE PPO.load is called
    tamper_dir = tmp_path / "tamper_dir"
    tamper_dir.mkdir()
    (tamper_dir / "manifest.json").write_bytes((bundle_dir / "manifest.json").read_bytes())
    orig_bytes = bytearray((bundle_dir / "model.zip").read_bytes())
    orig_bytes[0] ^= 0xFF
    (tamper_dir / "model.zip").write_bytes(bytes(orig_bytes))

    load_called = False

    def _spy_ppo_load(*args: Any, **kwargs: Any) -> Any:
        nonlocal load_called
        load_called = True
        raise AssertionError("PPO.load must NOT be called when SHA-256 fails!")

    monkeypatch.setattr(stable_baselines3.PPO, "load", staticmethod(_spy_ppo_load))
    with pytest.raises(ValueError, match="SHA-256"):
        ResidualPolicyAdapter.load(tamper_dir, root_dir=tmp_path)
    assert load_called is False

    # 7. Schema version & obs_dim mismatch fail closed
    bad_schema_dir = tmp_path / "bad_schema"
    bad_schema_dir.mkdir()
    (bad_schema_dir / "model.zip").write_bytes((bundle_dir / "model.zip").read_bytes())
    m_data = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    m_data["env_schema_version"] = "residual_skill_env_v0"
    (bad_schema_dir / "manifest.json").write_text(json.dumps(m_data), encoding="utf-8")
    with pytest.raises(ValueError, match="schema"):
        ResidualPolicyAdapter.load(bad_schema_dir, root_dir=tmp_path)

    bad_dim_dir = tmp_path / "bad_dim"
    bad_dim_dir.mkdir()
    (bad_dim_dir / "model.zip").write_bytes((bundle_dir / "model.zip").read_bytes())
    m_data2 = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    m_data2["obs_dim"] = RESIDUAL_OBS_DIM - 1
    m_data2["obs_mean"] = m_data2["obs_mean"][:-1]
    m_data2["obs_var"] = m_data2["obs_var"][:-1]
    (bad_dim_dir / "manifest.json").write_text(json.dumps(m_data2), encoding="utf-8")
    with pytest.raises(ValueError, match="obs_dim"):
        ResidualPolicyAdapter.load(bad_dim_dir, root_dir=tmp_path)

    # 8. NaN in manifest.json rejected fail-closed
    nan_dir = tmp_path / "nan_manifest"
    nan_dir.mkdir()
    (nan_dir / "model.zip").write_bytes((bundle_dir / "model.zip").read_bytes())
    raw_json = (bundle_dir / "manifest.json").read_text(encoding="utf-8").replace(
        '"clip_obs": 10.0', '"clip_obs": NaN'
    )
    (nan_dir / "manifest.json").write_text(raw_json, encoding="utf-8")
    with pytest.raises(ValueError):
        ResidualPolicyAdapter.load(nan_dir, root_dir=tmp_path)

    # 9. action_dim mismatch and model_filename path traversal rejected
    bad_act_dir = tmp_path / "bad_action_dim"
    bad_act_dir.mkdir()
    (bad_act_dir / "model.zip").write_bytes((bundle_dir / "model.zip").read_bytes())
    m_act = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    m_act["action_dim"] = RESIDUAL_ACTION_DIM - 1
    (bad_act_dir / "manifest.json").write_text(json.dumps(m_act), encoding="utf-8")
    with pytest.raises(ValueError, match="action_dim"):
        ResidualPolicyAdapter.load(bad_act_dir, root_dir=tmp_path)

    bad_fname_dir = tmp_path / "bad_filename"
    bad_fname_dir.mkdir()
    m_fn = json.loads((bundle_dir / "manifest.json").read_text(encoding="utf-8"))
    m_fn["model_filename"] = "../valid_bundle/model.zip"
    (bad_fname_dir / "manifest.json").write_text(json.dumps(m_fn), encoding="utf-8")
    with pytest.raises(ValueError):
        ResidualPolicyAdapter.load(bad_fname_dir, root_dir=tmp_path)

    # 10. Hard-linked manifest.json rejected
    hl_m_dir = tmp_path / "hl_manifest_dir"
    hl_m_dir.mkdir()
    (hl_m_dir / "model.zip").write_bytes((bundle_dir / "model.zip").read_bytes())
    os.link(bundle_dir / "manifest.json", hl_m_dir / "manifest.json")
    try:
        with pytest.raises(ValueError):
            ResidualPolicyAdapter.load(hl_m_dir, root_dir=tmp_path)
    finally:
        (hl_m_dir / "manifest.json").unlink()


def test_system2_residual_policy_hook_and_fallback(tmp_path: Path) -> None:
    from robot_mem.sim import SimAdapter

    class _FailingResidualPolicy:
        def refine_skill_call(self, *args: Any, **kwargs: Any) -> SkillCall:
            raise ValueError("simulated fail-closed refinement error")

    class _OffsetResidualPolicy:
        def refine_skill_call(
            self,
            skill_call: SkillCall,
            state: SceneState,
            *,
            safety_gate: SafetyGate | None = None,
            **kwargs: Any,
        ) -> SkillCall:
            from robot_mem.sim import apply_residual_to_skill_call

            return apply_residual_to_skill_call(
                skill_call,
                np.zeros(RESIDUAL_ACTION_DIM, dtype=np.float32),
                safety_gate=safety_gate,
                scene_state=state,
            )

    planner = System2Planner(MockPlannerProvider(naive_baseline=False))

    # Default residual_policy=None -> residual_policy_applied_steps == 0
    trace_none = asyncio.run(
        run_episode(
            SimAdapter(viewer=False, camera_height=120, camera_width=160),
            planner,
            seed=0,
            max_steps=6,
            close_adapter=True,
        )
    )
    assert trace_none.residual_policy_applied_steps == 0
    assert trace_none.safety_violations == 0

    # Valid residual policy increments residual_policy_applied_steps
    trace_ok = asyncio.run(
        run_episode(
            SimAdapter(viewer=False, camera_height=120, camera_width=160),
            planner,
            seed=0,
            max_steps=6,
            close_adapter=True,
            residual_policy=_OffsetResidualPolicy(),  # type: ignore[arg-type]
        )
    )
    assert trace_ok.residual_policy_applied_steps == trace_ok.steps_executed
    assert trace_ok.residual_policy_applied_steps > 0
    assert trace_ok.safety_violations == 0

    # Failing residual policy falls back safely to unrefined SkillCall without crashing
    trace_fb = asyncio.run(
        run_episode(
            SimAdapter(viewer=False, camera_height=120, camera_width=160),
            planner,
            seed=0,
            max_steps=6,
            close_adapter=True,
            residual_policy=_FailingResidualPolicy(),  # type: ignore[arg-type]
        )
    )
    assert trace_fb.residual_policy_applied_steps == 0
    assert trace_fb.task_success is True
    assert trace_fb.safety_violations == 0


def test_compute_arm_metrics_and_csv_formula_injection_guard() -> None:
    from robot_mem.eval.ablation import compute_arm_metrics, sanitize_csv_cell

    # 0 failures -> recovery_rate is None; 0 T2+ trials -> trial2plus_first_try_rate is None
    m_no_fail = compute_arm_metrics([_make_trace(seed=0, task_success=True, had_failure=False, latency_ms=12.5)])
    assert m_no_fail["episodes"] == 1
    assert m_no_fail["success_rate"] == 1.0
    assert m_no_fail["recovery_rate"] is None
    assert m_no_fail["trial2plus_first_try_rate"] is None
    assert m_no_fail["avg_latency_ms"] == 12.5
    assert m_no_fail["safety_violations"] == 0

    # Mixed failures & T2+ trials
    m_mixed = compute_arm_metrics(
        [
            _make_trace(seed=0, task_success=True, had_failure=True, steps_executed=4, latency_ms=10.0),
            _make_trace(seed=1, task_success=True, had_failure=False, steps_executed=2, latency_ms=20.0),
        ]
    )
    assert m_mixed["episodes"] == 2
    assert m_mixed["trial2_plus_count"] == 1
    assert m_mixed["first_try_success_trial2_plus"] == 1
    assert m_mixed["trial2plus_first_try_rate"] == 1.0
    assert m_mixed["episodes_with_failure"] == 1
    assert m_mixed["recovered_after_failure"] == 1
    assert m_mixed["recovery_rate"] == 1.0
    assert m_mixed["avg_steps"] == 3.0
    assert m_mixed["avg_latency_ms"] == round((4 * 10.0 + 2 * 20.0) / 6, 2)

    # CSV formula injection guard
    for payload in ("=cmd|' /C calc'!A0", "+1+1", "-2+3", "@SUM(A1:A2)", "\t=1+1", "\r=1+1"):
        sanitized = sanitize_csv_cell(payload)
        assert sanitized.startswith("'"), f"Expected leading quote for {payload!r}, got {sanitized!r}"
    assert sanitize_csv_cell("blocking_obstacle") == "blocking_obstacle"
    assert sanitize_csv_cell("N/A") == "N/A"


def test_disjoint_seed_guard_blocks_overlap(tmp_path: Path) -> None:
    from robot_mem.eval.ablation import run_phase3_ablation
    from robot_mem.learning.residual_policy import ResidualPolicyAdapter, train_residual_policy

    bundle_dir = tmp_path / "overlap_bundle"
    train_residual_policy(
        output_dir=bundle_dir,
        algorithm="ppo",
        device="cpu",
        scenarios=("blocking_obstacle",),
        total_timesteps=16,
        seed=1,
        train_seed_start=1,
        root_dir=tmp_path,
    )
    adapter = ResidualPolicyAdapter.load(bundle_dir, device="cpu", root_dir=tmp_path)

    # Eval trials=2 uses seeds 0, 1 which overlaps train_seed_start=1
    with pytest.raises(ValueError, match="overlap"):
        asyncio.run(
            run_phase3_ablation(
                output_dir=tmp_path / "out_overlap",
                scenarios=("blocking_obstacle",),
                trials=2,
                policy_adapter=adapter,
                root_dir=tmp_path,
                generate_plots=False,
            )
        )


def test_generate_ablation_plots_agg_atomic_0600_and_hardened(tmp_path: Path) -> None:
    import matplotlib
    from robot_mem.eval.plots import generate_ablation_plots

    assert matplotlib.get_backend().lower() == "agg"

    sample_arm = {
        "episodes": 2,
        "successes": 2,
        "success_rate": 1.0,
        "trial2_plus_count": 1,
        "first_try_success_trial2_plus": 1,
        "trial2plus_first_try_rate": 1.0,
        "episodes_with_failure": 0,
        "recovered_after_failure": 0,
        "recovery_rate": None,
        "avg_steps": 2.5,
        "avg_latency_ms": 0.5,
        "safety_violations": 0,
    }
    summary = {
        "benchmark_scope": "mock + CPU residual RL ablation smoke test (not real-VLM evidence)",
        "scenarios": ["blocking_obstacle", "slippery_grasp"],
        "per_scenario": {
            "blocking_obstacle": {
                "arm0": {**sample_arm, "successes": 0, "success_rate": 0.0, "avg_steps": 8.0},
                "arm1": {**sample_arm, "avg_steps": 4.0},
                "arm2": {**sample_arm, "avg_steps": 3.0},
                "arm3": {**sample_arm, "avg_steps": 2.5},
                "non_discriminating": False,
            },
            "slippery_grasp": {
                "arm0": {**sample_arm, "successes": 1, "success_rate": 0.5, "avg_steps": 5.5},
                "arm1": {**sample_arm, "avg_steps": 3.5},
                "arm2": {**sample_arm, "avg_steps": 2.5},
                "arm3": {**sample_arm, "avg_steps": 2.0},
                "non_discriminating": False,
            },
        },
        "overall": {
            "arm0": {**sample_arm, "successes": 1, "success_rate": 0.25, "avg_steps": 6.75},
            "arm1": {**sample_arm, "avg_steps": 3.75},
            "arm2": {**sample_arm, "avg_steps": 2.75},
            "arm3": {**sample_arm, "avg_steps": 2.25},
        },
    }

    plot_dir = tmp_path / "plots"
    paths = generate_ablation_plots(summary, plot_dir, root_dir=tmp_path)
    p1 = Path(paths["success_rate_png"])
    p2 = Path(paths["steps_by_scenario_png"])
    for p in (p1, p2):
        assert p.exists()
        assert stat.S_IMODE(os.lstat(p).st_mode) == 0o600
        raw = p.read_bytes()
        assert len(raw) > 1000
        assert raw[:8] == PNG_MAGIC

    # Path hardening: reject bare /tmp, root_dir escape, symlink target
    with pytest.raises(ValueError):
        generate_ablation_plots(summary, "/tmp")

    other_root = tmp_path / "strict_root"
    other_root.mkdir()
    with pytest.raises(ValueError):
        generate_ablation_plots(summary, plot_dir, root_dir=other_root)

    sym_plot_dir = tmp_path / "sym_plots"
    sym_plot_dir.symlink_to(plot_dir)
    with pytest.raises(ValueError):
        generate_ablation_plots(summary, sym_plot_dir, root_dir=tmp_path)

    hl_plot_dir = tmp_path / "hl_plots"
    hl_plot_dir.mkdir()
    os.link(p1, hl_plot_dir / "ablation_success_rate.png")
    try:
        with pytest.raises(ValueError):
            generate_ablation_plots(summary, hl_plot_dir, root_dir=tmp_path)
    finally:
        (hl_plot_dir / "ablation_success_rate.png").unlink()


def test_cli_phase3_end_to_end_smoke(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    from robot_mem.cli import main as cli_main

    out_dir = tmp_path / "phase3_cli"
    rc = cli_main(
        [
            "--mode",
            "phase3",
            "--provider",
            "mock",
            "--scenarios",
            "blocking_obstacle,slippery_grasp",
            "--trials",
            "2",
            "--train-timesteps",
            "32",
            "--rl-algo",
            "ppo",
            "--rl-device",
            "cpu",
            "--output-dir",
            str(out_dir),
        ]
    )
    captured = capsys.readouterr()
    assert rc == 0, f"CLI failed (rc={rc}): stderr={captured.err}"
    assert "Arm3" in captured.out

    summary_path = out_dir / "phase3_ablation_summary.json"
    csv_path = out_dir / "phase3_ablation_metrics.csv"
    png1 = out_dir / "ablation_success_rate.png"
    png2 = out_dir / "ablation_steps_by_scenario.png"

    for artifact in (summary_path, csv_path, png1, png2):
        assert artifact.exists(), f"Missing artifact: {artifact}"
        assert stat.S_IMODE(os.lstat(artifact).st_mode) == 0o600

    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["mode"] == "phase3"
    assert summary["benchmark_scope"] == "mock + CPU residual RL ablation smoke test (not real-VLM evidence)"
    assert set(summary["overall"].keys()) == {"arm0", "arm1", "arm2", "arm3"}
    assert "training_budget" in summary
    assert summary["training_budget"]["algorithm"] == "ppo"
    assert summary["training_budget"]["total_timesteps"] == 32
    assert summary["training_budget"]["train_seed_start"] >= 2

    required_metric_keys = {
        "episodes",
        "successes",
        "success_rate",
        "trial2_plus_count",
        "first_try_success_trial2_plus",
        "trial2plus_first_try_rate",
        "episodes_with_failure",
        "recovered_after_failure",
        "recovery_rate",
        "avg_steps",
        "avg_latency_ms",
        "safety_violations",
    }
    for arm_key in ("arm0", "arm1", "arm2", "arm3"):
        assert required_metric_keys <= set(summary["overall"][arm_key].keys())
        assert summary["overall"][arm_key]["safety_violations"] == 0

    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        rows = list(csv.DictReader(fh))
    # 2 scenarios * 4 arms + OVERALL * 4 arms = 12 rows
    assert len(rows) == 12
    assert {r["scenario"] for r in rows} == {"blocking_obstacle", "slippery_grasp", "OVERALL"}
    assert {r["arm"] for r in rows} == {
        "no_memory_no_reflect",
        "reflect_only",
        "memory_plus_reflect",
        "memory_plus_residual_rl",
    }

    assert png1.read_bytes()[:8] == PNG_MAGIC
    assert png2.read_bytes()[:8] == PNG_MAGIC


def test_kaggle_script_help_and_linux_egl_guard() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    script_path = repo_root / "scripts" / "kaggle_phase3_ablation.py"
    assert script_path.exists()
    source = script_path.read_text(encoding="utf-8")
    egl_idx = source.index("MUJOCO_GL")
    sim_idx = source.index("robot_mem.sim")
    assert egl_idx < sim_idx, "MUJOCO_GL Linux EGL guard must precede robot_mem.sim import"

    proc = subprocess.run(
        [sys.executable, str(script_path), "--help"],
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"--help failed: stderr={proc.stderr}"
    assert "--train-timesteps" in proc.stdout
    assert "--device" in proc.stdout
