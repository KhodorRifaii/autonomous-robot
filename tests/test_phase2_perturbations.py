"""Phase 2A tests: 4 deterministic perturbations, OutcomeVerifier, and Phase 1 follow-ups."""

from __future__ import annotations

import os
import stat
from dataclasses import dataclass
from pathlib import Path

import imageio
import numpy as np
import pytest
from pydantic import ValidationError

from robot_mem.contracts import (
    MAX_NUDGE_DELTA_M,
    VERIFIER_SIGNALS,
    GraspCall,
    MoveToCall,
    PerturbationConfig,
    PlaceCall,
    PushAsideCall,
    SafetyError,
    SceneState,
    SkillStatus,
)
from robot_mem.sim import (
    ExecutionMetrics,
    OutcomeVerifier,
    RolloutRecorder,
    SimAdapter,
)


@dataclass(frozen=True)
class _FakeOutcome:
    ok: bool
    status: SkillStatus
    verifier_signal: str
    safety_error: SafetyError | None = None


def test_perturbation_config_immutable_and_validated() -> None:
    cfg = PerturbationConfig()
    assert cfg.scenario == "clean"
    assert cfg.nudge_trigger_step == 8

    # Frozen immutability prevents mid-episode mutation
    with pytest.raises(ValidationError):
        cfg.scenario = "slippery_grasp"  # type: ignore[misc]

    # Bounds validation
    with pytest.raises(ValidationError):
        PerturbationConfig(nudge_trigger_step=0)
    with pytest.raises(ValidationError):
        PerturbationConfig(nudge_dxyz=(0.30, 0.0, 0.0))  # > MAX_NUDGE_DELTA_M
    with pytest.raises(ValidationError):
        PerturbationConfig(scenario="mid_reach_nudge", nudge_dxyz=(0.0, 0.0, 0.0))
    with pytest.raises(ValidationError):
        PerturbationConfig(slippery_friction=(0.0, 0.001, 0.0001))
    with pytest.raises(ValidationError):
        PerturbationConfig(unknown_field=1)  # type: ignore[call-arg]


def test_scenario_blocking_obstacle_five_seeds() -> None:
    naive_blocked = 0
    recovery_ok = 0
    with SimAdapter(scenario="blocking_obstacle", camera_height=120, camera_width=160) as sim:
        assert sim.scenario == "blocking_obstacle"
        assert sim.perturbation.scenario == "blocking_obstacle"

        for seed in range(5):
            s0 = sim.reset(seed=seed)
            assert s0.scene_id == f"tabletop_blocking_obstacle_seed_{seed}"
            assert "obstacle" in s0.objects
            assert s0.objects["obstacle"].movable is True
            obs_pos = np.array(s0.objects["obstacle"].pos_xyz[:2], dtype=np.float64)
            obs_com = sim._env.get_object_com("obstacle")[:2]
            assert np.linalg.norm(obs_pos - obs_com) < 1e-4

            r_naive = sim.execute_skill(
                GraspCall(target="red_cube", approach="top_down", z_offset=0.0, speed_scale=0.5)
            )
            assert r_naive.verifier_signal in VERIFIER_SIGNALS
            if not r_naive.ok and r_naive.verifier_signal == "blocked_by_obstacle":
                naive_blocked += 1

            # Recovery: push obstacle aside along X, then grasp red_cube and place in bin
            s_rec = sim.reset(seed=seed)
            ox = s_rec.objects["obstacle"].pos_xyz[0]
            dx = 0.18 if ox <= 0.0 else -0.18
            r_push = sim.execute_skill(
                PushAsideCall(target="obstacle", dx=dx, dy=0.0, speed_scale=0.45)
            )
            r_grasp = sim.execute_skill(GraspCall(target="red_cube")) if r_push.ok else None
            r_place = (
                sim.execute_skill(PlaceCall(destination="bin"))
                if (r_grasp is not None and r_grasp.ok)
                else None
            )
            if r_place is not None and r_place.task_success:
                recovery_ok += 1

    assert naive_blocked >= 4, f"Expected >=4/5 blocked_by_obstacle, got {naive_blocked}/5"
    assert recovery_ok >= 4, f"Expected >=4/5 recovery success, got {recovery_ok}/5"


def test_scenario_mid_reach_nudge_five_seeds() -> None:
    naive_shifted = 0
    recovery_ok = 0
    with SimAdapter(scenario="mid_reach_nudge", camera_height=120, camera_width=160) as sim:
        assert sim.scenario == "mid_reach_nudge"

        # Deterministic reset reproducibility
        sa = sim.reset(seed=2)
        sb = sim.reset(seed=2)
        assert sa.objects["red_cube"].pos_xyz == sb.objects["red_cube"].pos_xyz

        for seed in range(5):
            s0 = sim.reset(seed=seed)
            assert s0.scene_id == f"tabletop_mid_reach_nudge_seed_{seed}"

            r_first = sim.execute_skill(GraspCall(target="red_cube"))
            assert r_first.verifier_signal in VERIFIER_SIGNALS
            if not r_first.ok and r_first.verifier_signal == "target_shifted":
                naive_shifted += 1

            # Recovery: re-observe & grasp shifted cube (nudge fires at most once per episode)
            r_retry = sim.execute_skill(GraspCall(target="red_cube"))
            r_place = sim.execute_skill(PlaceCall(destination="bin")) if r_retry.ok else None
            if r_place is not None and r_place.task_success:
                recovery_ok += 1

    assert naive_shifted >= 4, f"Expected >=4/5 target_shifted, got {naive_shifted}/5"
    assert recovery_ok >= 4, f"Expected >=4/5 recovery success, got {recovery_ok}/5"


def test_scenario_slippery_grasp_five_seeds() -> None:
    naive_slipped = 0
    recovery_ok = 0
    with SimAdapter(scenario="slippery_grasp", camera_height=120, camera_width=160) as sim:
        assert sim.scenario == "slippery_grasp"

        for seed in range(5):
            s0 = sim.reset(seed=seed)
            assert s0.scene_id == f"tabletop_slippery_grasp_seed_{seed}"

            r_naive = sim.execute_skill(
                GraspCall(target="red_cube", z_offset=0.0, speed_scale=0.5)
            )
            assert r_naive.verifier_signal in VERIFIER_SIGNALS
            if not r_naive.ok and r_naive.verifier_signal == "object_slipped_during_lift":
                naive_slipped += 1

            # Recovery: deeper, slower grasp + place into bin
            sim.reset(seed=seed)
            r_recov = sim.execute_skill(
                GraspCall(target="red_cube", z_offset=-0.012, speed_scale=0.25)
            )
            r_place = (
                sim.execute_skill(PlaceCall(destination="bin", speed_scale=0.35))
                if r_recov.ok
                else None
            )
            if r_place is not None and r_place.task_success:
                recovery_ok += 1

    assert naive_slipped >= 4, f"Expected >=4/5 object_slipped_during_lift, got {naive_slipped}/5"
    assert recovery_ok >= 4, f"Expected >=4/5 recovery success, got {recovery_ok}/5"


def test_scenario_swapped_layout_five_seeds() -> None:
    successes = 0
    with SimAdapter(scenario="swapped_layout", camera_height=120, camera_width=160) as sim:
        assert sim.scenario == "swapped_layout"
        expected_bin = sim.perturbation.swapped_bin_pos

        for seed in range(5):
            s0 = sim.reset(seed=seed)
            assert s0.scene_id == f"tabletop_swapped_layout_seed_{seed}"
            assert np.allclose(s0.goal.destination_xyz, expected_bin, atol=1e-4)
            assert s0.objects["red_cube"].pos_xyz[1] > 0.0

            r_grasp = sim.execute_skill(GraspCall(target="red_cube"))
            r_place = sim.execute_skill(PlaceCall(destination="bin")) if r_grasp.ok else None
            if r_place is not None and r_place.task_success:
                successes += 1

    assert successes >= 4, f"Expected >=4/5 swapped_layout success, got {successes}/5"


def test_outcome_verifier_priority_and_signals() -> None:
    verifier = OutcomeVerifier()
    with SimAdapter(camera_height=120, camera_width=160) as sim:
        state = sim.reset(seed=0)

    grasp = GraspCall(target="red_cube")
    place = PlaceCall(destination="bin")
    move = MoveToCall(target_xyz=(0.0, 0.0, 1.0))

    # Success
    assert verifier.classify(grasp, state, state, _FakeOutcome(True, "SUCCESS", "ok")).signal == "ok"

    # Hard priority overrides
    assert (
        verifier.classify(
            grasp,
            state,
            state,
            _FakeOutcome(False, "REJECTED_BY_SAFETY", "safety_rejected"),
            metrics=ExecutionMetrics(obstacle_contact_during_skill=True),
        ).signal
        == "safety_rejected"
    )
    assert (
        verifier.classify(
            grasp,
            state,
            state,
            _FakeOutcome(
                False,
                "EXECUTION_FAILED",
                "collision_force_exceeded",
                safety_error=SafetyError(code="FORCE_LIMIT_EXCEEDED", message="too high"),
            ),
            metrics=ExecutionMetrics(obstacle_contact_during_skill=True),
        ).signal
        == "collision_force_exceeded"
    )
    assert (
        verifier.classify(
            grasp,
            state,
            state,
            _FakeOutcome(
                False,
                "EXECUTION_FAILED",
                "target_not_reached",
                safety_error=SafetyError(code="OUT_OF_WORKSPACE", message="drifted out"),
            ),
        ).signal
        == "safety_rejected"
    )
    assert (
        verifier.classify(
            grasp,
            state,
            state,
            _FakeOutcome(False, "EXECUTION_FAILED", "runtime_exception"),
        ).signal
        == "runtime_exception"
    )
    assert (
        verifier.classify(
            grasp,
            state,
            state,
            _FakeOutcome(False, "TIMEOUT", "timeout"),
        ).signal
        == "timeout"
    )

    # Grasp failure hierarchy: target_shifted > blocked_by_obstacle > slipped > empty
    assert (
        verifier.classify(
            grasp,
            state,
            state,
            _FakeOutcome(False, "EXECUTION_FAILED", "gripper_closed_empty_after_lift"),
            metrics=ExecutionMetrics(
                target_displacement_m=0.05, obstacle_contact_during_skill=True, grasped_before_lift=True
            ),
        ).signal
        == "target_shifted"
    )
    # Zero-displacement nudge must NOT falsely classify as target_shifted
    assert (
        verifier.classify(
            grasp,
            state,
            state,
            _FakeOutcome(False, "EXECUTION_FAILED", "gripper_closed_empty_after_lift"),
            metrics=ExecutionMetrics(nudge_triggered_during_skill=True, target_displacement_m=0.0),
        ).signal
        == "gripper_closed_empty_after_lift"
    )
    assert (
        verifier.classify(
            grasp,
            state,
            state,
            _FakeOutcome(False, "EXECUTION_FAILED", "gripper_closed_empty_after_lift"),
            metrics=ExecutionMetrics(obstacle_contact_during_skill=True, grasped_before_lift=True),
        ).signal
        == "blocked_by_obstacle"
    )
    assert (
        verifier.classify(
            grasp,
            state,
            state,
            _FakeOutcome(False, "EXECUTION_FAILED", "gripper_closed_empty_after_lift"),
            metrics=ExecutionMetrics(grasped_before_lift=True),
        ).signal
        == "object_slipped_during_lift"
    )

    # Place failure hierarchy: object_dropped vs placement_missed_bin
    assert (
        verifier.classify(
            place,
            state,
            state,
            _FakeOutcome(False, "EXECUTION_FAILED", "object_dropped"),
            metrics=ExecutionMetrics(final_bin_xy_error=0.20),
        ).signal
        == "object_dropped"
    )
    assert (
        verifier.classify(
            place,
            state,
            state,
            _FakeOutcome(False, "EXECUTION_FAILED", "target_not_reached"),
            metrics=ExecutionMetrics(final_bin_xy_error=0.12),
        ).signal
        == "placement_missed_bin"
    )
    assert (
        verifier.classify(
            move,
            state,
            state,
            _FakeOutcome(False, "EXECUTION_FAILED", "target_not_reached"),
        ).signal
        == "target_not_reached"
    )


def test_phase1_followups_nudge_cap_overflow_and_converse_in_gripper() -> None:
    with SimAdapter(camera_height=120, camera_width=160) as sim:
        valid = sim.reset(seed=0)

        # 1. nudge_object hard-cap max_delta_m <= MAX_NUDGE_DELTA_M and OverflowError guard
        with pytest.raises(ValueError):
            sim.nudge_object("red_cube", (0.01, 0.0, 0.0), max_delta_m=MAX_NUDGE_DELTA_M + 0.05)
        with pytest.raises(ValueError):
            sim.nudge_object("red_cube", (0.01, 0.0, 0.0), max_delta_m=10**400)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            sim.nudge_object("red_cube", (10**400, 0.0, 0.0))  # type: ignore[arg-type]

    # 2. SceneState converse in_gripper consistency
    held_cube = valid.objects["red_cube"].model_copy(update={"in_gripper": True})
    objs_one_in_grip = dict(valid.objects)
    objs_one_in_grip["red_cube"] = held_cube

    # in_gripper=True while robot.holding is None -> must fail
    with pytest.raises(ValidationError):
        SceneState(
            scene_id=valid.scene_id,
            seed=valid.seed,
            step=valid.step,
            sim_steps=valid.sim_steps,
            objects=objs_one_in_grip,
            robot=valid.robot,  # holding is None
            goal=valid.goal,
        )

    # in_gripper=True on red_cube while robot.holding == "bin" -> must fail
    with pytest.raises(ValidationError):
        SceneState(
            scene_id=valid.scene_id,
            seed=valid.seed,
            step=valid.step,
            sim_steps=valid.sim_steps,
            objects=objs_one_in_grip,
            robot=valid.robot.model_copy(update={"holding": "bin"}),
            goal=valid.goal,
        )

    # Two objects with in_gripper=True -> must fail
    objs_two_in_grip = dict(objs_one_in_grip)
    objs_two_in_grip["bin"] = valid.objects["bin"].model_copy(update={"in_gripper": True})
    with pytest.raises(ValidationError):
        SceneState(
            scene_id=valid.scene_id,
            seed=valid.seed,
            step=valid.step,
            sim_steps=valid.sim_steps,
            objects=objs_two_in_grip,
            robot=valid.robot.model_copy(update={"holding": "red_cube"}),
            goal=valid.goal,
        )


def test_recorder_atomic_write_and_symlink_hardlink_protection(tmp_path: Path) -> None:
    out_dir = tmp_path / "run"
    out_dir.mkdir()

    # 0. Bare /tmp and /private/tmp rejected as root_dir or direct parent (mirrors cli.py)
    with pytest.raises(ValueError):
        RolloutRecorder("/tmp/out.mp4")
    with pytest.raises(ValueError):
        RolloutRecorder("/private/tmp/out.mp4")
    with pytest.raises(ValueError):
        RolloutRecorder("out.mp4", root_dir="/tmp")
    with pytest.raises(ValueError):
        RolloutRecorder("out.mp4", root_dir="/private/tmp")

    # 1. Symlinked parent directory rejected
    real_dir = tmp_path / "real_dir"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(ValueError):
        RolloutRecorder(sym_dir / "video.mp4")

    # 2. Symlinked target file rejected (both existing and dangling)
    target_real = out_dir / "real.mp4"
    target_real.write_bytes(b"real")
    sym_file = out_dir / "link.mp4"
    sym_file.symlink_to(target_real)
    with pytest.raises(ValueError):
        RolloutRecorder(sym_file)

    dangling = out_dir / "dangling.mp4"
    dangling.symlink_to(out_dir / "does_not_exist.mp4")
    with pytest.raises(ValueError):
        RolloutRecorder(dangling)

    # 3. Hard-linked target file (st_nlink > 1) rejected
    hl_src = out_dir / "hl_src.mp4"
    hl_src.write_bytes(b"data")
    hl_dst = out_dir / "hl_dst.mp4"
    os.link(hl_src, hl_dst)
    with pytest.raises(ValueError):
        RolloutRecorder(hl_dst)

    # 4. Atomic temp write + os.replace with 0o600 permissions & zero staging residue
    mp4_path = out_dir / "atomic.mp4"
    frame = np.full((64, 64, 3), 120, dtype=np.uint8)
    with RolloutRecorder(mp4_path, fps=20, root_dir=out_dir) as rec:
        for _ in range(6):
            rec.add_frame(frame)
        # Destination must not appear before atomic commit on close()
        assert not mp4_path.exists()

    assert mp4_path.exists()
    mode = stat.S_IMODE(os.lstat(mp4_path).st_mode)
    assert mode == 0o600
    assert not list(out_dir.glob(".rollout_stage_*"))
    reader = imageio.get_reader(str(mp4_path))
    try:
        frames = [f for f in reader]
    finally:
        reader.close()
    assert len(frames) == 6

    # 5. Exception during recording aborts commit and cleans up staging directory
    aborted_path = out_dir / "aborted.mp4"
    with pytest.raises(RuntimeError):
        with RolloutRecorder(aborted_path, fps=20, root_dir=out_dir) as rec:
            rec.add_frame(frame)
            raise RuntimeError("simulated crash")
    assert not aborted_path.exists()
    assert not list(out_dir.glob(".rollout_stage_*"))

    # 6. TOCTOU symlink placed at target before close() is rejected and staging cleaned up
    toctou_path = out_dir / "toctou.mp4"
    rec_toctou = RolloutRecorder(toctou_path, fps=20, root_dir=out_dir)
    rec_toctou.add_frame(frame)
    toctou_path.symlink_to(target_real)
    with pytest.raises(ValueError):
        rec_toctou.close()
    assert not list(out_dir.glob(".rollout_stage_*"))
