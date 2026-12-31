"""Phase 2 end-to-end tests: Trial 1 failure->recovery -> Trial 2 first-try + side-by-side MP4."""

from __future__ import annotations

import asyncio
import json
import os
import stat
from pathlib import Path

import imageio
import numpy as np
import pytest

from robot_mem.cli import compose_side_by_side_mp4, main as cli_main
from robot_mem.memory import (
    EpisodicMemoryStore,
    FailureDiagnostician,
    MemoryRetriever,
)
from robot_mem.planner import MockPlannerProvider, System2Planner, run_episode
from robot_mem.sim import RolloutRecorder, SimAdapter


def test_trial1_failure_to_recovery_and_trial2_first_try_memory(tmp_path: Path) -> None:
    db_path = tmp_path / "e2e" / "memory.db"
    planner = System2Planner(MockPlannerProvider(naive_baseline=True))

    with EpisodicMemoryStore(db_path) as store:
        retriever = MemoryRetriever(store)
        diagnostician = FailureDiagnostician()

        # Arm 0 control on blocking_obstacle seed=0 fails without memory
        arm0_trace = asyncio.run(
            run_episode(
                SimAdapter(viewer=False, scenario="blocking_obstacle", camera_height=120, camera_width=160),
                planner,
                seed=0,
                max_steps=4,
                scenario="blocking_obstacle",
                memory_store=None,
                retriever=None,
                diagnostician=None,
                close_adapter=True,
            )
        )
        assert arm0_trace.task_success is False
        assert arm0_trace.safety_violations == 0

        # Arm 2 Trial 1 (empty DB): hits blocked_by_obstacle, diagnoses, recovers, consolidates
        t1 = asyncio.run(
            run_episode(
                SimAdapter(viewer=False, scenario="blocking_obstacle", camera_height=120, camera_width=160),
                planner,
                seed=0,
                max_steps=8,
                scenario="blocking_obstacle",
                memory_store=store,
                retriever=retriever,
                diagnostician=diagnostician,
                close_adapter=True,
            )
        )
        assert t1.task_success is True
        assert t1.had_failure is True
        assert t1.recovered_after_failure is True
        assert t1.safety_violations == 0
        assert len(t1.consolidated_patch_ids) == 1
        assert store.count_episodes(verified_only=True) == 1

        # Arm 2 Trial 2 (seed=1): proactively retrieves patch and succeeds on FIRST try (0 failures!)
        t2 = asyncio.run(
            run_episode(
                SimAdapter(viewer=False, scenario="blocking_obstacle", camera_height=120, camera_width=160),
                planner,
                seed=1,
                max_steps=8,
                scenario="blocking_obstacle",
                memory_store=store,
                retriever=retriever,
                diagnostician=diagnostician,
                close_adapter=True,
            )
        )
        assert t2.task_success is True
        assert t2.first_try_success is True
        assert t2.had_failure is False
        assert t2.safety_violations == 0
        assert len(t2.reused_patch_ids) >= 1
        rec = store.get_episode(t1.consolidated_patch_ids[0])
        assert rec is not None and rec.uses == 2 and rec.success_rate_on_reuse == 1.0


def test_compose_side_by_side_mp4_atomic_and_hardened(tmp_path: Path) -> None:
    out_dir = tmp_path / "vid"
    out_dir.mkdir()
    left_mp4 = out_dir / "left.mp4"
    right_mp4 = out_dir / "right.mp4"

    # Deliberately different resolutions and frame counts to test PIL normalization & hold-last-frame
    with RolloutRecorder(left_mp4, fps=20, root_dir=out_dir) as rec_l:
        for i in range(12):
            rec_l.add_frame(np.full((120, 160, 3), 40 + i * 10, dtype=np.uint8))
    with RolloutRecorder(right_mp4, fps=20, root_dir=out_dir) as rec_r:
        for i in range(6):
            rec_r.add_frame(np.full((140, 180, 3), 200 - i * 10, dtype=np.uint8))

    # Reject bare /tmp, symlink target, hard-linked target
    with pytest.raises(ValueError):
        compose_side_by_side_mp4(left_mp4, right_mp4, "/tmp/bad.mp4")

    sym_target = out_dir / "sym.mp4"
    sym_target.symlink_to(left_mp4)
    with pytest.raises(ValueError):
        compose_side_by_side_mp4(left_mp4, right_mp4, sym_target, root_dir=out_dir)

    hl_src = out_dir / "hl_src.mp4"
    hl_src.write_bytes(b"x")
    hl_dst = out_dir / "hl_dst.mp4"
    os.link(hl_src, hl_dst)
    with pytest.raises(ValueError):
        compose_side_by_side_mp4(left_mp4, right_mp4, hl_dst, root_dir=out_dir)

    # Valid atomic composition -> 0o600 mode, no staging residue, expected dimensions & frame count
    sbs_path = out_dir / "comparison_side_by_side.mp4"
    written = compose_side_by_side_mp4(
        left_mp4,
        right_mp4,
        sbs_path,
        left_label="Trial 1",
        right_label="Trial 2",
        root_dir=out_dir,
        fps=20,
        max_frames=600,
    )
    assert written == sbs_path.resolve()
    assert stat.S_IMODE(os.lstat(sbs_path).st_mode) == 0o600
    assert not list(out_dir.glob(".sbs_stage_*"))

    reader = imageio.get_reader(str(sbs_path))
    try:
        frames = [f for f in reader]
    finally:
        reader.close()
    assert len(frames) == 12
    assert frames[0].shape == (140 + 28, 180 * 2 + 4, 3)


def test_phase2_cli_arm2_beats_arm0_with_side_by_side_mp4(tmp_path: Path) -> None:
    out_dir = tmp_path / "phase2_cli"
    rc = cli_main(
        [
            "--mode",
            "phase2",
            "--provider",
            "mock",
            "--scenarios",
            "blocking_obstacle,slippery_grasp",
            "--trials",
            "2",
            "--output-dir",
            str(out_dir),
        ]
    )
    assert rc == 0

    summary = json.loads((out_dir / "phase2_summary.json").read_text(encoding="utf-8"))
    assert summary["overall"]["arm0"]["safety_violations"] == 0
    assert summary["overall"]["arm2"]["safety_violations"] == 0
    assert summary["overall"]["arm2"]["success_rate"] > summary["overall"]["arm0"]["success_rate"]
    assert summary["overall"]["arm2"]["first_try_success_trial2_plus"] == 2

    sbs = out_dir / "comparison_side_by_side.mp4"
    assert sbs.exists() and stat.S_IMODE(os.lstat(sbs).st_mode) == 0o600
    reader = imageio.get_reader(str(sbs))
    try:
        frames = [f for f in reader]
    finally:
        reader.close()
    assert len(frames) > 10


def test_u1_compose_side_by_side_mp4_input_path_hardening(tmp_path: Path) -> None:
    out_dir = tmp_path / "vid_in"
    out_dir.mkdir()
    good_l = out_dir / "good_l.mp4"
    good_r = out_dir / "good_r.mp4"
    out_mp4 = out_dir / "out.mp4"
    with RolloutRecorder(good_l, fps=20, root_dir=out_dir) as rec_l:
        for _ in range(4):
            rec_l.add_frame(np.full((64, 64, 3), 80, dtype=np.uint8))
    with RolloutRecorder(good_r, fps=20, root_dir=out_dir) as rec_r:
        for _ in range(4):
            rec_r.add_frame(np.full((64, 64, 3), 160, dtype=np.uint8))

    # Symlinked input MP4 rejected
    sym_in = out_dir / "sym_in.mp4"
    sym_in.symlink_to(good_l)
    with pytest.raises(ValueError):
        compose_side_by_side_mp4(sym_in, good_r, out_mp4, root_dir=out_dir)

    # Hard-linked input MP4 rejected
    hl_in = out_dir / "hl_in.mp4"
    os.link(good_l, hl_in)
    with pytest.raises(ValueError):
        compose_side_by_side_mp4(hl_in, good_r, out_mp4, root_dir=out_dir)
    hl_in.unlink()

    # FIFO input MP4 rejected
    fifo_in = out_dir / "fifo_in.mp4"
    os.mkfifo(fifo_in)
    with pytest.raises(ValueError):
        compose_side_by_side_mp4(fifo_in, good_r, out_mp4, root_dir=out_dir)

    # Directory input MP4 rejected
    dir_in = out_dir / "dir_in.mp4"
    dir_in.mkdir()
    with pytest.raises(ValueError):
        compose_side_by_side_mp4(dir_in, good_r, out_mp4, root_dir=out_dir)

    # Traversal, leading '-', non-.mp4, bare /tmp, and root escape rejected
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(good_l.read_bytes())
    for bad_in in (
        True,
        "",
        "bad\x00.mp4",
        out_dir / "../good_l.mp4",
        out_dir / "-flag.mp4",
        out_dir / "not_mp4.avi",
        "/tmp/in.mp4",
        "/private/tmp/in.mp4",
        outside,
    ):
        with pytest.raises(ValueError):
            compose_side_by_side_mp4(bad_in, good_r, out_mp4, root_dir=out_dir)  # type: ignore[arg-type]


def test_r4_r6_three_arm_symmetric_metrics_non_discriminating_and_trials1_no_sbs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    # R6: --trials 1 must NOT create comparison_side_by_side.mp4 (and recovery_rate=None when 0 failures)
    out_t1 = tmp_path / "trials1"
    rc1 = cli_main(
        [
            "--mode",
            "phase2",
            "--provider",
            "mock",
            "--scenarios",
            "swapped_layout",
            "--trials",
            "1",
            "--output-dir",
            str(out_t1),
        ]
    )
    assert rc1 == 0
    assert not (out_t1 / "comparison_side_by_side.mp4").exists()
    s1 = json.loads((out_t1 / "phase2_summary.json").read_text(encoding="utf-8"))
    assert s1["side_by_side_mp4"] is None
    assert s1["overall"]["arm0"]["recovery_rate"] is None
    assert s1["overall"]["arm1"]["recovery_rate"] is None
    assert s1["overall"]["arm2"]["recovery_rate"] is None
    assert "swapped_layout" in s1["non_discriminating_scenarios"]

    # R4: 3-arm ablation (arm0, arm1, arm2) with symmetric metrics & mock scope label
    out_t3 = tmp_path / "trials3"
    rc3 = cli_main(
        [
            "--mode",
            "phase2",
            "--provider",
            "mock",
            "--scenarios",
            "blocking_obstacle,slippery_grasp,mid_reach_nudge",
            "--trials",
            "3",
            "--output-dir",
            str(out_t3),
        ]
    )
    assert rc3 == 0
    stdout = capsys.readouterr().out
    assert "mock plumbing & ablation smoke test (not real-VLM evidence)" in stdout

    s3 = json.loads((out_t3 / "phase2_summary.json").read_text(encoding="utf-8"))
    assert s3["benchmark_scope"] == "mock plumbing & ablation smoke test (not real-VLM evidence)"
    assert s3["non_discriminating_scenarios"] == ["mid_reach_nudge"]

    expected_keys = {
        "success_rate",
        "trial2plus_first_try_rate",
        "recovery_rate",
        "avg_steps",
        "safety_violations",
    }
    for arm_name in ("arm0", "arm1", "arm2"):
        assert expected_keys.issubset(s3["overall"][arm_name].keys())
        for sc in ("blocking_obstacle", "slippery_grasp", "mid_reach_nudge"):
            assert expected_keys.issubset(s3["per_scenario"][sc][arm_name].keys())

    # Arm 0 -> Arm 1 isolates in-episode REFLECT; Arm 1 -> Arm 2 isolates cross-episode memory
    for sc in ("blocking_obstacle", "slippery_grasp"):
        a0 = s3["per_scenario"][sc]["arm0"]
        a1 = s3["per_scenario"][sc]["arm1"]
        a2 = s3["per_scenario"][sc]["arm2"]
        assert a0["success_rate"] == 0.0
        assert a1["success_rate"] == 1.0
        assert a1["trial2plus_first_try_rate"] == 0.0
        assert a2["success_rate"] == 1.0
        assert a2["trial2plus_first_try_rate"] == 1.0
        assert a2["avg_steps"] < a1["avg_steps"]
