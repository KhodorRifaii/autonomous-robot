"""Focused tests for Module 3: sqlite-vec store, security hygiene, 3-stage retriever, and recovery."""

from __future__ import annotations

import json
import os
import stat
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pytest

from robot_mem.contracts import SafetyError
from robot_mem.memory import (
    EpisodeMemoryRecord,
    EpisodicMemoryStore,
    FailureDiagnostician,
    HashingTextEmbedder,
    MemoryRetriever,
    PendingConsolidation,
    RecoveryPatch,
    RetrievedPatch,
    clamp_recovery_patch,
    consolidate_pending_patches,
    estimate_tokens,
    format_patches_for_prompt,
)


def _sample_scene_graph(*, with_obstacle: bool = False) -> dict:
    objects = {
        "red_cube": {
            "pos_xyz": [0.0, -0.08, 0.822],
            "bbox_xyz": [0.044, 0.044, 0.044],
            "movable": True,
            "relations": (
                ["blocked_top_by(obstacle)", "on(table)"] if with_obstacle else ["on(table)"]
            ),
            "last_seen_step": 1,
        },
        "bin": {
            "pos_xyz": [0.0, 0.18, 0.804],
            "bbox_xyz": [0.18, 0.18, 0.008],
            "movable": False,
            "relations": ["on(table)"],
            "last_seen_step": 1,
        },
    }
    if with_obstacle:
        objects["obstacle"] = {
            "pos_xyz": [0.0, -0.08, 0.86],
            "bbox_xyz": [0.068, 0.108, 0.08],
            "movable": True,
            "relations": ["on(table)"],
            "last_seen_step": 1,
        }
    return {
        "scene_id": "test_scene_0",
        "step": 1,
        "goal": {
            "instruction": "Pick up red_cube and place it inside bin.",
            "target_object": "red_cube",
            "destination": "bin",
            "destination_xyz": [0.0, 0.18, 0.804],
            "success": False,
        },
        "objects": objects,
        "robot": {"ee_xyz": [0.0, 0.0, 1.02], "gripper_width": 0.08, "holding": None},
    }


def _make_record(
    *,
    episode_id: str,
    scenario: str = "slippery_grasp",
    verifier_signal: str = "object_slipped_during_lift",
    object_tags: list[str] | None = None,
    verified_success: bool = True,
    uses: int = 1,
    success_rate: float = 1.0,
    z_offset: float = -0.012,
    root_cause: str = "Cube slipped on lift; grasp deeper and slower.",
) -> EpisodeMemoryRecord:
    now = datetime.now(timezone.utc).isoformat()
    return EpisodeMemoryRecord(
        episode_id=episode_id,
        scenario=scenario,  # type: ignore[arg-type]
        task_name=f"{scenario}_pick_place",
        instruction="Pick up red_cube and place it inside bin.",
        object_tags=object_tags if object_tags is not None else ["bin", "red_cube"],
        failed_skill_name="grasp",
        failed_skill_args={"skill": "grasp", "target": "red_cube", "z_offset": 0.0},
        verifier_signal=verifier_signal,  # type: ignore[arg-type]
        failure_stage="execution",
        root_cause=root_cause,
        recovery_patch=RecoveryPatch(
            patch_id=episode_id,
            patch_type="param_delta",
            symbolic_prefix=[],
            param_delta={"z_offset": z_offset, "speed_scale": 0.25},
            root_cause=root_cause,
        ),
        verified_success=verified_success,
        uses=uses,
        success_rate_on_reuse=success_rate,
        created_at=now,
        updated_at=now,
    )


def test_store_security_hygiene_and_single_file_mode(tmp_path: Path) -> None:
    # Reject traversal, null byte, bare /tmp, :memory:, symlinked parent, symlinked file, hard link
    for bad in (
        tmp_path / "../escape.db",
        "bad\x00name.db",
        "/tmp/memory.db",
        "/private/tmp/memory.db",
        ":memory:",
        "file:memdb1?mode=memory",
    ):
        with pytest.raises(ValueError):
            EpisodicMemoryStore(bad)

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_dir"
    sym_dir.symlink_to(real_dir)
    with pytest.raises(ValueError):
        EpisodicMemoryStore(sym_dir / "memory.db")

    db_dir = tmp_path / "mem"
    db_dir.mkdir()
    target_real = db_dir / "real.db"
    target_real.write_bytes(b"")
    sym_db = db_dir / "link.db"
    sym_db.symlink_to(target_real)
    with pytest.raises(ValueError):
        EpisodicMemoryStore(sym_db)

    hl_src = db_dir / "hl_src.db"
    hl_src.write_bytes(b"")
    hl_dst = db_dir / "hl_dst.db"
    os.link(hl_src, hl_dst)
    with pytest.raises(ValueError):
        EpisodicMemoryStore(hl_dst)

    # Valid DB creates single 0o600 file with DELETE journal mode & vec_version
    db_path = db_dir / "memory.db"
    with EpisodicMemoryStore(db_path) as store:
        assert store.vec_version.startswith("v")
        mode = stat.S_IMODE(os.lstat(db_path).st_mode)
        assert mode == 0o600
        jmode = store._conn.execute("PRAGMA journal_mode").fetchone()[0]
        assert str(jmode).lower() == "delete"
        # SQLite load_extension must be disabled after sqlite_vec.load
        with pytest.raises(Exception):
            store._conn.execute("SELECT load_extension('nonexistent_ext')")

    # No -wal or -shm sidecars left behind
    assert not Path(f"{db_path}-wal").exists()
    assert not Path(f"{db_path}-shm").exists()


def test_hashing_embedder_deterministic_and_unit_norm() -> None:
    emb = HashingTextEmbedder(dim=128)
    v1 = emb.embed("blocking_obstacle | blocked_by_obstacle")
    v2 = emb.embed("blocking_obstacle | blocked_by_obstacle")
    v_empty = emb.embed("   ")
    assert v1.dtype == np.float32 and v1.shape == (128,)
    assert np.array_equal(v1, v2)
    assert abs(float(np.linalg.norm(v1)) - 1.0) < 1e-5
    assert abs(float(np.linalg.norm(v_empty)) - 1.0) < 1e-5


def test_three_stage_retriever_utility_decay_and_prompt_budget(tmp_path: Path) -> None:
    db_path = tmp_path / "run" / "memory.db"
    sg = _sample_scene_graph(with_obstacle=False)

    with EpisodicMemoryStore(db_path) as store:
        # Verified-only store invariant: upsert_episode rejects verified_success=False
        unverified_rec = _make_record(episode_id="unverified_1", verified_success=False, success_rate=1.0)
        with pytest.raises(ValueError, match="unverified"):
            store.upsert_episode(unverified_rec)

        # Even if a pre-existing DB contains an unverified row, Stage-1 SQL still filters it out
        with store._conn:
            store._conn.execute(
                """
                INSERT INTO episodes (
                    episode_id, scenario, task_name, instruction, object_tags_json,
                    failed_skill_name, failed_skill_args_json, verifier_signal,
                    failure_stage, root_cause, recovery_patch_json, verified_success,
                    uses, success_rate_on_reuse, created_at, updated_at
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 1, 1.0, ?, ?)
                """,
                (
                    unverified_rec.episode_id,
                    unverified_rec.scenario,
                    unverified_rec.task_name,
                    unverified_rec.instruction,
                    json.dumps(unverified_rec.object_tags),
                    unverified_rec.failed_skill_name,
                    json.dumps(unverified_rec.failed_skill_args),
                    unverified_rec.verifier_signal,
                    unverified_rec.failure_stage,
                    unverified_rec.root_cause,
                    unverified_rec.recovery_patch.model_dump_json(),
                    unverified_rec.created_at,
                    unverified_rec.updated_at,
                ),
            )
            store._conn.execute(
                "INSERT INTO episode_vecs (episode_id, embedding) VALUES (?, ?)",
                (unverified_rec.episode_id, store.embedder.embed("slippery_grasp").tobytes()),
            )

        store.upsert_episode(
            _make_record(
                episode_id="slip_good",
                scenario="slippery_grasp",
                verifier_signal="object_slipped_during_lift",
                success_rate=1.0,
            ),
            spatial_relations=["red_cube:on(table)"],
        )
        store.upsert_episode(
            _make_record(
                episode_id="slip_decayed",
                scenario="slippery_grasp",
                verifier_signal="object_slipped_during_lift",
                success_rate=1.0,
            ),
            spatial_relations=["red_cube:on(table)"],
        )
        # Penalize slip_decayed twice -> utility decay drops its score deterministically below slip_good
        r1 = store.record_reuse_outcome("slip_decayed", succeeded=False)
        r2 = store.record_reuse_outcome("slip_decayed", succeeded=False)
        assert r1 is not None and r2 is not None
        assert r2.uses == 3
        assert r2.success_rate_on_reuse < r1.success_rate_on_reuse < 1.0

        # Parameterized SQL injection string must never break queries or match unverified rows
        retriever = MemoryRetriever(store)
        hits = retriever.retrieve(
            sg,
            scenario="slippery_grasp",
            skill_name="grasp",
            verifier_signal="object_slipped_during_lift",
            top_k=3,
        )
        ids = [h.episode_id for h in hits]
        assert "unverified_1" not in ids
        assert ids == ["slip_good", "slip_decayed"]
        assert hits[0].score > hits[1].score

        # Signal fallback: asking for a signal with 0 exact rows falls back to scenario/tag match
        broad = retriever.retrieve(
            sg,
            scenario="slippery_grasp",
            skill_name="grasp",
            verifier_signal="gripper_closed_empty_after_lift",
            top_k=2,
        )
        assert len(broad) == 2

    # Prompt budget: <= 400 estimated tokens AND <= 1400 chars even with huge unbroken root_cause
    huge_cause = "A" * 1200
    huge_patches = [
        RetrievedPatch(
            episode_id=f"p{i}",
            scenario="slippery_grasp",
            verifier_signal="object_slipped_during_lift",
            failed_skill_name="grasp",
            root_cause=huge_cause,
            recovery_patch=RecoveryPatch(
                patch_id=f"p{i}",
                patch_type="param_delta",
                symbolic_prefix=[],
                param_delta={"z_offset": -0.012, "speed_scale": 0.25},
                root_cause=huge_cause,
            ),
            uses=1,
            success_rate_on_reuse=1.0,
            vec_sim=0.95,
            object_overlap=1.0,
            score=0.95,
        )
        for i in range(5)
    ]
    formatted = format_patches_for_prompt(huge_patches, max_tokens=400)
    assert len(formatted) <= 1400
    assert estimate_tokens(formatted) <= 400
    parsed = json.loads(formatted)
    assert isinstance(parsed, list) and len(parsed) >= 1

    # Validated dict retrieved_patches path in build_user_payload enforces the same cap
    from robot_mem.planner import build_user_payload

    dict_oversized = [
        {
            "episode_id": f"r{i}",
            "scenario": "slippery_grasp",
            "verifier_signal": "object_slipped_during_lift",
            "failed_skill_name": "grasp",
            "root_cause": "X" * 900,
            "recovery_patch": {
                "patch_id": f"r{i}",
                "patch_type": "param_delta",
                "symbolic_prefix": [],
                "param_delta": {"z_offset": -0.012},
                "root_cause": "X" * 900,
            },
            "uses": 1,
            "success_rate_on_reuse": 1.0,
            "vec_sim": 0.9,
            "object_overlap": 1.0,
            "score": 0.9,
        }
        for i in range(4)
    ]
    user_json = json.loads(build_user_payload(sg, [], retrieved_patches=dict_oversized))
    if "retrieved_patches" in user_json:
        rendered_raw = json.dumps(user_json["retrieved_patches"], separators=(",", ":"))
        assert len(rendered_raw) <= 1400
        assert estimate_tokens(rendered_raw) <= 400


def test_clamp_recovery_patch_diagnostician_and_verified_only_consolidation(tmp_path: Path) -> None:
    # Clamping enforces PARAM_BOUNDS / SPEED_BOUNDS and rejects raw-control keys
    over_patch = RecoveryPatch(
        patch_id="p_clamp",
        patch_type="plan_and_param",
        symbolic_prefix=[
            {"skill": "push_aside", "target": "obstacle", "dx": 0.95, "dy": -0.95, "speed_scale": 2.0}
        ],
        param_delta={"z_offset": -0.50, "speed_scale": 5.0, "release_height": 0.99},
        root_cause="test clamp",
    )
    clamped = clamp_recovery_patch(over_patch)
    assert clamped.param_delta["z_offset"] == -0.03
    assert clamped.param_delta["speed_scale"] == 1.0
    assert clamped.param_delta["release_height"] == 0.15
    assert clamped.symbolic_prefix[0]["dx"] == 0.20
    assert clamped.symbolic_prefix[0]["dy"] == -0.20
    assert clamped.symbolic_prefix[0]["speed_scale"] == 0.80

    # Forbidden raw control key rejected
    bad_raw = RecoveryPatch(
        patch_id="p_bad",
        patch_type="symbolic_prefix",
        symbolic_prefix=[{"skill": "move_to", "target_xyz": [0.0, 0.0, 1.0], "ctrl": [0] * 7}],
        param_delta={},
        root_cause="bad",
    )
    with pytest.raises(ValueError, match="raw-control"):
        clamp_recovery_patch(bad_raw)

    # Diagnostician covers all 5 core failure signals
    diag = FailureDiagnostician()
    sg_obs = _sample_scene_graph(with_obstacle=True)
    for sig in (
        "blocked_by_obstacle",
        "object_slipped_during_lift",
        "target_shifted",
        "placement_missed_bin",
        "gripper_closed_empty_after_lift",
    ):
        res = diag.diagnose(
            sg_obs,
            scenario="blocking_obstacle" if sig == "blocked_by_obstacle" else "slippery_grasp",
            failed_skill={"skill": "grasp", "target": "red_cube"},
            verifier_signal=sig,  # type: ignore[arg-type]
            safety_error=SafetyError(code="OUT_OF_WORKSPACE", message="oob") if sig == "safety_rejected" else None,
        )
        assert res is not None and res.verifier_signal == sig

    # Verified-only consolidation: task_success=False writes 0 rows; task_success=True writes 1 row
    d_slip = diag.diagnose(
        _sample_scene_graph(),
        scenario="slippery_grasp",
        failed_skill={"skill": "grasp", "target": "red_cube"},
        verifier_signal="object_slipped_during_lift",
    )
    assert d_slip is not None
    pending = [
        PendingConsolidation(
            scenario="slippery_grasp",
            task_name="slippery_grasp_pick_place",
            instruction="Pick up red_cube and place it inside bin.",
            object_tags=["bin", "red_cube"],
            spatial_relations=["red_cube:on(table)"],
            failed_skill_name="grasp",
            failed_skill_args={"skill": "grasp", "target": "red_cube"},
            diagnosis=d_slip,
            effect_verified=True,
        )
    ]
    with EpisodicMemoryStore(tmp_path / "c" / "memory.db") as store:
        assert consolidate_pending_patches(store, pending, task_success=False) == []
        assert store.count_episodes() == 0
        saved = consolidate_pending_patches(store, pending, task_success=True)
        assert len(saved) == 1
        assert store.count_episodes(verified_only=True) == 1


def test_r3_single_candidate_vector_distance_and_parity(tmp_path: Path) -> None:
    sg = _sample_scene_graph(with_obstacle=False)
    with EpisodicMemoryStore(tmp_path / "r3" / "memory.db") as store:
        store.upsert_episode(
            _make_record(
                episode_id="ep_close",
                scenario="blocking_obstacle",
                verifier_signal="blocked_by_obstacle",
            ),
            spatial_relations=["red_cube:blocked_top_by(obstacle)"],
        )
        store.upsert_episode(
            _make_record(
                episode_id="ep_target",
                scenario="slippery_grasp",
                verifier_signal="object_slipped_during_lift",
            ),
            spatial_relations=["red_cube:on(table)"],
        )
        qvec = store.embedder.embed("blocking_obstacle | Pick up red_cube | red_cube:blocked_top_by(obstacle)")
        dist_both = store.query_vector_distances(qvec, ["ep_close", "ep_target"])
        dist_single = store.query_vector_distances(qvec, ["ep_target"])
        assert "ep_target" in dist_single
        assert dist_single["ep_target"] == pytest.approx(dist_both["ep_target"], abs=1e-6)

        hits = MemoryRetriever(store).retrieve(
            sg,
            scenario="slippery_grasp",
            skill_name="grasp",
            verifier_signal="object_slipped_during_lift",
            top_k=3,
        )
        assert len(hits) == 1
        assert hits[0].episode_id == "ep_target"
        assert hits[0].vec_sim > 0.0


def test_r7_r9_u4_u5_store_and_schema_hardening(tmp_path: Path) -> None:
    from pydantic import ValidationError

    from robot_mem.memory import validate_db_path

    # R7: min_length=1 on episode_id
    with pytest.raises(ValidationError):
        _make_record(episode_id="")
    with pytest.raises(ValidationError):
        _make_record(episode_id="   ")

    # U5: case-insensitive file: URI rejection
    with pytest.raises(ValueError):
        validate_db_path("FILE:memdb1?mode=memory")

    # U4: hard-linked, FIFO, and directory sidecars refused
    for suffix in ("-journal", "-wal", "-shm"):
        d_hl = tmp_path / f"side_hl_{suffix}"
        d_hl.mkdir()
        src = d_hl / "other.txt"
        src.write_text("x", encoding="utf-8")
        os.link(src, d_hl / f"memory.db{suffix}")
        with pytest.raises(ValueError):
            validate_db_path(d_hl / "memory.db")

        d_fifo = tmp_path / f"side_fifo_{suffix}"
        d_fifo.mkdir()
        os.mkfifo(d_fifo / f"memory.db{suffix}")
        with pytest.raises(ValueError):
            validate_db_path(d_fifo / "memory.db")

        d_dir = tmp_path / f"side_dir_{suffix}"
        d_dir.mkdir()
        (d_dir / f"memory.db{suffix}").mkdir()
        with pytest.raises(ValueError):
            validate_db_path(d_dir / "memory.db")

    db_path = tmp_path / "hardened" / "memory.db"
    with EpisodicMemoryStore(db_path) as store:
        # R7: model_construct(verified_success="no") rejected
        bad_construct = EpisodeMemoryRecord.model_construct(
            episode_id="bad_bool",
            scenario="slippery_grasp",
            task_name="t",
            instruction="i",
            object_tags=["red_cube"],
            failed_skill_name="grasp",
            failed_skill_args={},
            verifier_signal="object_slipped_during_lift",
            failure_stage="execution",
            root_cause="rc",
            recovery_patch=RecoveryPatch(
                patch_id="p",
                patch_type="param_delta",
                symbolic_prefix=[],
                param_delta={"z_offset": -0.01},
                root_cause="rc",
            ),
            verified_success="no",
            uses=1,
            success_rate_on_reuse=1.0,
            created_at="2026-12-17T00:00:00Z",
            updated_at="2026-12-17T00:00:00Z",
        )
        with pytest.raises(ValueError, match="unverified"):
            store.upsert_episode(bad_construct)

        # R7: re-upsert preserves uses and success_rate_on_reuse
        store.upsert_episode(_make_record(episode_id="ep_keep"))
        for _ in range(5):
            store.record_reuse_outcome("ep_keep", succeeded=True)
        before = store.get_episode("ep_keep")
        assert before is not None and before.uses == 6
        store.upsert_episode(_make_record(episode_id="ep_keep", root_cause="updated cause"))
        after = store.get_episode("ep_keep")
        assert after is not None and after.uses == 6 and after.success_rate_on_reuse == 1.0

    # R9: fail-fast embedder dim & ID mismatch on DB open
    with pytest.raises(ValueError, match="dimension"):
        EpisodicMemoryStore(db_path, embedder=HashingTextEmbedder(dim=64))

    class _OtherEmbedder:
        dim = 128
        embedder_id = "other-embedder-v1"

        def embed(self, text: str) -> np.ndarray:
            out = np.zeros(128, dtype=np.float32)
            out[0] = 1.0
            return out

    with pytest.raises(ValueError, match="Embedder ID"):
        EpisodicMemoryStore(db_path, embedder=_OtherEmbedder())


def test_u2_u3_r8_clamp_read_path_and_prompt_validation(tmp_path: Path) -> None:
    from pydantic import ValidationError

    from robot_mem.planner import build_user_payload

    # U2: surrogates, bool, non-finite, 10**400, unknown extra keys, OOB target_xyz
    bad_prefixes = [
        [{"skill": "grasp", "target": "red_\ud800cube"}],
        [{"skill": "grasp", "target": "red_cube", "bad_\ud800key": 1}],
        [{"skill": "grasp", "target": "red_cube", "z_offset": True}],
        [{"skill": "grasp", "target": "red_cube", "z_offset": np.bool_(True)}],
        [{"skill": "grasp", "target": "red_cube", "z_offset": float("nan")}],
        [{"skill": "grasp", "target": "red_cube", "z_offset": 10**400}],
        [{"skill": "grasp", "target": "red_cube", "extra_key": "nope"}],
        [{"skill": "move_to", "target_xyz": [0.95, 0.0, 1.0], "speed_scale": 0.5}],
        [{"skill": "move_to", "target_xyz": [0.0, 0.0, 0.2], "speed_scale": 0.5}],
    ]
    for prefix in bad_prefixes:
        p = RecoveryPatch.model_construct(
            patch_id="p_bad",
            patch_type="symbolic_prefix",
            symbolic_prefix=prefix,
            param_delta={},
            root_cause="rc",
        )
        with pytest.raises(ValueError):
            clamp_recovery_patch(p)

    # 10**400 in param_delta -> ValueError
    p_big_delta = RecoveryPatch.model_construct(
        patch_id="p_big",
        patch_type="param_delta",
        symbolic_prefix=[],
        param_delta={"z_offset": 10**400},
        root_cause="rc",
    )
    with pytest.raises(ValueError):
        clamp_recovery_patch(p_big_delta)

    # R8 + U5: build_user_payload rejects raw incomplete dicts, mixed invalid lists, bool/0 max_patch_tokens
    sg = _sample_scene_graph()
    with pytest.raises((ValueError, ValidationError)):
        build_user_payload(sg, [], retrieved_patches=[{"patch_id": "r0", "cause": "X"}])  # type: ignore[arg-type]

    valid_rp = RetrievedPatch(
        episode_id="ep1",
        scenario="slippery_grasp",
        verifier_signal="object_slipped_during_lift",
        failed_skill_name="grasp",
        root_cause="rc",
        recovery_patch=RecoveryPatch(
            patch_id="ep1",
            patch_type="param_delta",
            symbolic_prefix=[],
            param_delta={"z_offset": -0.012},
            root_cause="rc",
        ),
        uses=1,
        success_rate_on_reuse=1.0,
        vec_sim=0.9,
        object_overlap=1.0,
        score=0.9,
    )
    with pytest.raises((ValueError, ValidationError)):
        build_user_payload(sg, [], retrieved_patches=[valid_rp, {"patch_id": "raw_bad"}])  # type: ignore[list-item]
    with pytest.raises(ValueError):
        build_user_payload(sg, [], retrieved_patches=[valid_rp], max_patch_tokens=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        build_user_payload(sg, [], retrieved_patches=[valid_rp], max_patch_tokens=0)

    # U3: tampered DB rows rejected by get_episode and skipped in retrieval
    db_path = tmp_path / "tampered" / "memory.db"
    with EpisodicMemoryStore(db_path) as store:
        store.upsert_episode(_make_record(episode_id="ep_valid"))
        store.upsert_episode(_make_record(episode_id="ep_tampered_ctrl"))
        store.upsert_episode(_make_record(episode_id="ep_tampered_nan"))

        bad_ctrl_json = json.dumps(
            {
                "patch_id": "ep_tampered_ctrl",
                "patch_type": "symbolic_prefix",
                "symbolic_prefix": [{"skill": "move_to", "target_xyz": [0.0, 0.0, 1.0], "ctrl": [0] * 7}],
                "param_delta": {},
                "root_cause": "tampered",
            }
        )
        with store._conn:
            store._conn.execute(
                "UPDATE episodes SET recovery_patch_json = ? WHERE episode_id = ?",
                (bad_ctrl_json, "ep_tampered_ctrl"),
            )
            store._conn.execute(
                "UPDATE episodes SET recovery_patch_json = ? WHERE episode_id = ?",
                ('{"patch_id":"ep_tampered_nan","patch_type":"param_delta","symbolic_prefix":[],"param_delta":{"z_offset":NaN},"root_cause":"nan"}', "ep_tampered_nan"),
            )

        with pytest.raises(ValueError):
            store.get_episode("ep_tampered_ctrl")
        with pytest.raises(ValueError):
            store.get_episode("ep_tampered_nan")

        hits = MemoryRetriever(store).retrieve(
            sg,
            scenario="slippery_grasp",
            skill_name="grasp",
            verifier_signal="object_slipped_during_lift",
            top_k=5,
        )
        assert [h.episode_id for h in hits] == ["ep_valid"]


def test_r1_r2_r5_reuse_accounting_outage_immunity_and_write_gate(tmp_path: Path) -> None:
    import asyncio

    from robot_mem.planner import MockPlannerProvider, ProviderUnavailableError, System2Planner, run_episode
    from robot_mem.sim import SimAdapter

    db_path = tmp_path / "r1r2r5" / "memory.db"
    planner = System2Planner(MockPlannerProvider(naive_baseline=True))

    with EpisodicMemoryStore(db_path) as store:
        retriever = MemoryRetriever(store)
        diagnostician = FailureDiagnostician()

        # R1: 4 successful episodes on slippery_grasp -> uses == 4, success_rate_on_reuse == 1.0
        for seed in range(4):
            tr = asyncio.run(
                run_episode(
                    SimAdapter(viewer=False, scenario="slippery_grasp", camera_height=120, camera_width=160),
                    planner,
                    seed=seed,
                    max_steps=8,
                    scenario="slippery_grasp",
                    memory_store=store,
                    retriever=retriever,
                    diagnostician=diagnostician,
                    close_adapter=True,
                )
            )
            assert tr.task_success is True
        rec = store.get_episode("slippery_grasp:object_slipped_during_lift:deep_slow_grasp")
        assert rec is not None
        assert rec.uses == 4
        assert rec.success_rate_on_reuse == 1.0

        # R2: Provider outage on step 0 does NOT decay good patch
        class _OutageProvider:
            name = "outage"
            model = "outage-v1"

            async def generate_json(self, system_prompt, user_payload, image_rgb=None):
                raise ProviderUnavailableError("503 outage", provider="outage", status_code=503)

        outage_tr = asyncio.run(
            run_episode(
                SimAdapter(viewer=False, scenario="slippery_grasp", camera_height=120, camera_width=160),
                System2Planner(_OutageProvider()),
                seed=0,
                max_steps=4,
                scenario="slippery_grasp",
                memory_store=store,
                retriever=retriever,
                diagnostician=diagnostician,
                close_adapter=True,
            )
        )
        assert outage_tr.error is not None
        assert outage_tr.reused_patch_ids == []
        rec_after_outage = store.get_episode("slippery_grasp:object_slipped_during_lift:deep_slow_grasp")
        assert rec_after_outage is not None
        assert rec_after_outage.uses == 4
        assert rec_after_outage.success_rate_on_reuse == 1.0

        # R2b: Outage on Step 1 (after Step 0 succeeded) also skips reuse updates
        class _Step1OutageProvider(MockPlannerProvider):
            def __init__(self) -> None:
                super().__init__(naive_baseline=True)
                self.calls = 0

            async def generate_json(self, system_prompt, user_payload, image_rgb=None):
                self.calls += 1
                if self.calls >= 2:
                    raise ProviderUnavailableError("step1 outage", provider="outage", status_code=503)
                return await super().generate_json(system_prompt, user_payload, image_rgb=image_rgb)

        step1_outage_tr = asyncio.run(
            run_episode(
                SimAdapter(viewer=False, scenario="slippery_grasp", camera_height=120, camera_width=160),
                System2Planner(_Step1OutageProvider()),
                seed=0,
                max_steps=4,
                scenario="slippery_grasp",
                memory_store=store,
                retriever=retriever,
                diagnostician=diagnostician,
                close_adapter=True,
            )
        )
        assert step1_outage_tr.error is not None
        rec_after_s1 = store.get_episode("slippery_grasp:object_slipped_during_lift:deep_slow_grasp")
        assert rec_after_s1 is not None
        assert rec_after_s1.uses == 4
        assert rec_after_s1.success_rate_on_reuse == 1.0

    # R1b: Same failure signal recurring AFTER patch was applied penalizes ONCE (uses 1 -> 2, not 3)
    db_r1b = tmp_path / "r1b" / "memory.db"
    with EpisodicMemoryStore(db_r1b) as store_r1b:
        ret_r1b = MemoryRetriever(store_r1b)
        diag_r1b = FailureDiagnostician()
        tr_recur = asyncio.run(
            run_episode(
                SimAdapter(viewer=False, scenario="mid_reach_nudge", camera_height=120, camera_width=160),
                planner,
                seed=0,
                max_steps=8,
                scenario="mid_reach_nudge",
                memory_store=store_r1b,
                retriever=ret_r1b,
                diagnostician=diag_r1b,
                close_adapter=True,
            )
        )
        assert tr_recur.task_success is True
        tr_recur2 = asyncio.run(
            run_episode(
                SimAdapter(viewer=False, scenario="mid_reach_nudge", camera_height=120, camera_width=160),
                planner,
                seed=1,
                max_steps=8,
                scenario="mid_reach_nudge",
                memory_store=store_r1b,
                retriever=ret_r1b,
                diagnostician=diag_r1b,
                close_adapter=True,
            )
        )
        assert tr_recur2.task_success is True
        rec_nudge = store_r1b.get_episode("mid_reach_nudge:target_shifted:relocalize_grasp")
        assert rec_nudge is not None
        assert rec_nudge.uses == 2
        assert rec_nudge.success_rate_on_reuse == pytest.approx(0.425, abs=1e-6)

    # R5: mid_reach_nudge where planner ignores diagnosed patch and succeeds with nominal params
    db_r5 = tmp_path / "r5" / "memory.db"

    class _IgnorePatchMockProvider(MockPlannerProvider):
        async def generate_json(self, system_prompt, user_payload, image_rgb=None):
            payload = json.loads(user_payload)
            payload.pop("retrieved_patches", None)
            return await super().generate_json(
                system_prompt,
                json.dumps(payload, separators=(",", ":"), allow_nan=False),
                image_rgb=image_rgb,
            )

    with EpisodicMemoryStore(db_r5) as store_r5:
        tr_r5 = asyncio.run(
            run_episode(
                SimAdapter(viewer=False, scenario="mid_reach_nudge", camera_height=120, camera_width=160),
                System2Planner(_IgnorePatchMockProvider(naive_baseline=True)),
                seed=0,
                max_steps=8,
                scenario="mid_reach_nudge",
                memory_store=store_r5,
                retriever=MemoryRetriever(store_r5),
                diagnostician=FailureDiagnostician(),
                close_adapter=True,
            )
        )
        assert tr_r5.task_success is True
        assert tr_r5.consolidated_patch_ids == []
        assert store_r5.count_episodes() == 0
