"""Phase 4B tests: Phase 3B polish, multi-object NL goal parsing, and Mission Control Studio API."""

from __future__ import annotations

import asyncio
import json
import os
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from robot_mem.contracts import (
    RESIDUAL_ACTION_SCALES,
    GoalSpec,
    ObjectState,
    RobotState,
    SceneState,
)
from robot_mem.planner.providers import MockPlannerProvider


def _make_scene_state(
    *,
    holding: str | None = None,
    multi_object: bool = False,
    target_object: str = "red_cube",
    destination: str = "bin",
    instruction: str | None = None,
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
    if multi_object:
        objects["blue_cube"] = ObjectState(
            name="blue_cube",
            pos_xyz=(-0.06, -0.08, 0.822),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            bbox_xyz=(0.044, 0.044, 0.044),
            in_gripper=(holding == "blue_cube"),
            contact_with=[] if holding == "blue_cube" else ["table"],
            movable=True,
        )
        objects["green_cube"] = ObjectState(
            name="green_cube",
            pos_xyz=(0.08, -0.08, 0.822),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            bbox_xyz=(0.044, 0.044, 0.044),
            in_gripper=(holding == "green_cube"),
            contact_with=[] if holding == "green_cube" else ["table"],
            movable=True,
        )
        objects["sort_zone"] = ObjectState(
            name="sort_zone",
            pos_xyz=(0.0, -0.18, 0.804),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            bbox_xyz=(0.18, 0.18, 0.008),
            in_gripper=False,
            contact_with=["table"],
            movable=False,
        )
    dest_pos = objects[destination].pos_xyz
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
            instruction=instruction or f"Pick up {target_object} and place it inside {destination}.",
            target_object=target_object,
            destination=destination,
            destination_xyz=dest_pos,
            success=False,
        ),
    )


# ---------------------------------------------------------------------------
# Deliverable 1: Phase 3B Polish (5 fixes)
# ---------------------------------------------------------------------------


class _FixedActionModel:
    def __init__(self, action: np.ndarray) -> None:
        self._action = np.asarray(action, dtype=np.float32)

    def predict(self, obs: np.ndarray, deterministic: bool = True) -> tuple[np.ndarray, None]:
        del obs, deterministic
        return self._action.copy(), None


def test_predict_param_delta_preserves_signed_negative_deltas() -> None:
    from robot_mem.learning.residual_policy import PolicyManifest, ResidualPolicyAdapter

    manifest = PolicyManifest(
        algorithm="ppo",
        env_schema_version="residual_skill_env_v1",
        obs_dim=35,
        action_dim=6,
        model_filename="model.zip",
        model_sha256="0" * 64,
        normalize_obs=False,
        obs_mean=[],
        obs_var=[],
        clip_obs=10.0,
        epsilon=1e-8,
        train_seed=1000,
        train_seed_start=1000,
        total_timesteps=32,
        scenarios=["blocking_obstacle"],
    )
    neg_action = np.array([-0.8, -0.6, -0.5, -0.4, -0.3, -0.7], dtype=np.float32)
    adapter = ResidualPolicyAdapter(model=_FixedActionModel(neg_action), manifest=manifest)  # type: ignore[arg-type]

    state = _make_scene_state()
    grasp_deltas = adapter.predict_param_delta("grasp", state)
    assert grasp_deltas["z_offset"] < 0.0
    assert grasp_deltas["speed_scale"] < 0.0
    assert grasp_deltas["approach_pitch_deg"] < 0.0
    assert abs(grasp_deltas["speed_scale"]) <= RESIDUAL_ACTION_SCALES["speed_scale_delta"] + 1e-6
    assert (
        abs(grasp_deltas["approach_pitch_deg"])
        <= RESIDUAL_ACTION_SCALES["approach_pitch_deg_delta"] + 1e-6
    )

    place_deltas = adapter.predict_param_delta("place", _make_scene_state(holding="red_cube"))
    assert "place_speed_scale" in place_deltas
    assert "speed_scale" not in place_deltas
    assert place_deltas["place_speed_scale"] < 0.0
    assert place_deltas["release_height"] < 0.0
    assert abs(place_deltas["release_height"]) <= RESIDUAL_ACTION_SCALES["release_height_delta"] + 1e-6


@pytest.mark.parametrize(
    "bad_device",
    ["cpu;rm", "cuda:abc", "cuda:-1", "gpu", "cpu\n", "cuda:", "auto:0", ""],
)
def test_validate_device_rejects_invalid_strings(bad_device: str) -> None:
    from robot_mem.learning.residual_policy import _validate_device

    with pytest.raises(ValueError):
        _validate_device(bad_device)


@pytest.mark.parametrize("good_device", ["auto", "cpu", "mps", "xpu", "cuda", "cuda:0", "cuda:12"])
def test_validate_device_accepts_allowlisted_devices(good_device: str) -> None:
    from robot_mem.learning.residual_policy import _validate_device

    assert _validate_device(good_device) == good_device


def test_read_regular_file_bytes_uses_o_nonblock(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from robot_mem.learning.residual_policy import _read_regular_file_bytes

    target = tmp_path / "sample.txt"
    target.write_bytes(b"hello")
    seen_flags: list[int] = []
    real_open = os.open

    def _spy_open(path: str, flags: int, *args: Any, **kwargs: Any) -> int:
        seen_flags.append(flags)
        return real_open(path, flags, *args, **kwargs)

    monkeypatch.setattr(os, "open", _spy_open)
    assert _read_regular_file_bytes(target, max_bytes=1024, label="sample") == b"hello"
    assert seen_flags
    if hasattr(os, "O_NONBLOCK"):
        assert seen_flags[0] & os.O_NONBLOCK


def test_cli_validate_root_dir_rejects_leading_dash_before_mkdir(tmp_path: Path) -> None:
    from robot_mem.cli import _validate_root_dir

    bad_dir = tmp_path / "-bad"
    with pytest.raises(ValueError):
        _validate_root_dir(bad_dir, create=True)
    assert not bad_dir.exists()

    with pytest.raises(ValueError):
        _validate_root_dir("-relative-bad", create=True)


def test_cli_parser_has_train_seed_start_and_multi_object_clutter() -> None:
    from robot_mem.cli import PHASE2_DEFAULT_SCENARIOS, _parse_scenarios_arg, build_parser

    parser = build_parser()
    args = parser.parse_args(["--mode", "phase3", "--train-seed-start", "2500"])
    assert args.train_seed_start == 2500
    assert "multi_object_clutter" not in PHASE2_DEFAULT_SCENARIOS
    assert _parse_scenarios_arg("multi_object_clutter") == ["multi_object_clutter"]


def test_plots_generate_with_updated_legend_layout(tmp_path: Path) -> None:
    from robot_mem.eval.plots import generate_ablation_plots

    def _arm(rate: float, steps: float) -> dict[str, Any]:
        return {
            "episodes": 3,
            "successes": int(round(rate * 3)),
            "success_rate": rate,
            "avg_steps": steps,
            "safety_violations": 0,
        }

    summary = {
        "benchmark_scope": "test scope",
        "scenarios": ["blocking_obstacle", "slippery_grasp"],
        "per_scenario": {
            "blocking_obstacle": {
                "arm0": _arm(0.0, 8.0),
                "arm1": _arm(1.0, 4.0),
                "arm2": _arm(1.0, 3.0),
                "arm3": _arm(1.0, 3.0),
                "non_discriminating": False,
            },
            "slippery_grasp": {
                "arm0": _arm(0.0, 8.0),
                "arm1": _arm(1.0, 4.0),
                "arm2": _arm(1.0, 2.5),
                "arm3": _arm(1.0, 2.5),
                "non_discriminating": False,
            },
        },
        "overall": {
            "arm0": _arm(0.0, 8.0),
            "arm1": _arm(1.0, 4.0),
            "arm2": _arm(1.0, 2.75),
            "arm3": _arm(1.0, 2.75),
        },
    }
    out = generate_ablation_plots(summary, tmp_path / "plots", root_dir=tmp_path)
    assert Path(out["success_rate_png"]).is_file()
    assert Path(out["steps_by_scenario_png"]).is_file()


# ---------------------------------------------------------------------------
# Deliverable 2: Multi-Object NL Goal Parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("instruction", "expected"),
    [
        ("Pick up blue_cube and place it in sort_zone", ("blue_cube", "sort_zone")),
        ("Put the green cube into the sorting tray", ("green_cube", "sort_zone")),
        ("Move red block to the drop zone", ("red_cube", "bin")),
        ("Grab blue and put it in the basket", ("blue_cube", "bin")),
        ("Do something generic", (None, None)),
        ("", (None, None)),
    ],
)
def test_parse_nl_goal(instruction: str, expected: tuple[str | None, str | None]) -> None:
    from robot_mem.planner.providers import parse_nl_goal

    assert parse_nl_goal(instruction) == expected


def test_mock_planner_honors_multi_object_nl_goal_override() -> None:
    provider = MockPlannerProvider(naive_baseline=True)
    state = _make_scene_state(
        multi_object=True,
        target_object="red_cube",
        destination="bin",
        instruction="Pick up blue_cube and place it in sort_zone",
    )
    payload = {
        "scene_graph": {
            "goal": state.goal.model_dump(),
            "objects": {k: v.model_dump() for k, v in state.objects.items()},
            "robot": state.robot.model_dump(),
        },
        "recent_history": [],
        "retrieved_patches": [],
    }
    raw_text, _ = asyncio.run(provider.generate_json("sys", json.dumps(payload)))
    call = json.loads(raw_text)
    assert call["skill"] == "grasp"
    assert call["target"] == "blue_cube"

    held_state = _make_scene_state(
        holding="blue_cube",
        multi_object=True,
        target_object="red_cube",
        destination="bin",
        instruction="Pick up blue_cube and place it in sort_zone",
    )
    held_payload = {
        "scene_graph": {
            "goal": held_state.goal.model_dump(),
            "objects": {k: v.model_dump() for k, v in held_state.objects.items()},
            "robot": held_state.robot.model_dump(),
        },
        "recent_history": [],
        "retrieved_patches": [],
    }
    raw_place, _ = asyncio.run(provider.generate_json("sys", json.dumps(held_payload)))
    place_call = json.loads(raw_place)
    assert place_call["skill"] == "place"
    assert place_call["destination"] == "sort_zone"


# ---------------------------------------------------------------------------
# Deliverable 3: Mission Control Studio FastAPI + WebSocket API & Security
# ---------------------------------------------------------------------------


def _studio_headers(port: int = 8765) -> dict[str, str]:
    return {
        "Host": f"127.0.0.1:{port}",
        "Origin": f"http://127.0.0.1:{port}",
        "Content-Type": "application/json",
    }


def test_studio_api_endpoints_and_memory_lifecycle(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    app = create_studio_app(
        port=8765,
        default_scenario="blocking_obstacle",
        db_path=tmp_path / "studio_memory.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    headers = _studio_headers(8765)

    with TestClient(app) as client:
        # 1. Health
        r_health = client.get("/api/health", headers={"Host": "127.0.0.1:8765"})
        assert r_health.status_code == 200
        health = r_health.json()
        assert health["ok"] is True
        assert health["version"] == "0.4.0"
        assert "multi_object_clutter" in health["scenarios"]
        assert health["arms"] == ["arm0", "arm1", "arm2", "arm3"]
        assert health["cameras"] == ["agentview", "frontview", "robot0_eye_in_hand"]
        assert health["busy"] is False

        # 2. State
        r_state = client.get("/api/state", headers={"Host": "127.0.0.1:8765"})
        assert r_state.status_code == 200
        state = r_state.json()
        assert state["scenario"] == "blocking_obstacle"
        assert state["safety"]["max_force_n"] == 120.0
        assert state["safety"]["zero_raw_torque_locked"] is True
        assert isinstance(state["frame_b64"], str) and len(state["frame_b64"]) > 100

        # 3. Frame JPEG
        r_jpg = client.get("/api/frame.jpg?camera=agentview", headers={"Host": "127.0.0.1:8765"})
        assert r_jpg.status_code == 200
        assert r_jpg.headers["content-type"].startswith("image/jpeg")
        assert r_jpg.content[:2] == b"\xff\xd8"

        r_bad_cam = client.get("/api/frame.jpg?camera=invalid_cam", headers={"Host": "127.0.0.1:8765"})
        assert r_bad_cam.status_code == 400

        # 4. Reset validation (incompatible target on clean -> 400)
        r_bad_reset = client.post(
            "/api/reset",
            headers=headers,
            json={"scenario": "clean", "target_object": "blue_cube"},
        )
        assert r_bad_reset.status_code == 400

        r_reset = client.post(
            "/api/reset",
            headers=headers,
            json={"scenario": "blocking_obstacle", "seed": 0, "arm": "arm0"},
        )
        assert r_reset.status_code == 200
        assert r_reset.json()["arm"] == "arm0"

        # 5. Command with arm0 -> does not populate memory
        r_cmd0 = client.post(
            "/api/command",
            headers=headers,
            json={
                "instruction": "Pick up red_cube and place it inside bin.",
                "arm": "arm0",
                "scenario": "blocking_obstacle",
                "max_steps": 4,
            },
        )
        assert r_cmd0.status_code == 200
        cmd0 = r_cmd0.json()
        assert cmd0["arm"] == "arm0"
        assert cmd0["consolidated_patch_ids"] == []
        assert "state" in cmd0

        r_mem0 = client.get("/api/memory", headers={"Host": "127.0.0.1:8765"})
        assert r_mem0.status_code == 200
        assert r_mem0.json()["count"] == 0

        # 6. Command with arm2 -> recovers & consolidates verified patch into memory
        r_cmd2 = client.post(
            "/api/command",
            headers=headers,
            json={
                "instruction": "Pick up red_cube and place it inside bin.",
                "arm": "arm2",
                "scenario": "blocking_obstacle",
                "max_steps": 8,
                "reset_first": True,
            },
        )
        assert r_cmd2.status_code == 200
        cmd2 = r_cmd2.json()
        assert cmd2["arm"] == "arm2"
        assert cmd2["task_success"] is True
        assert len(cmd2["consolidated_patch_ids"]) >= 1

        r_mem2 = client.get("/api/memory?q=blocking", headers={"Host": "127.0.0.1:8765"})
        assert r_mem2.status_code == 200
        mem2 = r_mem2.json()
        assert mem2["count"] >= 1
        assert mem2["patches"][0]["scenario"] == "blocking_obstacle"

        # 7. Perturbations
        for kind in ("nudge", "slip", "reset_friction"):
            r_p = client.post("/api/perturb", headers=headers, json={"kind": kind})
            assert r_p.status_code == 200
            body_p = r_p.json()
            assert body_p["ok"] is True
            assert body_p["kind"] == kind
            assert "state" in body_p

        # 8. Memory reset
        r_mreset = client.post("/api/memory/reset", headers=headers, json={})
        assert r_mreset.status_code == 200
        assert r_mreset.json()["ok"] is True
        assert r_mreset.json()["cleared"] >= 1

        r_mem_after = client.get("/api/memory", headers={"Host": "127.0.0.1:8765"})
        assert r_mem_after.status_code == 200
        assert r_mem_after.json()["count"] == 0

        # 9. Ablation GET (empty initially)
        r_abl = client.get("/api/ablation", headers={"Host": "127.0.0.1:8765"})
        assert r_abl.status_code == 200
        assert r_abl.json()["available"] is False


def test_studio_security_host_origin_ws_and_artifacts(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient
    from starlette.websockets import WebSocketDisconnect

    from robot_mem.studio.server import create_studio_app

    ablation_dir = tmp_path / "ablation"
    ablation_dir.mkdir(parents=True, exist_ok=True)
    good_png = ablation_dir / "ablation_success_rate.png"
    good_png.write_bytes(b"\x89PNG\r\n\x1a\n" + b"\x00" * 32)

    outside_file = tmp_path / "secret.png"
    outside_file.write_bytes(b"\x89PNG\r\n\x1a\n" + b"SECRET")
    sym_png = ablation_dir / "symlink_escape.png"
    sym_png.symlink_to(outside_file)

    disallowed_ext = ablation_dir / "notes.txt"
    disallowed_ext.write_text("nope", encoding="utf-8")

    app = create_studio_app(
        port=8765,
        default_scenario="clean",
        db_path=tmp_path / "sec_memory.db",
        ablation_dir=ablation_dir,
        allow_testserver=False,
    )

    with TestClient(app) as client:
        # 1. Host header DNS rebinding -> 421
        r_rebind = client.get("/api/health", headers={"Host": "evil.attacker:8765"})
        assert r_rebind.status_code == 421

        # 2. Disallowed Origin on POST -> 403
        r_bad_origin = client.post(
            "/api/perturb",
            headers={
                "Host": "127.0.0.1:8765",
                "Origin": "https://evil.attacker",
                "Content-Type": "application/json",
            },
            json={"kind": "nudge"},
        )
        assert r_bad_origin.status_code == 403

        # 3. Disallowed Sec-Fetch-Site on POST -> 403
        r_cross_site = client.post(
            "/api/perturb",
            headers={
                "Host": "127.0.0.1:8765",
                "Origin": "http://127.0.0.1:8765",
                "Sec-Fetch-Site": "cross-site",
                "Content-Type": "application/json",
            },
            json={"kind": "nudge"},
        )
        assert r_cross_site.status_code == 403

        # 4. Non-JSON Content-Type on POST with body -> 415
        r_bad_ct = client.post(
            "/api/perturb",
            headers={
                "Host": "127.0.0.1:8765",
                "Origin": "http://127.0.0.1:8765",
                "Content-Type": "text/plain",
            },
            content='{"kind": "nudge"}',
        )
        assert r_bad_ct.status_code in (400, 403, 415)

        # 5. Artifacts: valid PNG succeeds, traversal/symlink/bad-ext refused
        r_ok_art = client.get(
            "/api/artifacts/ablation_success_rate.png",
            headers={"Host": "127.0.0.1:8765"},
        )
        assert r_ok_art.status_code == 200
        assert r_ok_art.content[:8] == b"\x89PNG\r\n\x1a\n"

        r_sym = client.get(
            "/api/artifacts/symlink_escape.png",
            headers={"Host": "127.0.0.1:8765"},
        )
        assert r_sym.status_code in (400, 403, 404)

        r_trav = client.get(
            "/api/artifacts/..%2Fsecret.png",
            headers={"Host": "127.0.0.1:8765"},
        )
        assert r_trav.status_code in (400, 403, 404)

        r_ext = client.get(
            "/api/artifacts/notes.txt",
            headers={"Host": "127.0.0.1:8765"},
        )
        assert r_ext.status_code in (400, 403, 404)

        # 6. WebSocket /ws/live: missing Origin rejected
        with pytest.raises((WebSocketDisconnect, Exception)):
            with client.websocket_connect(
                "/ws/live",
                headers={"Host": "127.0.0.1:8765"},
            ):
                pass

        # 7. WebSocket /ws/live: disallowed Origin rejected
        with pytest.raises((WebSocketDisconnect, Exception)):
            with client.websocket_connect(
                "/ws/live",
                headers={"Host": "127.0.0.1:8765", "Origin": "https://evil.attacker"},
            ):
                pass

        # 8. WebSocket /ws/live: valid localhost Origin connects and receives initial state
        with client.websocket_connect(
            "/ws/live",
            headers={"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"},
        ) as ws:
            msg = ws.receive_json()
            assert msg["type"] == "state"
            assert msg["payload"]["scenario"] == "clean"


# ---------------------------------------------------------------------------
# Phase 4B Round-2 Regression Tests (Rami 1-6 + Ultron 1-3)
# ---------------------------------------------------------------------------


def test_studio_run_ablation_main_thread_mode(tmp_path: Path) -> None:
    from robot_mem.studio.server import AblationRunRequest, _StudioRuntime

    async def _exercise() -> dict[str, Any]:
        runtime = _StudioRuntime(
            default_scenario="blocking_obstacle",
            db_path=tmp_path / "ablation_mem.db",
            ablation_dir=tmp_path / "ablation_out",
        )
        await runtime.startup()
        try:
            runtime._sim_mode = "main_thread"
            return await runtime.run_ablation(
                AblationRunRequest(
                    trials=1,
                    train_timesteps=64,
                    scenarios=["blocking_obstacle"],
                )
            )
        finally:
            await runtime.shutdown()

    status = asyncio.run(_exercise())
    assert status["available"] is True
    assert status["summary"]["trials_per_scenario"] == 1
    assert "ablation_success_rate.png" in status["artifact_urls"].get("success_rate_png", "")


def test_studio_diagnosis_flattened_in_step_and_state(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    app = create_studio_app(
        port=8765,
        default_scenario="blocking_obstacle",
        db_path=tmp_path / "diag_mem.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    headers = _studio_headers(8765)
    expected_keys = {
        "failure_stage",
        "root_cause",
        "verifier_signal",
        "patch_id",
        "patch_type",
        "param_delta",
        "symbolic_prefix",
    }

    with TestClient(app) as client:
        r_cmd = client.post(
            "/api/command",
            headers=headers,
            json={
                "instruction": "Pick up red_cube and place it inside bin.",
                "arm": "arm1",
                "scenario": "blocking_obstacle",
                "max_steps": 6,
            },
        )
        assert r_cmd.status_code == 200
        cmd = r_cmd.json()
        diag_steps = [s for s in cmd["steps"] if s["diagnosis"] is not None]
        assert diag_steps, "Expected at least one diagnosed failure step in blocking_obstacle"
        step_diag = diag_steps[-1]["diagnosis"]
        assert "candidate_patch" not in step_diag
        assert set(step_diag.keys()) == expected_keys
        assert cmd["state"]["last_diagnosis"] == step_diag

        r_state = client.get("/api/state", headers={"Host": "127.0.0.1:8765"})
        assert r_state.status_code == 200
        assert r_state.json()["last_diagnosis"] == step_diag


def test_studio_retrieved_patches_emit_flat_memory_items(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    app = create_studio_app(
        port=8765,
        default_scenario="blocking_obstacle",
        db_path=tmp_path / "ret_mem.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    headers = _studio_headers(8765)
    expected_keys = {
        "episode_id",
        "scenario",
        "verifier_signal",
        "failed_skill_name",
        "root_cause",
        "patch_id",
        "patch_type",
        "param_delta",
        "symbolic_prefix",
        "uses",
        "success_rate_on_reuse",
        "updated_at",
    }

    with TestClient(app) as client:
        r1 = client.post(
            "/api/command",
            headers=headers,
            json={
                "instruction": "Pick up red_cube and place it inside bin.",
                "arm": "arm2",
                "scenario": "blocking_obstacle",
                "max_steps": 8,
            },
        )
        assert r1.status_code == 200
        assert r1.json()["task_success"] is True

        r2 = client.post(
            "/api/command",
            headers=headers,
            json={
                "instruction": "Pick up red_cube and place it inside bin.",
                "arm": "arm2",
                "scenario": "blocking_obstacle",
                "max_steps": 8,
                "reset_first": True,
            },
        )
        assert r2.status_code == 200
        cmd2 = r2.json()
        patches = cmd2["state"]["retrieved_patches"]
        assert len(patches) >= 1
        for item in patches:
            assert "recovery_patch" not in item
            assert set(item.keys()) == expected_keys
            assert isinstance(item["updated_at"], str)


def test_studio_step_record_includes_provider_meta_and_residual_applied(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.learning.residual_policy import train_residual_policy
    from robot_mem.studio.server import create_studio_app

    policy_dir = tmp_path / "policy"
    train_residual_policy(
        output_dir=policy_dir,
        algorithm="ppo",
        device="cpu",
        scenarios=["blocking_obstacle"],
        total_timesteps=32,
        seed=1000,
        train_seed_start=1000,
        root_dir=tmp_path,
    )

    app = create_studio_app(
        port=8765,
        default_scenario="blocking_obstacle",
        db_path=tmp_path / "step_meta_mem.db",
        ablation_dir=tmp_path / "ablation",
        policy_path=policy_dir,
        allow_testserver=True,
    )
    headers = _studio_headers(8765)

    with TestClient(app) as client:
        r2 = client.post(
            "/api/command",
            headers=headers,
            json={
                "instruction": "Pick up red_cube and place it inside bin.",
                "arm": "arm2",
                "scenario": "blocking_obstacle",
                "max_steps": 8,
            },
        )
        assert r2.status_code == 200
        steps2 = r2.json()["steps"]
        assert steps2
        for st in steps2:
            assert isinstance(st["provider_meta"], dict)
            assert st["provider_meta"].get("provider") == "mock"
            assert st["residual_applied"] is False

        r3 = client.post(
            "/api/command",
            headers=headers,
            json={
                "instruction": "Pick up red_cube and place it inside bin.",
                "arm": "arm3",
                "scenario": "blocking_obstacle",
                "max_steps": 8,
                "reset_first": True,
            },
        )
        assert r3.status_code == 200
        cmd3 = r3.json()
        assert cmd3["residual_policy_applied_steps"] >= 1
        assert any(st["residual_applied"] is True for st in cmd3["steps"])
        for st in cmd3["steps"]:
            assert isinstance(st["provider_meta"], dict)
            assert st["provider_meta"].get("provider") == "mock"


def test_studio_ws_live_allows_vite_5173_host_and_origin(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    app = create_studio_app(
        port=8765,
        default_scenario="clean",
        db_path=tmp_path / "ws_5173.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=False,
    )

    with TestClient(app) as client:
        for host, origin in (
            ("localhost:5173", "http://localhost:5173"),
            ("127.0.0.1:5173", "http://127.0.0.1:5173"),
        ):
            with client.websocket_connect(
                "/ws/live",
                headers={"Host": host, "Origin": origin},
            ) as ws:
                msg = ws.receive_json()
                assert msg["type"] == "state"
                assert msg["payload"]["scenario"] == "clean"


def test_plots_wrap_non_disc_labels_to_max_3_lines(tmp_path: Path) -> None:
    from robot_mem.eval.plots import _extract_groups, generate_ablation_plots

    def _arm(rate: float, steps: float) -> dict[str, Any]:
        return {
            "episodes": 3,
            "successes": int(round(rate * 3)),
            "success_rate": rate,
            "avg_steps": steps,
            "safety_violations": 0,
        }

    summary = {
        "benchmark_scope": "test scope",
        "scenarios": ["mid_reach_nudge", "swapped_layout", "multi_object_clutter"],
        "per_scenario": {
            "mid_reach_nudge": {
                "arm0": _arm(1.0, 3.0),
                "arm1": _arm(1.0, 3.0),
                "arm2": _arm(1.0, 3.0),
                "arm3": _arm(1.0, 3.0),
                "non_discriminating": True,
            },
            "swapped_layout": {
                "arm0": _arm(1.0, 2.0),
                "arm1": _arm(1.0, 2.0),
                "arm2": _arm(1.0, 2.0),
                "arm3": _arm(1.0, 2.0),
                "non_discriminating": True,
            },
            "multi_object_clutter": {
                "arm0": _arm(0.0, 8.0),
                "arm1": _arm(1.0, 4.0),
                "arm2": _arm(1.0, 3.0),
                "arm3": _arm(1.0, 3.0),
                "non_discriminating": False,
            },
        },
        "overall": {
            "arm0": _arm(0.67, 4.3),
            "arm1": _arm(1.0, 3.0),
            "arm2": _arm(1.0, 2.7),
            "arm3": _arm(1.0, 2.7),
        },
    }
    labels, _ = _extract_groups(summary)
    for lbl in labels:
        assert len(lbl.splitlines()) <= 3, f"Label exceeded 3 lines: {lbl!r}"
    assert labels[0].endswith("\n(non-disc)")
    out = generate_ablation_plots(summary, tmp_path / "plots", root_dir=tmp_path)
    assert Path(out["success_rate_png"]).is_file()


def test_studio_empty_post_rejects_non_json_content_type_415(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    app = create_studio_app(
        port=8765,
        default_scenario="clean",
        db_path=tmp_path / "empty_post.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=False,
    )

    with TestClient(app) as client:
        for path in ("/api/reset", "/api/memory/reset", "/api/ablation/run"):
            for bad_ct in ("text/plain", "application/x-www-form-urlencoded"):
                r = client.post(
                    path,
                    headers={
                        "Host": "127.0.0.1:8765",
                        "Origin": "http://127.0.0.1:8765",
                        "Content-Type": bad_ct,
                    },
                )
                assert r.status_code == 415, f"{path} with {bad_ct} returned {r.status_code}"

        # Empty POST without Content-Type still allowed on optional-body endpoints
        r_ok = client.post(
            "/api/reset",
            headers={"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"},
        )
        assert r_ok.status_code == 200


def test_studio_validation_error_scrubs_surrogate_and_nan_to_422(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    app = create_studio_app(
        port=8765,
        default_scenario="clean",
        db_path=tmp_path / "val_err.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=False,
    )
    headers = _studio_headers(8765)

    with TestClient(app, raise_server_exceptions=False) as client:
        for raw_body in (
            b'{"instruction": "pick red_cube", "max_steps": NaN}',
            b'{"\\ud800": 1}',
            b'{"instruction": "\\ud800", "max_steps": "bad"}',
        ):
            r = client.post("/api/command", headers=headers, content=raw_body)
            assert r.status_code == 422, f"Expected 422 for {raw_body!r}, got {r.status_code}: {r.text}"
            parsed = r.json()
            assert "detail" in parsed


def test_studio_rejects_duplicate_security_headers(tmp_path: Path) -> None:
    from robot_mem.studio.server import LocalhostSecurityMiddleware

    async def _ok_app(scope: dict[str, Any], receive: Any, send: Any) -> None:
        if scope["type"] == "websocket":
            await send({"type": "websocket.accept"})
            await send({"type": "websocket.close", "code": 1000})
            return
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"{}"})

    mw = LocalhostSecurityMiddleware(_ok_app, active_port=8765, allow_testserver=False)

    async def _call(scope_type: str, method: str, headers: list[tuple[bytes, bytes]]) -> int:
        events: list[dict[str, Any]] = []

        async def _recv() -> dict[str, Any]:
            return {"type": "http.request", "body": b"", "more_body": False}

        async def _send(msg: dict[str, Any]) -> None:
            events.append(msg)

        scope = {
            "type": scope_type,
            "method": method,
            "path": "/api/reset",
            "headers": headers,
        }
        await mw(scope, _recv, _send)
        for ev in events:
            if ev["type"] == "http.response.start":
                return int(ev["status"])
            if ev["type"] == "websocket.close":
                return int(ev["code"])
        raise AssertionError(f"Unexpected events: {events}")

    # Duplicate Host -> 421 HTTP / 1008 WS
    assert (
        asyncio.run(
            _call(
                "http",
                "GET",
                [(b"host", b"127.0.0.1:8765"), (b"host", b"127.0.0.1:8765")],
            )
        )
        == 421
    )
    assert (
        asyncio.run(
            _call(
                "websocket",
                "GET",
                [
                    (b"host", b"127.0.0.1:8765"),
                    (b"host", b"127.0.0.1:8765"),
                    (b"origin", b"http://127.0.0.1:8765"),
                ],
            )
        )
        == 1008
    )

    # Duplicate Origin -> 403 POST / 1008 WS
    assert (
        asyncio.run(
            _call(
                "http",
                "POST",
                [
                    (b"host", b"127.0.0.1:8765"),
                    (b"origin", b"http://127.0.0.1:8765"),
                    (b"origin", b"http://127.0.0.1:8765"),
                ],
            )
        )
        == 403
    )
    assert (
        asyncio.run(
            _call(
                "websocket",
                "GET",
                [
                    (b"host", b"127.0.0.1:8765"),
                    (b"origin", b"http://127.0.0.1:8765"),
                    (b"origin", b"http://127.0.0.1:8765"),
                ],
            )
        )
        == 1008
    )

    # Duplicate Referer -> 403 (even with single valid Origin)
    assert (
        asyncio.run(
            _call(
                "http",
                "POST",
                [
                    (b"host", b"127.0.0.1:8765"),
                    (b"origin", b"http://127.0.0.1:8765"),
                    (b"referer", b"http://127.0.0.1:8765/"),
                    (b"referer", b"http://127.0.0.1:8765/other"),
                ],
            )
        )
        == 403
    )

    # Duplicate Sec-Fetch-Site -> 403
    assert (
        asyncio.run(
            _call(
                "http",
                "POST",
                [
                    (b"host", b"127.0.0.1:8765"),
                    (b"origin", b"http://127.0.0.1:8765"),
                    (b"sec-fetch-site", b"same-origin"),
                    (b"sec-fetch-site", b"same-origin"),
                ],
            )
        )
        == 403
    )

    # Duplicate Content-Type -> 415
    assert (
        asyncio.run(
            _call(
                "http",
                "POST",
                [
                    (b"host", b"127.0.0.1:8765"),
                    (b"origin", b"http://127.0.0.1:8765"),
                    (b"content-type", b"application/json"),
                    (b"content-type", b"application/json"),
                ],
            )
        )
        == 415
    )
