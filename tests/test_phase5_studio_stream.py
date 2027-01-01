"""Phase 5B tests: HD 640x480 live WS streaming, persistent tabletop state,
stacking NL goal parsing, and chained multi-step missions in Mission Control Studio.
"""

from __future__ import annotations

import base64
import io
import threading
import time
from pathlib import Path
from typing import Any

import pytest
from PIL import Image
from pydantic import ValidationError


def _studio_headers(port: int = 8765) -> dict[str, str]:
    return {
        "Host": f"127.0.0.1:{port}",
        "Origin": f"http://127.0.0.1:{port}",
        "Content-Type": "application/json",
    }


def _decode_jpeg_size(raw: bytes) -> tuple[int, int]:
    assert raw[:2] == b"\xff\xd8", "Payload is not a JPEG (missing SOI marker)"
    with Image.open(io.BytesIO(raw)) as img:
        assert img.format == "JPEG"
        return img.size


# ---------------------------------------------------------------------------
# NL Goal & Multi-Step Mission Parsing
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("instruction", "expected"),
    [
        ("stack blue on red", ("blue_cube", "red_cube")),
        ("stack blue cube on red cube", ("blue_cube", "red_cube")),
        ("put green on blue", ("green_cube", "blue_cube")),
        ("Place the green block on top of the blue cube", ("green_cube", "blue_cube")),
        ("Move red_cube onto blue_cube", ("red_cube", "blue_cube")),
        ("Pick up blue_cube and place it in sort_zone", ("blue_cube", "sort_zone")),
        ("Put red cube into the bin", ("red_cube", "bin")),
        ("put red on red", ("red_cube", None)),
        ("Do something generic", (None, None)),
        ("", (None, None)),
    ],
)
def test_parse_nl_goal_stacking_and_single_zone(
    instruction: str, expected: tuple[str | None, str | None]
) -> None:
    from robot_mem.planner.providers import parse_nl_goal

    assert parse_nl_goal(instruction) == expected


@pytest.mark.parametrize(
    ("instruction", "expected"),
    [
        (
            "build a 3-cube tower",
            [("red_cube", "bin"), ("blue_cube", "red_cube"), ("green_cube", "blue_cube")],
        ),
        (
            "Build a 3-cube tower: clear obstacle, stack blue on red and green on blue",
            [("red_cube", "bin"), ("blue_cube", "red_cube"), ("green_cube", "blue_cube")],
        ),
        (
            "stack all cubes",
            [("red_cube", "bin"), ("blue_cube", "red_cube"), ("green_cube", "blue_cube")],
        ),
        (
            "Sort all cubes into bin and sort_zone",
            [("red_cube", "bin"), ("blue_cube", "sort_zone"), ("green_cube", "bin")],
        ),
        (
            "sort the cubes",
            [("red_cube", "bin"), ("blue_cube", "sort_zone"), ("green_cube", "bin")],
        ),
        ("stack blue on red", None),
        ("Pick up red_cube and place it inside bin.", None),
    ],
)
def test_parse_multi_step_mission(
    instruction: str, expected: list[tuple[str, str]] | None
) -> None:
    from robot_mem.planner.providers import parse_multi_step_mission

    assert parse_multi_step_mission(instruction) == expected


def test_command_request_reset_first_and_extra_forbid() -> None:
    from robot_mem.studio.server import CommandRequest

    req = CommandRequest(instruction="pick red cube")
    assert req.reset_first is False

    req_reset = CommandRequest(instruction="pick red cube", reset_first=True)
    assert req_reset.reset_first is True

    with pytest.raises(ValidationError):
        CommandRequest(instruction="pick red cube", unknown_field=123)  # type: ignore[call-arg]


# ---------------------------------------------------------------------------
# HD 640x480 Streaming, Persistent Tabletop & Chained Missions
# ---------------------------------------------------------------------------


def test_studio_frame_jpeg_is_hd_640x480(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    app = create_studio_app(
        port=8765,
        default_scenario="multi_object_clutter",
        db_path=tmp_path / "hd_frame.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    with TestClient(app) as client:
        r = client.get("/api/frame.jpg?camera=agentview", headers={"Host": "127.0.0.1:8765"})
        assert r.status_code == 200
        assert r.headers["content-type"].startswith("image/jpeg")
        assert _decode_jpeg_size(r.content) == (640, 480)


def test_ws_live_streams_intermediate_hd_frames_during_command(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    app = create_studio_app(
        port=8765,
        default_scenario="multi_object_clutter",
        db_path=tmp_path / "stream.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    headers = _studio_headers(8765)
    post_result: dict[str, Any] = {}
    post_error: list[BaseException] = []

    with TestClient(app) as client:
        with client.websocket_connect(
            "/ws/live",
            headers={"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"},
        ) as ws:
            init_msg = ws.receive_json()
            assert init_msg["type"] == "state"

            def _send_command() -> None:
                try:
                    r = client.post(
                        "/api/command",
                        headers=headers,
                        json={
                            "instruction": "Pick up blue_cube and place it in sort_zone",
                            "arm": "arm2",
                            "scenario": "multi_object_clutter",
                            "max_steps": 6,
                        },
                    )
                    post_result["status"] = r.status_code
                    post_result["json"] = r.json()
                    if r.status_code != 200:
                        ws.close()
                except BaseException as exc:  # pragma: no cover
                    post_error.append(exc)
                    try:
                        ws.close()
                    except Exception:
                        pass

            worker = threading.Thread(target=_send_command, daemon=True)
            worker.start()

            frames_before_done: list[dict[str, Any]] = []
            seen_done = False
            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                if msg["type"] == "frame":
                    frames_before_done.append(msg["payload"])
                elif msg["type"] == "done":
                    seen_done = True
                    break

            worker.join(timeout=30.0)
            assert not worker.is_alive(), "POST /api/command thread did not exit"
            assert not post_error, f"POST /api/command raised: {post_error!r}"
            assert post_result["status"] == 200
            assert post_result["json"]["task_success"] is True
            assert seen_done is True
            assert len(frames_before_done) >= 5, (
                f"Expected >= 5 live frame events before done, got {len(frames_before_done)}"
            )
            sample_b64 = frames_before_done[0]["frame_b64"]
            assert _decode_jpeg_size(base64.b64decode(sample_b64)) == (640, 480)


def test_persistent_tabletop_across_consecutive_commands(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    app = create_studio_app(
        port=8765,
        default_scenario="multi_object_clutter",
        db_path=tmp_path / "persist.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    headers = _studio_headers(8765)

    with TestClient(app) as client:
        r1 = client.post(
            "/api/command",
            headers=headers,
            json={
                "instruction": "Pick up blue_cube and place it in sort_zone",
                "arm": "arm2",
                "scenario": "multi_object_clutter",
                "max_steps": 6,
            },
        )
        assert r1.status_code == 200
        cmd1 = r1.json()
        assert cmd1["task_success"] is True
        assert cmd1["safety_violations"] == 0

        r2 = client.post(
            "/api/command",
            headers=headers,
            json={
                "instruction": "Pick up green_cube and place it in bin",
                "arm": "arm2",
                "scenario": "multi_object_clutter",
                "max_steps": 6,
            },
        )
        assert r2.status_code == 200
        cmd2 = r2.json()
        assert cmd2["task_success"] is True
        assert cmd2["safety_violations"] == 0

        objs = cmd2["state"]["scene_state"]["objects"]
        blue_pos = objs["blue_cube"]["pos_xyz"]
        sort_pos = objs["sort_zone"]["pos_xyz"]
        green_pos = objs["green_cube"]["pos_xyz"]
        bin_pos = objs["bin"]["pos_xyz"]

        assert abs(blue_pos[0] - sort_pos[0]) < 0.08
        assert abs(blue_pos[1] - sort_pos[1]) < 0.08
        assert abs(green_pos[0] - bin_pos[0]) < 0.08
        assert abs(green_pos[1] - bin_pos[1]) < 0.08


def test_chained_three_cube_tower_command_end_to_end(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    app = create_studio_app(
        port=8765,
        default_scenario="blocking_obstacle",
        db_path=tmp_path / "tower.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    headers = _studio_headers(8765)

    with TestClient(app) as client:
        r = client.post(
            "/api/command",
            headers=headers,
            json={
                "instruction": "Build a 3-cube tower",
                "arm": "arm2",
                "max_steps": 8,
            },
        )
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["scenario"] == "multi_object_clutter"
        assert data["task_success"] is True
        assert data["safety_violations"] == 0

        objs = data["state"]["scene_state"]["objects"]
        z_red = objs["red_cube"]["pos_xyz"][2]
        z_blue = objs["blue_cube"]["pos_xyz"][2]
        z_green = objs["green_cube"]["pos_xyz"][2]
        assert z_green > z_blue > z_red, (
            f"Expected z_green > z_blue > z_red, got {z_red:.4f}, {z_blue:.4f}, {z_green:.4f}"
        )


def test_chained_sort_all_cubes_command_end_to_end(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    app = create_studio_app(
        port=8765,
        default_scenario="blocking_obstacle",
        db_path=tmp_path / "sort_all.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    headers = _studio_headers(8765)

    with TestClient(app) as client:
        r = client.post(
            "/api/command",
            headers=headers,
            json={
                "instruction": "Sort all cubes into bin and sort_zone",
                "arm": "arm2",
                "max_steps": 8,
            },
        )
        assert r.status_code == 200, r.text
        data = r.json()
        assert data["scenario"] == "multi_object_clutter"
        assert data["task_success"] is True
        assert data["safety_violations"] == 0

        objs = data["state"]["scene_state"]["objects"]
        bin_pos = objs["bin"]["pos_xyz"]
        sort_pos = objs["sort_zone"]["pos_xyz"]
        for name in ("red_cube", "green_cube"):
            pos = objs[name]["pos_xyz"]
            assert abs(pos[0] - bin_pos[0]) < 0.08
            assert abs(pos[1] - bin_pos[1]) < 0.08
        blue_pos = objs["blue_cube"]["pos_xyz"]
        assert abs(blue_pos[0] - sort_pos[0]) < 0.08
        assert abs(blue_pos[1] - sort_pos[1]) < 0.08


# ---------------------------------------------------------------------------
# Phase 5B Round-2 Regression Tests (Rami + Ultron)
# ---------------------------------------------------------------------------


def test_post_tower_reset_and_camera_switch_return_200(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    app = create_studio_app(
        port=8765,
        default_scenario="blocking_obstacle",
        db_path=tmp_path / "post_tower_reset.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    headers = _studio_headers(8765)

    with TestClient(app) as client:
        r_tower = client.post(
            "/api/command",
            headers=headers,
            json={"instruction": "Build a 3-cube tower", "arm": "arm2", "max_steps": 8},
        )
        assert r_tower.status_code == 200
        assert r_tower.json()["destination"] == "blue_cube"

        # Empty reset {} must fall back cleanly from cube destination to 'bin'
        r_reset_empty = client.post("/api/reset", headers=headers, json={})
        assert r_reset_empty.status_code == 200, r_reset_empty.text
        assert r_reset_empty.json()["destination"] == "bin"

        # Switching camera after tower must also succeed
        r_tower2 = client.post(
            "/api/command",
            headers=headers,
            json={"instruction": "Build a 3-cube tower", "arm": "arm2", "max_steps": 8},
        )
        assert r_tower2.status_code == 200
        assert r_tower2.json()["destination"] == "blue_cube"

        r_cam = client.post("/api/reset", headers=headers, json={"camera": "frontview"})
        assert r_cam.status_code == 200, r_cam.text
        assert r_cam.json()["camera"] == "frontview"
        assert r_cam.json()["destination"] == "bin"

        # Explicit invalid cube destination on /api/reset is still rejected with 400
        r_bad = client.post("/api/reset", headers=headers, json={"destination": "blue_cube"})
        assert r_bad.status_code == 400


def test_sort_all_then_tower_without_reset_has_no_safety_rejection_loop(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    app = create_studio_app(
        port=8765,
        default_scenario="multi_object_clutter",
        db_path=tmp_path / "sort_then_tower.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    headers = _studio_headers(8765)

    with TestClient(app) as client:
        r_sort = client.post(
            "/api/command",
            headers=headers,
            json={
                "instruction": "Sort all cubes into bin and sort_zone",
                "arm": "arm2",
                "max_steps": 8,
                "reset_first": True,
            },
        )
        assert r_sort.status_code == 200
        assert r_sort.json()["task_success"] is True

        r_tower = client.post(
            "/api/command",
            headers=headers,
            json={
                "instruction": "Build a 3-cube tower",
                "arm": "arm2",
                "max_steps": 8,
                "reset_first": False,
            },
        )
        assert r_tower.status_code == 200, r_tower.text
        data = r_tower.json()
        rejected_steps = [s for s in data["steps"] if s["status"] == "REJECTED_BY_SAFETY"]
        assert len(rejected_steps) == 0, f"Unexpected safety-rejected steps: {rejected_steps}"
        assert data["safety_violations"] == 0


def test_whitespace_instruction_returns_422_without_mutating_trial(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    app = create_studio_app(
        port=8765,
        default_scenario="clean",
        db_path=tmp_path / "ws_inst.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    headers = _studio_headers(8765)

    with TestClient(app) as client:
        st_before = client.get("/api/state", headers={"Host": "127.0.0.1:8765"}).json()
        r_ws = client.post("/api/command", headers=headers, json={"instruction": "   \t\n  "})
        assert r_ws.status_code == 422, r_ws.text
        st_after = client.get("/api/state", headers={"Host": "127.0.0.1:8765"}).json()
        assert st_after["trial"] == st_before["trial"]
        assert st_after["steps"] == st_before["steps"]


def test_multistep_rejects_invalid_explicit_target_or_destination(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    app = create_studio_app(
        port=8765,
        default_scenario="multi_object_clutter",
        db_path=tmp_path / "ms_invalid.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    headers = _studio_headers(8765)

    with TestClient(app) as client:
        for payload in (
            {"instruction": "Build a 3-cube tower", "target_object": "obstacle"},
            {"instruction": "Build a 3-cube tower", "destination": "bogus"},
            {
                "instruction": "Build a 3-cube tower",
                "target_object": "red_cube",
                "destination": "red_cube",
            },
        ):
            r = client.post("/api/command", headers=headers, json=payload)
            assert r.status_code == 400, f"Expected 400 for {payload}, got {r.status_code}"


@pytest.mark.parametrize(
    "instruction",
    [
        "Do not build a tower, pick blue_cube and put in sort_zone",
        "Don't stack all cubes",
        "avoid the tower",
        "Skip building a tower today",
    ],
)
def test_negated_tower_does_not_trigger_multistep(instruction: str) -> None:
    from robot_mem.planner.providers import parse_multi_step_mission, parse_nl_goal

    assert parse_multi_step_mission(instruction) is None
    if "blue_cube" in instruction:
        assert parse_nl_goal(instruction) == ("blue_cube", "sort_zone")


def test_affirmative_tower_after_comma_still_matches() -> None:
    from robot_mem.planner.providers import parse_multi_step_mission

    assert parse_multi_step_mission("Don't rush, build a tower") == [
        ("red_cube", "bin"),
        ("blue_cube", "red_cube"),
        ("green_cube", "blue_cube"),
    ]


def test_frame_jpg_sets_x_studio_camera_header(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    app = create_studio_app(
        port=8765,
        default_scenario="clean",
        db_path=tmp_path / "cam_hdr.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )

    with TestClient(app) as client:
        r = client.get("/api/frame.jpg?camera=frontview", headers={"Host": "127.0.0.1:8765"})
        assert r.status_code == 200
        assert r.headers.get("x-studio-camera") == "frontview"
        assert _decode_jpeg_size(r.content) == (640, 480)


def test_failed_startup_cleans_up_spawn_worker(tmp_path: Path) -> None:
    import multiprocessing as mp

    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    before_pids = {p.pid for p in mp.active_children()}
    app = create_studio_app(
        port=8765,
        default_scenario="clean",
        db_path=tmp_path / "bad_startup.db",
        ablation_dir=tmp_path / "ablation",
        policy_path=tmp_path / "nonexistent_policy_dir",
        allow_testserver=True,
    )

    with pytest.raises(Exception):
        with TestClient(app):
            pass

    time.sleep(0.3)
    after_alive = [p for p in mp.active_children() if p.pid not in before_pids and p.is_alive()]
    assert not after_alive, f"Orphaned worker processes after failed startup: {after_alive}"


def test_safety_rejected_applied_patch_is_retired_without_looping() -> None:
    from robot_mem.contracts import GoalSpec, ObjectState, RobotState, SceneState
    from robot_mem.memory.schema import RecoveryPatch, RetrievedPatch
    from robot_mem.studio.server import _is_patch_applicable

    obs_clear = ObjectState(
        name="obstacle",
        pos_xyz=(-0.28, -0.13, 0.84),
        quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        bbox_xyz=(0.068, 0.108, 0.08),
        in_gripper=False,
        contact_with=["table"],
        movable=True,
    )
    red = ObjectState(
        name="red_cube",
        pos_xyz=(0.014, -0.13, 0.822),
        quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        bbox_xyz=(0.044, 0.044, 0.044),
        in_gripper=False,
        contact_with=["table"],
        movable=True,
    )
    bin_obj = ObjectState(
        name="bin",
        pos_xyz=(0.12, 0.18, 0.804),
        quat_xyzw=(0.0, 0.0, 0.0, 1.0),
        bbox_xyz=(0.18, 0.18, 0.008),
        in_gripper=False,
        contact_with=["table"],
        movable=False,
    )
    state = SceneState(
        scene_id="s",
        seed=0,
        step=0,
        sim_steps=0,
        objects={"obstacle": obs_clear, "red_cube": red, "bin": bin_obj},
        robot=RobotState(
            ee_xyz=(0.0, 0.0, 1.0),
            ee_quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            gripper_width=0.08,
            holding=None,
            ee_force_norm=0.0,
        ),
        goal=GoalSpec(
            instruction="Pick red_cube",
            target_object="red_cube",
            destination="bin",
            destination_xyz=(0.12, 0.18, 0.804),
            success=False,
        ),
    )
    patch = RetrievedPatch(
        episode_id="ep_push",
        scenario="multi_object_clutter",
        verifier_signal="blocked_by_obstacle",
        failed_skill_name="grasp",
        root_cause="obstacle blocking",
        recovery_patch=RecoveryPatch(
            patch_id="p_push",
            patch_type="symbolic_prefix",
            root_cause="obstacle blocking",
            symbolic_prefix=[
                {"skill": "push_aside", "target": "obstacle", "dx": -0.18, "dy": 0.0}
            ],
            param_delta={},
        ),
        uses=1,
        success_rate_on_reuse=1.0,
        vec_sim=1.0,
        object_overlap=1.0,
        score=1.0,
    )
    bounds = {"x": [-0.30, 0.30], "y": [-0.35, 0.35], "z": [0.80, 1.30]}
    assert (
        _is_patch_applicable(
            patch, state, target_object="red_cube", stage_index=0, workspace_bounds=bounds
        )
        is False
    )
    assert (
        _is_patch_applicable(
            patch, state, target_object="red_cube", stage_index=1, workspace_bounds=bounds
        )
        is False
    )
    obs_blocking = obs_clear.model_copy(update={"pos_xyz": (0.014, -0.13, 0.84)})
    blocking_state = state.model_copy(
        update={"objects": {"obstacle": obs_blocking, "red_cube": red, "bin": bin_obj}}
    )
    assert (
        _is_patch_applicable(
            patch,
            blocking_state,
            target_object="red_cube",
            stage_index=0,
            workspace_bounds=bounds,
        )
        is True
    )

