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
