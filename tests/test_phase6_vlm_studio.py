"""Phase 6A tests: live brain provider selector, secret redaction, wrist-cam PiP
streaming, and post-stacking single-step destination fallback in Mission Control Studio.
"""

from __future__ import annotations

import base64
import io
import json
import threading
import time
from pathlib import Path
from typing import Any

import httpx
import numpy as np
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
# 1. Provider Discovery, Schema & Zero Secret Leakage
# ---------------------------------------------------------------------------


def test_request_models_accept_provider_and_pip_wrist_with_extra_forbid() -> None:
    from robot_mem.studio.server import CommandRequest, ResetRequest

    reset = ResetRequest(provider="gemini", pip_wrist=False)
    assert reset.provider == "gemini"
    assert reset.pip_wrist is False

    cmd = CommandRequest(instruction="pick red cube", provider="groq", pip_wrist=True)
    assert cmd.provider == "groq"
    assert cmd.pip_wrist is True

    with pytest.raises(ValidationError):
        ResetRequest(provider="openai")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        CommandRequest(instruction="pick red cube", provider="openai")  # type: ignore[arg-type]

    with pytest.raises(ValidationError):
        ResetRequest(provider="mock", unknown_key=1)  # type: ignore[call-arg]

    with pytest.raises(ValidationError):
        CommandRequest(instruction="pick red cube", unknown_key=1)  # type: ignore[call-arg]


def test_health_and_state_include_providers_without_secret_leak(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    app = create_studio_app(
        port=8765,
        default_scenario="clean",
        db_path=tmp_path / "providers.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )

    with TestClient(app) as client:
        r_health = client.get("/api/health", headers={"Host": "127.0.0.1:8765"})
        assert r_health.status_code == 200
        health = r_health.json()
        assert health["provider"] == "mock"
        assert health["available_providers"]["mock"] is True
        assert health["available_providers"]["gemini"] is False
        assert health["available_providers"]["groq"] is False
        assert isinstance(health["available_providers"]["mlx_vlm"], bool)

        r_state = client.get("/api/state", headers={"Host": "127.0.0.1:8765"})
        assert r_state.status_code == 200
        state = r_state.json()
        assert state["provider"] == "mock"
        assert state["available_providers"] == health["available_providers"]
        assert state["pip_wrist"] is True

        # Inject a dummy secret after startup and verify live detection with zero leakage
        fake_secret = "AIzaFakeTestSecret1234567890"
        monkeypatch.setenv("GEMINI_API_KEY", fake_secret)

        r_health2 = client.get("/api/health", headers={"Host": "127.0.0.1:8765"})
        assert r_health2.status_code == 200
        assert r_health2.json()["available_providers"]["gemini"] is True
        assert fake_secret not in r_health2.text
        assert "AIza" not in r_health2.text
        assert "1234567890" not in r_health2.text

        r_state2 = client.get("/api/state", headers={"Host": "127.0.0.1:8765"})
        assert r_state2.status_code == 200
        assert r_state2.json()["available_providers"]["gemini"] is True
        assert fake_secret not in r_state2.text
        assert "AIza" not in r_state2.text
        assert "1234567890" not in r_state2.text


def test_unconfigured_live_provider_returns_400_without_mutating_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GROQ_API_KEY", raising=False)

    app = create_studio_app(
        port=8765,
        default_scenario="clean",
        db_path=tmp_path / "unconf.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    headers = _studio_headers(8765)

    with TestClient(app) as client:
        r_reset_g = client.post("/api/reset", headers=headers, json={"provider": "gemini"})
        assert r_reset_g.status_code == 400
        assert "gemini" in r_reset_g.json()["detail"].lower()
        assert "GEMINI_API_KEY" in r_reset_g.json()["detail"]

        r_cmd_g = client.post(
            "/api/command",
            headers=headers,
            json={
                "instruction": "Pick up red_cube and place it inside bin.",
                "provider": "gemini",
            },
        )
        assert r_cmd_g.status_code == 400
        assert "gemini" in r_cmd_g.json()["detail"].lower()
        assert "GEMINI_API_KEY" in r_cmd_g.json()["detail"]

        r_cmd_q = client.post(
            "/api/command",
            headers=headers,
            json={
                "instruction": "Pick up red_cube and place it inside bin.",
                "provider": "groq",
            },
        )
        assert r_cmd_q.status_code == 400
        assert "GROQ_API_KEY" in r_cmd_q.json()["detail"]

        state = client.get("/api/state", headers={"Host": "127.0.0.1:8765"}).json()
        assert state["provider"] == "mock"
        assert state["trial"] == 0
        assert state["steps"] == []


# ---------------------------------------------------------------------------
# 2. Monkeypatched Live Gemini VLM Execution & Secret Redaction
# ---------------------------------------------------------------------------


def test_monkeypatched_gemini_provider_executes_with_real_agentview_rgb(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio import server as server_mod

    fake_key = "AIzaFakeTestSecret1234567890"
    monkeypatch.setenv("GEMINI_API_KEY", fake_key)

    recorded_images: list[np.ndarray | None] = []
    recorded_goals: list[dict[str, Any]] = []

    class _FakeGeminiProvider:
        name = "gemini"
        model = "gemini-3.5-flash-lite"

        async def generate_json(
            self,
            system_prompt: str,
            user_payload: str,
            image_rgb: np.ndarray | None = None,
        ) -> tuple[str, dict[str, Any]]:
            del system_prompt
            recorded_images.append(None if image_rgb is None else image_rgb.copy())
            payload = json.loads(user_payload)
            sg = payload["scene_graph"]
            recorded_goals.append(dict(sg["goal"]))
            holding = sg["robot"].get("holding")
            if holding is None:
                call: dict[str, Any] = {
                    "skill": "grasp",
                    "target": sg["goal"]["target_object"],
                    "approach": "top_down",
                    "z_offset": 0.0,
                    "approach_pitch_deg": 0.0,
                    "speed_scale": 0.5,
                }
            else:
                call = {
                    "skill": "place",
                    "destination": sg["goal"]["destination"],
                    "release_height": 0.04,
                    "speed_scale": 0.5,
                }
            meta = {
                "provider": self.name,
                "model": self.model,
                "latency_ms": 12.5,
                "tokens": {"prompt": 100, "completion": 25, "total": 125},
            }
            return json.dumps(call), meta

    monkeypatch.setattr(server_mod, "GeminiProvider", _FakeGeminiProvider)

    app = server_mod.create_studio_app(
        port=8765,
        default_scenario="clean",
        db_path=tmp_path / "gemini_ok.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    headers = _studio_headers(8765)

    with TestClient(app) as client:
        # Switch main viewport to frontview to verify live VLM still receives agentview RGB
        r_cam = client.post("/api/reset", headers=headers, json={"camera": "frontview"})
        assert r_cam.status_code == 200

        r_cmd = client.post(
            "/api/command",
            headers=headers,
            json={
                "instruction": "Pick up red_cube and place it inside bin.",
                "provider": "gemini",
                "arm": "arm0",
                "max_steps": 4,
            },
        )
        assert r_cmd.status_code == 200, r_cmd.text
        assert fake_key not in r_cmd.text
        data = r_cmd.json()
        assert data["task_success"] is True
        assert data["safety_violations"] == 0
        assert data["state"]["provider"] == "gemini"
        assert data["steps"][0]["provider_meta"]["provider"] == "gemini"
        assert len(recorded_images) >= 2
        for img in recorded_images:
            assert isinstance(img, np.ndarray)
            assert img.shape == (480, 640, 3)
            assert img.dtype == np.uint8
            assert float(img.std()) > 1.0
        assert recorded_goals[0]["target_object"] == "red_cube"
        assert recorded_goals[0]["destination"] == "bin"


def test_provider_auth_error_is_redacted_in_http_and_ws_and_restores_state(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.planner.providers import ProviderAuthError
    from robot_mem.studio import server as server_mod

    leaked_secret = "AIzaSecret9999999999"
    monkeypatch.setenv("GEMINI_API_KEY", leaked_secret)

    class _AuthFailingGemini:
        name = "gemini"
        model = "gemini-3.5-flash-lite"

        async def generate_json(
            self,
            system_prompt: str,
            user_payload: str,
            image_rgb: np.ndarray | None = None,
        ) -> tuple[str, dict[str, Any]]:
            del system_prompt, user_payload, image_rgb
            # Place key near offset 290 to verify redaction happens before length slicing
            prefix = "x" * 290
            raise ProviderAuthError(
                f"{prefix} bad key {leaked_secret}",
                provider="gemini",
                status_code=400,
            )

    monkeypatch.setattr(server_mod, "GeminiProvider", _AuthFailingGemini)

    app = server_mod.create_studio_app(
        port=8765,
        default_scenario="clean",
        db_path=tmp_path / "auth_fail.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    headers = _studio_headers(8765)

    with TestClient(app) as client:
        with client.websocket_connect(
            "/ws/live",
            headers={"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"},
        ) as ws:
            assert ws.receive_json()["type"] == "state"

            r_cmd = client.post(
                "/api/command",
                headers=headers,
                json={
                    "instruction": "Pick up red_cube and place it inside bin.",
                    "provider": "gemini",
                },
            )
            assert r_cmd.status_code == 400
            assert leaked_secret not in r_cmd.text
            assert "AIzaSecret" not in r_cmd.text
            assert "9999999999" not in r_cmd.text

            ws_err_msg: dict[str, Any] | None = None
            for _ in range(5):
                msg = ws.receive_json()
                if msg["type"] == "error":
                    ws_err_msg = msg
                    break
            assert ws_err_msg is not None
            err_text = json.dumps(ws_err_msg)
            assert leaked_secret not in err_text
            assert "AIzaSecret" not in err_text

        state = client.get("/api/state", headers={"Host": "127.0.0.1:8765"}).json()
        assert state["running"] is False
        assert state["provider"] == "mock"
        assert state["trial"] == 0


def test_provider_unavailable_returns_503_redacted_and_real_httpx_auth_shape(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.planner.providers import (
        GeminiProvider as RealGeminiProvider,
        ProviderConfigError,
        ProviderUnavailableError,
    )
    from robot_mem.studio import server as server_mod

    custom_env_key = "custom_opaque_env_key_XYZ123"
    monkeypatch.setenv("GEMINI_API_KEY", custom_env_key)

    class _UnavailableGemini:
        name = "gemini"
        model = "gemini-3.5-flash-lite"

        async def generate_json(
            self,
            system_prompt: str,
            user_payload: str,
            image_rgb: np.ndarray | None = None,
        ) -> tuple[str, dict[str, Any]]:
            del system_prompt, user_payload, image_rgb
            raise ProviderUnavailableError(
                f"upstream 429 echoed {custom_env_key}",
                provider="gemini",
                status_code=429,
                retryable=True,
            )

    monkeypatch.setattr(server_mod, "GeminiProvider", _UnavailableGemini)

    app = server_mod.create_studio_app(
        port=8765,
        default_scenario="clean",
        db_path=tmp_path / "unavail.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    headers = _studio_headers(8765)

    with TestClient(app) as client:
        r_503 = client.post(
            "/api/command",
            headers=headers,
            json={"instruction": "Pick up red_cube and place it inside bin.", "provider": "gemini"},
        )
        assert r_503.status_code == 503
        assert custom_env_key not in r_503.text
        assert "[REDACTED]" in r_503.text
        assert client.get("/api/state", headers={"Host": "127.0.0.1:8765"}).json()["running"] is False

        class _ConfigErrGemini:
            name = "gemini"
            model = "gemini-3.5-flash-lite"

            async def generate_json(self, *args: Any, **kwargs: Any) -> tuple[str, dict[str, Any]]:
                raise ProviderConfigError(
                    f"bad model with {custom_env_key}",
                    provider="gemini",
                    status_code=400,
                )

        monkeypatch.setattr(server_mod, "GeminiProvider", _ConfigErrGemini)
        r_400 = client.post(
            "/api/command",
            headers=headers,
            json={"instruction": "Pick up red_cube and place it inside bin.", "provider": "gemini"},
        )
        assert r_400.status_code == 400
        assert custom_env_key not in r_400.text

        # Real GeminiProvider with mocked httpx transport returning Google's 400 API_KEY_INVALID shape
        real_key = "AIzaRealShapeLeak8888"
        monkeypatch.setenv("GEMINI_API_KEY", real_key)

        def _handler(request: httpx.Request) -> httpx.Response:
            assert request.headers.get("x-goog-api-key") == real_key
            return httpx.Response(
                400,
                json={
                    "error": {
                        "code": 400,
                        "message": f"API key not valid: {real_key}",
                        "details": [{"reason": "API_KEY_INVALID"}],
                    }
                },
            )

        mock_transport = httpx.MockTransport(_handler)
        monkeypatch.setattr(
            server_mod,
            "GeminiProvider",
            lambda: RealGeminiProvider(transport=mock_transport, max_retries=0),
        )
        r_real = client.post(
            "/api/command",
            headers=headers,
            json={"instruction": "Pick up red_cube and place it inside bin.", "provider": "gemini"},
        )
        assert r_real.status_code == 400
        assert real_key not in r_real.text
        assert "AIzaRealShapeLeak" not in r_real.text


# ---------------------------------------------------------------------------
# 3. Live Wrist-Cam Picture-in-Picture (160x120 JPEG)
# ---------------------------------------------------------------------------


def test_pip_wrist_streams_160x120_jpeg_in_state_and_ws_frames(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    app = create_studio_app(
        port=8765,
        default_scenario="multi_object_clutter",
        db_path=tmp_path / "pip_on.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    headers = _studio_headers(8765)
    post_result: dict[str, Any] = {}
    post_error: list[BaseException] = []

    with TestClient(app) as client:
        st = client.get("/api/state", headers={"Host": "127.0.0.1:8765"}).json()
        assert st["pip_wrist"] is True
        assert _decode_jpeg_size(base64.b64decode(st["frame_b64"])) == (640, 480)
        assert isinstance(st["wrist_frame_b64"], str)
        assert _decode_jpeg_size(base64.b64decode(st["wrist_frame_b64"])) == (160, 120)

        # Direct JPEG endpoint for robot0_eye_in_hand still returns HD frame
        r_wrist_jpg = client.get(
            "/api/frame.jpg?camera=robot0_eye_in_hand",
            headers={"Host": "127.0.0.1:8765"},
        )
        assert r_wrist_jpg.status_code == 200
        assert r_wrist_jpg.headers.get("x-studio-camera") == "robot0_eye_in_hand"
        assert _decode_jpeg_size(r_wrist_jpg.content) == (640, 480)

        with client.websocket_connect(
            "/ws/live",
            headers={"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"},
        ) as ws:
            init_msg = ws.receive_json()
            assert init_msg["type"] == "state"
            assert _decode_jpeg_size(base64.b64decode(init_msg["payload"]["wrist_frame_b64"])) == (
                160,
                120,
            )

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

            frames: list[dict[str, Any]] = []
            seen_done = False
            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                if msg["type"] == "frame":
                    frames.append(msg["payload"])
                elif msg["type"] == "done":
                    seen_done = True
                    break

            worker.join(timeout=30.0)
            assert not worker.is_alive()
            assert not post_error, repr(post_error)
            assert post_result["status"] == 200
            assert post_result["json"]["task_success"] is True
            assert seen_done is True
            assert len(frames) >= 5
            for frame_msg in frames:
                assert _decode_jpeg_size(base64.b64decode(frame_msg["frame_b64"])) == (640, 480)
                assert isinstance(frame_msg.get("wrist_frame_b64"), str)
                assert _decode_jpeg_size(base64.b64decode(frame_msg["wrist_frame_b64"])) == (
                    160,
                    120,
                )


def test_pip_wrist_none_when_disabled_or_main_camera_is_wrist(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    app = create_studio_app(
        port=8765,
        default_scenario="clean",
        db_path=tmp_path / "pip_off.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    headers = _studio_headers(8765)

    with TestClient(app) as client:
        # Case A: pip_wrist=False
        r_off = client.post("/api/reset", headers=headers, json={"pip_wrist": False})
        assert r_off.status_code == 200
        assert r_off.json()["pip_wrist"] is False
        assert r_off.json()["wrist_frame_b64"] is None

        with client.websocket_connect(
            "/ws/live",
            headers={"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"},
        ) as ws:
            assert ws.receive_json()["payload"]["wrist_frame_b64"] is None
            res: dict[str, Any] = {}

            def _run_cmd() -> None:
                r = client.post(
                    "/api/command",
                    headers=headers,
                    json={"instruction": "Pick up red_cube and place it inside bin.", "max_steps": 4},
                )
                res["status"] = r.status_code
                if r.status_code != 200:
                    ws.close()

            t = threading.Thread(target=_run_cmd, daemon=True)
            t.start()
            saw_frame = False
            deadline = time.monotonic() + 60.0
            while time.monotonic() < deadline:
                msg = ws.receive_json()
                if msg["type"] == "frame":
                    saw_frame = True
                    assert msg["payload"]["wrist_frame_b64"] is None
                elif msg["type"] == "done":
                    break
            t.join(timeout=30.0)
            assert res["status"] == 200
            assert saw_frame is True

        # Case B: pip_wrist=True but main camera is robot0_eye_in_hand
        r_wrist = client.post(
            "/api/reset",
            headers=headers,
            json={"pip_wrist": True, "camera": "robot0_eye_in_hand"},
        )
        assert r_wrist.status_code == 200
        assert r_wrist.json()["pip_wrist"] is True
        assert r_wrist.json()["camera"] == "robot0_eye_in_hand"
        assert r_wrist.json()["wrist_frame_b64"] is None

        with client.websocket_connect(
            "/ws/live",
            headers={"Host": "127.0.0.1:8765", "Origin": "http://127.0.0.1:8765"},
        ) as ws:
            assert ws.receive_json()["payload"]["wrist_frame_b64"] is None
            res_b: dict[str, Any] = {}

            def _run_cmd_b() -> None:
                r = client.post(
                    "/api/command",
                    headers=headers,
                    json={"instruction": "Pick up red_cube and place it inside bin.", "max_steps": 4},
                )
                res_b["status"] = r.status_code
                if r.status_code != 200:
                    ws.close()

            tb = threading.Thread(target=_run_cmd_b, daemon=True)
            tb.start()
            saw_frame_b = False
            deadline_b = time.monotonic() + 60.0
            while time.monotonic() < deadline_b:
                msg = ws.receive_json()
                if msg["type"] == "frame":
                    saw_frame_b = True
                    assert msg["payload"]["camera"] == "robot0_eye_in_hand"
                    assert msg["payload"]["wrist_frame_b64"] is None
                elif msg["type"] == "done":
                    break
            tb.join(timeout=30.0)
            assert res_b["status"] == 200
            assert saw_frame_b is True


# ---------------------------------------------------------------------------
# 4. Post-Stacking Single-Step Destination Fallback
# ---------------------------------------------------------------------------


def test_post_stacking_pick_up_blue_cube_falls_back_to_bin(tmp_path: Path) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    app = create_studio_app(
        port=8765,
        default_scenario="multi_object_clutter",
        db_path=tmp_path / "post_stack_fb.db",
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

        # Omitting destination when self.destination == target_object ("blue_cube") falls back to "bin"
        r_pick = client.post(
            "/api/command",
            headers=headers,
            json={"instruction": "Pick up blue_cube", "arm": "arm2", "max_steps": 6},
        )
        assert r_pick.status_code == 200, r_pick.text
        assert r_pick.json()["target_object"] == "blue_cube"
        assert r_pick.json()["destination"] == "bin"

        # Explicit target == destination must still return HTTP 400
        r_bad = client.post(
            "/api/command",
            headers=headers,
            json={
                "instruction": "Pick up blue_cube",
                "target_object": "blue_cube",
                "destination": "blue_cube",
            },
        )
        assert r_bad.status_code == 400

        # Post-tower: Pick up green_cube omitting destination must fall back to "bin" (no implicit stack)
        r_tower2 = client.post(
            "/api/command",
            headers=headers,
            json={"instruction": "Build a 3-cube tower", "arm": "arm2", "max_steps": 8},
        )
        assert r_tower2.status_code == 200
        assert r_tower2.json()["destination"] == "blue_cube"

        r_pick_green = client.post(
            "/api/command",
            headers=headers,
            json={"instruction": "Pick up green_cube", "arm": "arm2", "max_steps": 6},
        )
        assert r_pick_green.status_code == 200, r_pick_green.text
        assert r_pick_green.json()["target_object"] == "green_cube"
        assert r_pick_green.json()["destination"] == "bin"


# ---------------------------------------------------------------------------
# 5. Phase 6A Round-2 Regression Tests (Rami + Ultron)
# ---------------------------------------------------------------------------


def test_step0_provider_error_restores_sim_scene_and_wrist_pip(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.planner.providers import ProviderAuthError
    from robot_mem.studio import server as server_mod

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaRollbackSecret12345")

    class _AuthFailGemini:
        name = "gemini"
        model = "gemini-3.5-flash-lite"

        async def generate_json(self, *args: Any, **kwargs: Any) -> tuple[str, dict[str, Any]]:
            raise ProviderAuthError("bad key AIzaRollbackSecret12345", provider="gemini", status_code=400)

    monkeypatch.setattr(server_mod, "GeminiProvider", _AuthFailGemini)

    app = server_mod.create_studio_app(
        port=8765,
        default_scenario="clean",
        db_path=tmp_path / "rollback_sim.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    headers = _studio_headers(8765)

    with TestClient(app) as client:
        before = client.get("/api/state", headers={"Host": "127.0.0.1:8765"}).json()
        assert before["scenario"] == "clean"
        assert before["pip_wrist"] is True
        assert "blue_cube" not in before["scene_state"]["objects"]
        assert isinstance(before["wrist_frame_b64"], str)

        # Cross-scenario switch clean -> multi_object_clutter + pip_wrist=False fails at step 0
        r_fail = client.post(
            "/api/command",
            headers=headers,
            json={
                "instruction": "Pick up blue_cube and place it in sort_zone",
                "scenario": "multi_object_clutter",
                "provider": "gemini",
                "pip_wrist": False,
            },
        )
        assert r_fail.status_code == 400
        assert "AIzaRollbackSecret12345" not in r_fail.text

        after = client.get("/api/state", headers={"Host": "127.0.0.1:8765"}).json()
        assert after["running"] is False
        assert after["scenario"] == "clean"
        assert after["provider"] == "mock"
        assert after["pip_wrist"] is True
        assert after["trial"] == 0
        assert "blue_cube" not in after["scene_state"]["objects"]
        assert "red_cube" in after["scene_state"]["objects"]
        assert isinstance(after["wrist_frame_b64"], str)
        assert _decode_jpeg_size(base64.b64decode(after["wrist_frame_b64"])) == (160, 120)


def test_reset_rejects_invalid_provider_model_id_with_400(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    monkeypatch.setenv("GEMINI_API_KEY", "AIzaFakeModelCheck12345")
    monkeypatch.setenv("GEMINI_MODEL", "bad/../traversal")

    app = create_studio_app(
        port=8765,
        default_scenario="clean",
        db_path=tmp_path / "reset_bad_model.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    headers = _studio_headers(8765)

    with TestClient(app) as client:
        r = client.post("/api/reset", headers=headers, json={"provider": "gemini"})
        assert r.status_code == 400, r.text
        assert "AIzaFakeModelCheck12345" not in r.text
        assert "gemini" in r.json()["detail"].lower()

        state = client.get("/api/state", headers={"Host": "127.0.0.1:8765"}).json()
        assert state["provider"] == "mock"


def test_system2_sanitize_snippet_scrubs_long_opaque_env_key_before_slicing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from robot_mem.planner.system2 import _sanitize_snippet

    long_opaque_key = "opaque_secret_token_" + ("Z" * 260)
    monkeypatch.setenv("GEMINI_API_KEY", long_opaque_key)

    out = _sanitize_snippet(f"prefix {'a' * 10} {long_opaque_key}", max_len=240)
    assert "opaque_secret_token_" not in out
    assert "ZZZZZZZZZZ" not in out
    assert "[REDACTED]" in out


def test_unconfigured_provider_message_references_process_environment(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from fastapi.testclient import TestClient

    from robot_mem.studio.server import create_studio_app

    monkeypatch.delenv("GEMINI_API_KEY", raising=False)

    app = create_studio_app(
        port=8765,
        default_scenario="clean",
        db_path=tmp_path / "msg_check.db",
        ablation_dir=tmp_path / "ablation",
        allow_testserver=True,
    )
    headers = _studio_headers(8765)

    with TestClient(app) as client:
        r = client.post("/api/reset", headers=headers, json={"provider": "gemini"})
        assert r.status_code == 400
        detail = r.json()["detail"]
        assert "restart Studio" not in detail
        assert "Studio process environment" in detail
