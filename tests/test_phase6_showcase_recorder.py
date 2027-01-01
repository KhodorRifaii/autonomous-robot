"""TDD tests for Phase 6A HD multi-camera + wrist-cam PiP showcase recorder."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SCRIPTS_DIR = _REPO_ROOT / "scripts"
if str(_SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(_SCRIPTS_DIR))

import record_showcase  # noqa: E402


def _make_solid_rgb(height: int, width: int, color: tuple[int, int, int]) -> np.ndarray:
    frame = np.zeros((height, width, 3), dtype=np.uint8)
    frame[:, :] = np.array(color, dtype=np.uint8)
    return frame


def test_compose_pip_frame_dimensions_border_and_wrist_inset() -> None:
    main = _make_solid_rgb(480, 640, (24, 32, 48))
    wrist = _make_solid_rgb(240, 320, (220, 90, 40))

    composed = record_showcase.compose_pip_frame(
        main,
        wrist,
        width=640,
        height=480,
        pip_width_ratio=0.28,
        show_hud=False,
    )

    assert composed.shape == (480, 640, 3)
    assert composed.dtype == np.uint8
    # Main canvas background remains slate in top-left corner (no top HUD bar)
    np.testing.assert_array_equal(composed[10, 10], np.array([24, 32, 48], dtype=np.uint8))
    # Bottom-right quadrant contains non-zero warm orange wrist-cam pixels
    br = composed[330:470, 460:630]
    orange_mask = (br[:, :, 0] > 180) & (br[:, :, 1] > 60) & (br[:, :, 2] < 80)
    assert int(orange_mask.sum()) > 1000
    # Cyan #22D3EE (34, 211, 238) 2px border is drawn around the wrist inset
    cyan_mask = (
        (np.abs(br[:, :, 0].astype(int) - 34) <= 6)
        & (np.abs(br[:, :, 1].astype(int) - 211) <= 6)
        & (np.abs(br[:, :, 2].astype(int) - 238) <= 6)
    )
    assert int(cyan_mask.sum()) > 200


def test_compose_pip_frame_with_hud_draws_top_bar_without_resizing() -> None:
    main = _make_solid_rgb(720, 1280, (24, 32, 48))
    wrist = _make_solid_rgb(360, 640, (40, 180, 120))

    composed = record_showcase.compose_pip_frame(
        main,
        wrist,
        width=1280,
        height=720,
        show_hud=True,
        hud_info={
            "scenario": "multi_object_clutter",
            "step": 2,
            "skill": "push_aside(obstacle)",
            "phase": "MEMORY_HIT",
            "violations": 0,
        },
    )

    assert composed.shape == (720, 1280, 3)
    assert composed.dtype == np.uint8
    # Top HUD bar alters pixels relative to uniform dark-slate background
    top_strip = composed[0:48, :, :]
    assert float(top_strip.std()) > 5.0
    # Center cube region remains untouched
    np.testing.assert_array_equal(composed[360, 640], np.array([24, 32, 48], dtype=np.uint8))


def test_compose_side_by_side_frame_layout_and_dimensions() -> None:
    left = _make_solid_rgb(480, 640, (200, 50, 50))
    right = _make_solid_rgb(480, 640, (30, 180, 110))

    composed = record_showcase.compose_side_by_side_frame(
        left,
        right,
        width=1280,
        height=720,
        left_label="ARM 0 · BASELINE (NO MEMORY)",
        right_label="ARM 2 · REFLECT + EPISODIC MEMORY",
        left_badge="FAIL · 0%",
        right_badge="SOLVED · 100%",
    )

    assert composed.shape == (720, 1280, 3)
    assert composed.dtype == np.uint8
    # Left pane center is predominantly red; right pane center is predominantly green
    left_px = composed[360, 320]
    right_px = composed[360, 960]
    assert int(left_px[0]) > 160 and int(left_px[1]) < 90
    assert int(right_px[1]) > 140 and int(right_px[0]) < 80
    # Footer badge interior must alpha-blend dark pill fill with readable bright text (never solid flat bar)
    left_pill_mid = composed[692:708, 290:350]
    right_pill_mid = composed[692:708, 930:990]
    assert float(left_pill_mid.std()) > 15.0
    assert float(right_pill_mid.std()) > 15.0
    assert int((left_pill_mid[:, :, 0] < 120).sum()) > 150
    assert int((left_pill_mid[:, :, 0] > 180).sum()) > 30
    assert int((right_pill_mid[:, :, 1] < 120).sum()) > 150
    assert int((right_pill_mid[:, :, 1] > 150).sum()) > 30


def test_compose_pip_frame_rejects_invalid_inputs() -> None:
    bad = np.zeros((100, 100), dtype=np.uint8)
    good = _make_solid_rgb(100, 100, (10, 20, 30))
    with pytest.raises(ValueError, match="RGB uint8"):
        record_showcase.compose_pip_frame(bad, good)
    with pytest.raises(ValueError, match="RGB uint8"):
        record_showcase.compose_pip_frame(good, good.astype(np.float32))


def test_validate_replay_bundle_accepts_valid_and_rejects_bad_schema_or_secrets() -> None:
    valid: dict[str, Any] = {
        "id": "tower",
        "title": "3-Cube Vertical Tower",
        "subtitle": "Clears blocking arch, stacks Red -> Blue -> Green",
        "scenario": "multi_object_clutter",
        "arm": "arm2",
        "provider": "mock",
        "fps": 24,
        "duration_s": 4.2,
        "video_file": "tower.mp4",
        "task_success": True,
        "violations_total": 0,
        "summary_metrics": {"steps": 7, "z_red": 0.83, "z_blue": 0.87, "z_green": 0.92},
        "timeline": [
            {
                "t_s": 0.0,
                "step_index": 0,
                "stage_label": "Stage 1/3",
                "phase": "PLAN",
                "skill_call": "push_aside(obstacle, dx=0.18)",
                "verifier_signal": "ok",
                "memory_hit": False,
                "reflect_diagnosis": None,
                "safety_force_n": 12.4,
                "violations_total": 0,
            },
            {
                "t_s": 1.25,
                "step_index": 1,
                "stage_label": "Stage 1/3",
                "phase": "VERIFIED",
                "skill_call": "place(bin)",
                "verifier_signal": "ok",
                "memory_hit": False,
                "reflect_diagnosis": None,
                "safety_force_n": 6.1,
                "violations_total": 0,
            },
        ],
    }
    record_showcase.validate_replay_bundle(valid)

    # Non-monotonic timestamps rejected
    bad_ts = json.loads(json.dumps(valid))
    bad_ts["timeline"][1]["t_s"] = 0.0
    bad_ts["timeline"][0]["t_s"] = 1.0
    with pytest.raises(ValueError, match="monotonic"):
        record_showcase.validate_replay_bundle(bad_ts)

    # Invalid phase rejected
    bad_phase = json.loads(json.dumps(valid))
    bad_phase["timeline"][0]["phase"] = "RAW_TORQUE"
    with pytest.raises(ValueError, match="phase"):
        record_showcase.validate_replay_bundle(bad_phase)

    # Secret substring rejected
    leaky = json.loads(json.dumps(valid))
    leaky["timeline"][0]["reflect_diagnosis"] = "leaked AIzaSyDummySecretValue123456"
    with pytest.raises(ValueError, match="secret"):
        record_showcase.validate_replay_bundle(leaky)


def test_vlm_live_gemini_without_key_exits_cleanly_without_traceback(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    out_dir = tmp_path / "replays"

    code = record_showcase.main(
        ["--scenes", "vlm_live", "--provider", "gemini", "--out-dir", str(out_dir)]
    )

    assert code != 0
    captured = capsys.readouterr()
    assert "GEMINI_API_KEY not set" in captured.err
    assert "Traceback" not in captured.err
    assert not (out_dir / "vlm_live.mp4").exists()


def test_vlm_live_mock_records_valid_mp4_and_json_bundle(tmp_path: Path) -> None:
    out_dir = tmp_path / "replays"
    code = record_showcase.main(
        [
            "--scenes",
            "vlm_live",
            "--provider",
            "mock",
            "--out-dir",
            str(out_dir),
            "--fps",
            "24",
        ]
    )
    assert code == 0

    mp4_path = out_dir / "vlm_live.mp4"
    json_path = out_dir / "vlm_live.json"
    assert mp4_path.is_file() and mp4_path.stat().st_size > 10_000
    assert json_path.is_file()

    bundle = json.loads(json_path.read_text(encoding="utf-8"))
    record_showcase.validate_replay_bundle(bundle)
    assert bundle["id"] == "vlm_live"
    assert bundle["provider"] == "mock"
    assert bundle["task_success"] is True
    assert bundle["violations_total"] == 0

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,nb_frames",
            "-of",
            "json",
            str(mp4_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert stream["codec_name"] == "h264"
    assert stream["pix_fmt"] == "yuv420p"
    assert int(stream["width"]) == 640
    assert int(stream["height"]) == 480
    assert int(stream["nb_frames"]) > 10


def test_tower_headless_smoke_records_h264_mp4_and_verified_json(tmp_path: Path) -> None:
    out_dir = tmp_path / "replays"
    code = record_showcase.main(
        [
            "--scenes",
            "tower",
            "--out-dir",
            str(out_dir),
            "--fps",
            "24",
        ]
    )
    assert code == 0

    mp4_path = out_dir / "tower.mp4"
    json_path = out_dir / "tower.json"
    assert mp4_path.is_file() and mp4_path.stat().st_size > 20_000
    assert json_path.is_file()

    bundle = json.loads(json_path.read_text(encoding="utf-8"))
    record_showcase.validate_replay_bundle(bundle)
    assert bundle["id"] == "tower"
    assert bundle["task_success"] is True
    assert bundle["violations_total"] == 0
    m = bundle["summary_metrics"]
    assert m["z_green"] > m["z_blue"] > m["z_red"]

    probe = subprocess.run(
        [
            "ffprobe",
            "-v",
            "error",
            "-select_streams",
            "v:0",
            "-show_entries",
            "stream=codec_name,pix_fmt,width,height,nb_frames",
            "-of",
            "json",
            str(mp4_path),
        ],
        check=True,
        capture_output=True,
        text=True,
    )
    stream = json.loads(probe.stdout)["streams"][0]
    assert stream["codec_name"] == "h264"
    assert stream["pix_fmt"] == "yuv420p"
    assert int(stream["nb_frames"]) > 50


def test_validate_dir_rejects_bare_tmp_and_traversal() -> None:
    with pytest.raises(ValueError):
        record_showcase.validate_output_dir(Path("/tmp"))
    with pytest.raises(ValueError):
        record_showcase.validate_output_dir(Path("foo/../bar"))
    with pytest.raises(ValueError):
        record_showcase.validate_output_dir(Path("-bad"))
    assert os.environ.get("MUJOCO_GL", "").lower() != "egl"


def test_validate_relative_paths_accepted_and_leading_dash_rejected(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.chdir(tmp_path)
    assert record_showcase.validate_output_dir(".") == tmp_path.resolve()
    assert record_showcase.validate_output_file("hero.gif", suffix=".gif") == (tmp_path / "hero.gif").resolve()
    assert record_showcase.validate_output_file("./tower.mp4", suffix=".mp4") == (tmp_path / "tower.mp4").resolve()
    with pytest.raises(ValueError):
        record_showcase.validate_output_file(".", suffix=".mp4")
    with pytest.raises(ValueError):
        record_showcase.validate_output_file("-bad.mp4", suffix=".mp4")


def test_public_artifacts_written_with_0644_mode(tmp_path: Path) -> None:
    import stat

    bundle: dict[str, Any] = {
        "id": "perm_test",
        "title": "Perm Test",
        "subtitle": "Checks 0644 mode",
        "scenario": "clean",
        "arm": "arm2",
        "provider": "mock",
        "fps": 24,
        "duration_s": 0.1,
        "video_file": "perm_test.mp4",
        "task_success": True,
        "violations_total": 0,
        "summary_metrics": {"steps": 1},
        "timeline": [
            {
                "t_s": 0.0,
                "step_index": 0,
                "stage_label": "S0",
                "phase": "VERIFIED",
                "skill_call": "place(bin)",
                "verifier_signal": "ok",
                "memory_hit": False,
                "reflect_diagnosis": None,
                "safety_force_n": 1.0,
                "violations_total": 0,
            }
        ],
    }
    json_path = tmp_path / "perm_test.json"
    record_showcase._atomic_write_json(json_path, bundle)
    assert stat.S_IMODE(json_path.stat().st_mode) == 0o644

    mp4_path = tmp_path / "perm_test.mp4"
    with record_showcase._StreamingFFmpegWriter(mp4_path, width=64, height=64, fps=12, crf=24) as w:
        w.write(_make_solid_rgb(64, 64, (20, 40, 80)))
        w.write(_make_solid_rgb(64, 64, (30, 60, 90)))
    assert stat.S_IMODE(mp4_path.stat().st_mode) == 0o644

    gif_path = tmp_path / "hero.gif"
    record_showcase._export_hero_gif(mp4_path, gif_path)
    assert stat.S_IMODE(gif_path.stat().st_mode) == 0o644


def test_streaming_ffmpeg_writer_close_terminates_stalled_child(tmp_path: Path) -> None:
    import time

    writer = record_showcase._StreamingFFmpegWriter(
        tmp_path / "abort.mp4", width=64, height=64, fps=12, crf=24
    )
    # Spawn a stalled subprocess ignoring nothing (SIGTERM terminates immediately)
    proc = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(60)"],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
    )
    writer._proc = proc
    t0 = time.monotonic()
    writer.close(commit=False)
    elapsed = time.monotonic() - t0
    assert elapsed < 3.0
    assert proc.poll() is not None
    assert not (tmp_path / "abort.mp4").exists()


def test_vlm_live_provider_error_exits_1_and_scrubs_secrets(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    from robot_mem.planner.providers import ProviderError

    fake_key = "SUPER_SECRET_KEY_VALUE_987654"
    monkeypatch.setenv("GEMINI_API_KEY", fake_key)

    class _FailingProvider:
        name = "gemini"
        model = "fake-model"

        async def generate_json(
            self,
            system_prompt: str,
            user_payload: str,
            image_rgb: np.ndarray | None = None,
        ) -> tuple[str, dict[str, Any]]:
            del system_prompt, user_payload, image_rgb
            raise ProviderError(
                f"upstream failed with key={fake_key} raw={fake_key}",
                provider="gemini",
                retryable=False,
            )

    monkeypatch.setattr(
        record_showcase, "create_provider", lambda *_a, **_kw: _FailingProvider()
    )
    out_dir = tmp_path / "replays"
    code = record_showcase.main(
        ["--scenes", "vlm_live", "--provider", "gemini", "--out-dir", str(out_dir)]
    )

    assert code == 1
    captured = capsys.readouterr()
    assert fake_key not in captured.err
    assert fake_key not in captured.out
    raw_json = (out_dir / "vlm_live.json").read_text(encoding="utf-8")
    assert fake_key not in raw_json
    assert "key=" not in raw_json.lower() or "[REDACTED]" in raw_json
    bundle = json.loads(raw_json)
    record_showcase.validate_replay_bundle(bundle)
    assert bundle["task_success"] is False
    assert bundle["summary_metrics"].get("error")
    assert bundle["timeline"][0]["reflect_diagnosis"] is not None
    assert "[REDACTED]" in bundle["timeline"][0]["reflect_diagnosis"]


def test_main_rejects_identical_out_dir_and_film_dir(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    shared = tmp_path / "shared"
    code = record_showcase.main(
        [
            "--scenes",
            "tower",
            "--out-dir",
            str(shared),
            "--film-dir",
            str(shared),
        ]
    )
    assert code == 2
    assert "must differ" in capsys.readouterr().err
