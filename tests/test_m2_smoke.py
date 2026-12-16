"""Minimal smoke tests for Module 2 (SceneGraph, Providers, System2Planner, CLI)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import imageio
import numpy as np
import pytest

from robot_mem.cli import main as cli_main
from robot_mem.contracts import (
    GoalSpec,
    ObjectState,
    RobotState,
    SceneState,
)
from robot_mem.planner import (
    FallbackProvider,
    GeminiProvider,
    GroqProvider,
    MlxVlmProvider,
    MockPlannerProvider,
    PlannerError,
    ProviderAuthError,
    ProviderUnavailableError,
    System2Planner,
    build_scene_graph,
    run_episode,
)
from robot_mem.sim import SimAdapter


def _make_synthetic_state(
    *,
    cube_pos: tuple[float, float, float] = (0.0, -0.08, 0.822),
    cube_contacts: list[str] | None = None,
    holding: str | None = None,
    with_obstacle: bool = False,
    goal_success: bool = False,
) -> SceneState:
    objects: dict[str, ObjectState] = {
        "red_cube": ObjectState(
            name="red_cube",
            pos_xyz=cube_pos,
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            bbox_xyz=(0.044, 0.044, 0.044),
            in_gripper=(holding == "red_cube"),
            contact_with=cube_contacts if cube_contacts is not None else ["table"],
            movable=True,
        ),
        "bin": ObjectState(
            name="bin",
            pos_xyz=(0.0, 0.18, 0.804),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            bbox_xyz=(0.18, 0.18, 0.008),
            in_gripper=False,
            contact_with=[],
            movable=False,
        ),
    }
    if with_obstacle:
        objects["obstacle"] = ObjectState(
            name="obstacle",
            pos_xyz=(0.0, -0.08, 0.94),
            quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            bbox_xyz=(0.16, 0.08, 0.03),
            in_gripper=False,
            contact_with=[],
            movable=False,
        )
    return SceneState(
        scene_id="synthetic_scene_0",
        seed=0,
        step=2,
        sim_steps=40,
        objects=objects,
        robot=RobotState(
            ee_xyz=(0.0, 0.0, 1.02),
            ee_quat_xyzw=(0.0, 1.0, 0.0, 0.0),
            gripper_width=0.04 if holding else 0.08,
            holding=holding,
            ee_force_norm=0.5,
        ),
        goal=GoalSpec(
            instruction="Pick up red_cube and place it inside bin.",
            target_object="red_cube",
            destination="bin",
            destination_xyz=(0.0, 0.18, 0.804),
            success=goal_success,
        ),
    )


def test_scene_graph_relations_and_movable_flags() -> None:
    # 1. Overhead obstacle + tabletop contact + movable flags
    state_obs = _make_synthetic_state(with_obstacle=True)
    sg_obs = build_scene_graph(state_obs)
    json.dumps(sg_obs, allow_nan=False)

    cube_node = sg_obs["objects"]["red_cube"]
    bin_node = sg_obs["objects"]["bin"]
    obs_node = sg_obs["objects"]["obstacle"]

    assert cube_node["movable"] is True
    assert bin_node["movable"] is False
    assert obs_node["movable"] is False
    assert "on(table)" in cube_node["relations"]
    assert "blocked_top_by(obstacle)" in cube_node["relations"]
    assert "on(table)" in bin_node["relations"]
    assert "on(table)" not in obs_node["relations"]

    # 2. Containment strictly respects env.py's 0.058 m bin tolerance
    sg_in = build_scene_graph(
        _make_synthetic_state(cube_pos=(0.05, 0.18, 0.83), cube_contacts=["bin"])
    )
    assert "in(bin)" in sg_in["objects"]["red_cube"]["relations"]
    assert "near(bin)" not in sg_in["objects"]["red_cube"]["relations"]

    sg_edge_out = build_scene_graph(
        _make_synthetic_state(cube_pos=(0.0585, 0.18, 0.83), cube_contacts=["bin"])
    )
    assert "in(bin)" not in sg_edge_out["objects"]["red_cube"]["relations"]
    assert "near(bin)" in sg_edge_out["objects"]["red_cube"]["relations"]

    # 3. Held object emits holding(red_cube) and never on(table)/in(bin)
    sg_held = build_scene_graph(
        _make_synthetic_state(cube_pos=(0.0, 0.18, 0.95), cube_contacts=[], holding="red_cube")
    )
    assert sg_held["robot"]["holding"] == "red_cube"
    assert sg_held["objects"]["red_cube"]["relations"] == ["holding(red_cube)"]


def test_system2_planner_recovers_from_malformed_json_and_safety_error() -> None:
    seen_payloads: list[dict[str, Any]] = []
    responses = iter(
        [
            "not valid json at all!",
            '```json\n{"skill": "move_to", "target_xyz": [0.95, 0.0, 1.0], "speed_scale": 0.5}\n```',
            '{"skill": "grasp", "target": "red_cube", "speed_scale": 0.5}',
            '{"skill": "place", "destination": "bin", "release_height": 0.04, "speed_scale": 0.5}',
        ]
    )

    class _StubProvider:
        name = "stub"
        model = "stub-v1"

        async def generate_json(
            self,
            system_prompt: str,
            user_payload: str,
            image_rgb: np.ndarray | None = None,
        ) -> tuple[str, dict[str, Any]]:
            del system_prompt, image_rgb
            seen_payloads.append(json.loads(user_payload))
            return next(responses), {
                "provider": self.name,
                "model": self.model,
                "latency_ms": 1.0,
                "tokens": {"prompt": 10, "completion": 5, "total": 15},
            }

    async def _run() -> Any:
        planner = System2Planner(_StubProvider(), max_replans_per_step=3)
        adapter = SimAdapter(viewer=False, camera_height=120, camera_width=160)
        return await run_episode(adapter, planner, seed=0, max_steps=6, close_adapter=True)

    trace = asyncio.run(_run())
    assert trace.task_success is True
    assert trace.safety_violations == 1  # the intentional OUT_OF_WORKSPACE call
    assert trace.steps[0].provider_meta["replan_attempts"] == 2  # recovered from malformed JSON
    # Attempt 2 had correction_feedback; step 1 received OUT_OF_WORKSPACE SafetyError
    assert "correction_feedback" in seen_payloads[1]
    assert seen_payloads[2]["last_error"]["code"] == "OUT_OF_WORKSPACE"
    assert "bounds" in seen_payloads[2]["last_error"]

    # Bounded replan exhaustion raises PlannerError (never loops forever), and prose-wrapped JSON is rejected
    from robot_mem.planner import extract_json_object

    with pytest.raises(ValueError):
        extract_json_object('Here is JSON: {"skill": "grasp", "target": "red_cube"} trailing')
    assert extract_json_object('```json\n{"skill": "grasp", "target": "red_cube"}\n```')["skill"] == "grasp"

    class _BadProvider:
        name = "bad"
        model = "bad-v1"

        async def generate_json(
            self,
            system_prompt: str,
            user_payload: str,
            image_rgb: np.ndarray | None = None,
        ) -> tuple[str, dict[str, Any]]:
            del system_prompt, user_payload, image_rgb
            return '{"skill": "move_to", "target_xyz": [0.0, 0.0, 1.0], "ctrl": [0,0,0,0,0,0,0]}', {
                "provider": self.name,
                "model": self.model,
                "latency_ms": 0.5,
                "tokens": {"prompt": 0, "completion": 0, "total": 0},
            }

    bad_planner = System2Planner(_BadProvider(), max_replans_per_step=2)
    with pytest.raises(PlannerError) as exc_info:
        asyncio.run(bad_planner.plan_next(_make_synthetic_state(), []))
    assert exc_info.value.attempts == 2


def test_provider_bounded_retries_timeout_auth_fallback_and_mlx_lazy() -> None:
    secret_key = "AIzaTEST_SECRET_DO_NOT_LEAK_123456"
    sleep_calls: list[float] = []

    async def _fake_sleep(delay: float) -> None:
        sleep_calls.append(delay)

    # 1. Gemini: 429 with Retry-After -> retries and succeeds; key only in header
    gemini_attempts = 0
    seen_urls: list[str] = []

    def _gemini_429_then_ok(request: httpx.Request) -> httpx.Response:
        nonlocal gemini_attempts
        gemini_attempts += 1
        seen_urls.append(str(request.url))
        assert request.headers.get("x-goog-api-key") == secret_key
        if gemini_attempts == 1:
            return httpx.Response(429, headers={"Retry-After": "0.25"}, text="rate limited")
        return httpx.Response(
            200,
            json={
                "candidates": [{"content": {"parts": [{"text": '{"skill":"grasp","target":"red_cube"}'}]}}],
                "usageMetadata": {"promptTokenCount": 12, "candidatesTokenCount": 8, "totalTokenCount": 20},
            },
        )

    gemini = GeminiProvider(
        api_key=secret_key,
        max_retries=2,
        transport=httpx.MockTransport(_gemini_429_then_ok),
        sleep_fn=_fake_sleep,
    )
    text, meta = asyncio.run(gemini.generate_json("Return JSON.", '{"scene_graph":{}}'))
    assert '"grasp"' in text
    assert gemini_attempts == 2
    assert sleep_calls == [0.25]
    assert all(secret_key not in u for u in seen_urls)
    assert meta["provider"] == "gemini" and meta["tokens"]["total"] == 20

    # 2. Gemini: HTTP 400 API_KEY_INVALID -> ProviderAuthError with NO retry & key scrubbed
    bad_key_attempts = 0

    def _gemini_bad_key(request: httpx.Request) -> httpx.Response:
        nonlocal bad_key_attempts
        bad_key_attempts += 1
        return httpx.Response(
            400,
            json={
                "error": {
                    "code": 400,
                    "message": f"API key not valid: {secret_key}",
                    "details": [{"reason": "API_KEY_INVALID"}],
                }
            },
        )

    gemini_bad = GeminiProvider(
        api_key=secret_key,
        max_retries=2,
        transport=httpx.MockTransport(_gemini_bad_key),
        sleep_fn=_fake_sleep,
    )
    with pytest.raises(ProviderAuthError) as auth_exc:
        asyncio.run(gemini_bad.generate_json("Return JSON.", "{}"))
    assert bad_key_attempts == 1
    assert secret_key not in str(auth_exc.value)

    # 3. Groq: reasoning_format="hidden" for Qwen, omitted for Llama; 401 never retried
    groq_bodies: list[dict[str, Any]] = []

    def _groq_ok(request: httpx.Request) -> httpx.Response:
        groq_bodies.append(json.loads(request.content.decode("utf-8")))
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": '{"skill":"place","destination":"bin"}'}}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 7, "total_tokens": 18},
            },
        )

    groq_qwen = GroqProvider(
        model="qwen/qwen3.8-27b",
        api_key="gsk_test_secret_9999999999",
        transport=httpx.MockTransport(_groq_ok),
        sleep_fn=_fake_sleep,
    )
    asyncio.run(groq_qwen.generate_json("Return JSON.", "{}"))
    assert groq_bodies[-1].get("reasoning_format") == "hidden"

    groq_llama = GroqProvider(
        model="llama-3.3-70b-versatile",
        api_key="gsk_test_secret_9999999999",
        transport=httpx.MockTransport(_groq_ok),
        sleep_fn=_fake_sleep,
    )
    asyncio.run(groq_llama.generate_json("Return JSON.", "{}"))
    assert "reasoning_format" not in groq_bodies[-1]

    # 4. Real-clock short timeout test
    async def _slow_handler(request: httpx.Request) -> httpx.Response:
        await asyncio.sleep(0.3)
        return httpx.Response(200, json={})

    slow_groq = GroqProvider(
        api_key="gsk_test_secret_9999999999",
        timeout_s=0.05,
        max_retries=0,
        transport=httpx.MockTransport(_slow_handler),
    )
    with pytest.raises(ProviderUnavailableError):
        asyncio.run(slow_groq.generate_json("Return JSON.", "{}"))

    # 5. FallbackProvider logs primary ProviderError and falls back, while propagating bugs
    fallback = FallbackProvider([gemini_bad, MockPlannerProvider()])
    sg = build_scene_graph(_make_synthetic_state())
    fb_text, fb_meta = asyncio.run(
        fallback.generate_json("Return JSON.", json.dumps({"scene_graph": sg}))
    )
    assert '"grasp"' in fb_text
    assert fb_meta["provider"] == "mock"
    assert len(fb_meta["fallback_attempts"]) == 1

    class _BuggyProvider:
        name = "buggy"
        model = "b"

        async def generate_json(
            self, system_prompt: str, user_payload: str, image_rgb: np.ndarray | None = None
        ) -> tuple[str, dict[str, Any]]:
            raise AttributeError("simulated internal bug")

    with pytest.raises(AttributeError, match="simulated internal bug"):
        asyncio.run(
            FallbackProvider([_BuggyProvider(), MockPlannerProvider()]).generate_json("Return JSON.", "{}")
        )

    # 6. MlxVlmProvider lazy import raises clear RuntimeError when mlx_vlm is absent
    mlx_provider = MlxVlmProvider()
    with pytest.raises(RuntimeError, match="mlx-vlm"):
        asyncio.run(mlx_provider.generate_json("Return JSON.", "{}"))


def test_cli_preflight_and_output_dir_hardening(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    rc_missing = cli_main(["--provider", "gemini", "--seeds", "1", "--output-dir", str(tmp_path / "out")])
    assert rc_missing != 0
    assert "GEMINI_API_KEY" in capsys.readouterr().err

    # Traversal and symlink output-dir rejected cleanly
    rc_trav = cli_main(["--provider", "mock", "--seeds", "1", "--output-dir", str(tmp_path / "../escape")])
    assert rc_trav != 0

    real_dir = tmp_path / "real"
    real_dir.mkdir()
    sym_dir = tmp_path / "sym_out"
    sym_dir.symlink_to(real_dir)
    rc_sym = cli_main(["--provider", "mock", "--seeds", "1", "--output-dir", str(sym_dir)])
    assert rc_sym != 0

    # Hard-linked episodes.jsonl rejected before truncation
    victim = tmp_path / "victim.txt"
    victim.write_text("do-not-truncate", encoding="utf-8")
    hard_dir = tmp_path / "hard_out"
    hard_dir.mkdir()
    (hard_dir / "episodes.jsonl").hardlink_to(victim)
    rc_hard = cli_main(["--provider", "mock", "--seeds", "1", "--output-dir", str(hard_dir), "--record-seed", "-1"])
    assert rc_hard != 0
    assert victim.read_text(encoding="utf-8") == "do-not-truncate"


def test_end_to_end_mock_episode_succeeds_with_jsonl_and_mp4(tmp_path: Path) -> None:
    mp4_path = tmp_path / "seed_0.mp4"
    jsonl_path = tmp_path / "episodes.jsonl"

    adapter = SimAdapter(viewer=False, camera_height=160, camera_width=200)
    planner = System2Planner(MockPlannerProvider())
    trace = asyncio.run(
        run_episode(
            adapter,
            planner,
            seed=0,
            max_steps=8,
            record_mp4_path=mp4_path,
            record_root_dir=tmp_path,
            jsonl_path=jsonl_path,
            jsonl_root_dir=tmp_path,
            close_adapter=True,
        )
    )

    assert trace.task_success is True
    assert trace.safety_violations == 0
    assert trace.steps_executed == 2
    assert adapter._closed is True

    lines = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    assert len(lines) == 2
    assert lines[0]["skill_call"]["skill"] == "grasp"
    assert lines[1]["skill_call"]["skill"] == "place"

    assert mp4_path.exists() and mp4_path.stat().st_size > 0
    reader = imageio.get_reader(str(mp4_path))
    try:
        frames = [frame for frame in reader]
    finally:
        reader.close()
    assert len(frames) > 10


def test_security_and_qa_regressions(tmp_path: Path) -> None:
    import stat

    from robot_mem.planner import (
        EpisodeStepLog,
        EpisodeTrace,
        ProviderError,
        build_system_prompt,
        extract_json_object,
    )
    from robot_mem.planner.system2 import _append_jsonl_line

    # 1. Ultron #1 + Rami #2: provider model validation + Gemini models/ normalization + no redirects
    for bad_gemini in ("../../v1/files?foo=bar#", "gemini/flash", "bad model", "bad\nmodel"):
        with pytest.raises(ValueError):
            GeminiProvider(model=bad_gemini, api_key="test-key")

    for bad_groq in ("../secret", "/leading", "trailing/", "a//b", "bad model"):
        with pytest.raises(ValueError):
            GroqProvider(model=bad_groq, api_key="test-key")

    for bad_mlx in ("../escape", "bad\x00model", "bad model", "bad\nmodel"):
        with pytest.raises(ValueError):
            MlxVlmProvider(model=bad_mlx)

    seen_urls: list[str] = []

    def _gemini_norm_handler(request: httpx.Request) -> httpx.Response:
        seen_urls.append(str(request.url))
        return httpx.Response(
            200,
            json={"candidates": [{"content": {"parts": [{"text": '{"skill":"grasp","target":"red_cube"}'}]}}]},
        )

    g_norm = GeminiProvider(
        model="models/gemini-3.5-flash-lite",
        api_key="AIzaNORM_TEST_KEY_1234567890",
        transport=httpx.MockTransport(_gemini_norm_handler),
    )
    assert g_norm.model == "gemini-3.5-flash-lite"
    asyncio.run(g_norm.generate_json("Return JSON.", "{}"))
    assert seen_urls == [
        "https://generativelanguage.googleapis.com/v1beta/models/gemini-3.5-flash-lite:generateContent"
    ]

    # Redirect (302) must NOT be followed
    redirect_calls = 0

    def _redirect_handler(request: httpx.Request) -> httpx.Response:
        nonlocal redirect_calls
        redirect_calls += 1
        return httpx.Response(302, headers={"Location": "https://evil.example/steal"})

    g_redir = GeminiProvider(
        api_key="AIzaREDIR_TEST_KEY_1234567890",
        max_retries=0,
        transport=httpx.MockTransport(_redirect_handler),
    )
    with pytest.raises(ProviderError):
        asyncio.run(g_redir.generate_json("Return JSON.", "{}"))
    assert redirect_calls == 1

    # 2. Ultron #2: deeply nested JSON raises ValueError, never unhandled RecursionError
    deep_json = '{"a":' * 1500 + "1" + "}" * 1500
    with pytest.raises(ValueError):
        extract_json_object(deep_json)

    # 3. Ultron #3: scrub secrets BEFORE slicing response body (key starting at offset 290) + surrogates/CRLF
    from robot_mem.planner.providers import _scrub_secrets

    secret = "AIzaOFFSET_290_SECRET_KEY_ABCDEF123456"
    body_at_290 = ("x" * 290) + secret + "\r\ninjected"

    def _leak_at_290(request: httpx.Request) -> httpx.Response:
        return httpx.Response(403, text=body_at_290)

    g_scrub = GeminiProvider(
        api_key=secret,
        max_retries=0,
        transport=httpx.MockTransport(_leak_at_290),
    )
    with pytest.raises(ProviderAuthError) as exc_info:
        asyncio.run(g_scrub.generate_json("Return JSON.", "{}"))
    err_msg = str(exc_info.value)
    assert "AIzaOFFSET" not in err_msg
    assert "\r" not in err_msg and "\n" not in err_msg
    scrubbed_surrogate = _scrub_secrets(f"bad\ud800\r\n{secret}", (secret,))
    assert "AIzaOFFSET" not in scrubbed_surrogate
    assert "\r" not in scrubbed_surrogate and "\n" not in scrubbed_surrogate
    scrubbed_surrogate.encode("utf-8")

    # 4. Ultron #4: _append_jsonl_line rejects parent symlink even when root_dir is None & uses 0o600
    real_parent = tmp_path / "real_parent"
    real_parent.mkdir()
    sym_parent = tmp_path / "sym_parent"
    sym_parent.symlink_to(real_parent)
    with pytest.raises(ValueError, match="symlink"):
        _append_jsonl_line(sym_parent / "out.jsonl", {"ok": True}, root_dir=None)

    ok_jsonl = tmp_path / "secure.jsonl"
    _append_jsonl_line(ok_jsonl, {"ok": True}, root_dir=None)
    assert stat.S_IMODE(ok_jsonl.stat().st_mode) == 0o600

    # 5. Rami #1: ProviderError with lone UTF-16 surrogate produces JSON-serializable EpisodeTrace
    class _SurrogateErrProvider:
        name = "surrogate"
        model = "s-1"

        async def generate_json(
            self, system_prompt: str, user_payload: str, image_rgb: np.ndarray | None = None
        ) -> tuple[str, dict[str, Any]]:
            raise ProviderError("upstream failed with \ud800 surrogate", provider=self.name)

    adapter = SimAdapter(viewer=False, camera_height=120, camera_width=160)
    trace = asyncio.run(
        run_episode(adapter, System2Planner(_SurrogateErrProvider()), seed=0, max_steps=2, close_adapter=True)
    )
    dumped = trace.model_dump_json()
    assert "\ud800" not in dumped
    assert trace.error is not None

    # EpisodeStepLog / EpisodeTrace reject NaN/Inf
    with pytest.raises(ValueError):
        EpisodeTrace(
            seed=0,
            scene_id="s",
            task_success=False,
            steps_executed=0,
            safety_violations=0,
            total_planner_latency_ms=float("nan"),
            avg_planner_latency_ms=0.0,
            providers_used=[],
            steps=[],
        )
    assert EpisodeStepLog.model_config.get("allow_inf_nan") is False

    # 6. Ultron #5: prompt contains untrusted observation boundary rule
    prompt = build_system_prompt()
    assert "untrusted" in prompt.lower()

