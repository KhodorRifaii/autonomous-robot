"""Security-hardened Mission Control FastAPI + WebSocket backend.

Architecture & Security invariants:
- Single-worker MuJoCo + SQLite affinity:
  - Uses ``ThreadPoolExecutor(max_workers=1, thread_name_prefix="mujoco-studio")``
    for all SQLite operations and Linux EGL MuJoCo calls.
  - On macOS (Darwin), Cocoa's ``NSOpenGLContext`` / ``NSWindow`` requires thread 0
    (the process main thread). Studio ALWAYS delegates MuJoCo physics and 640x480
    HD offscreen rendering to a dedicated single-worker ``spawn`` process whose
    thread 0 owns the CGL context and streams live 15-20 FPS JPEG frames over a
    bounded ``multiprocessing.Queue`` without ever blocking uvicorn's asyncio loop,
    shutting down cleanly on lifespan exit.
- Pure ASGI ``LocalhostSecurityMiddleware`` intercepts BOTH HTTP and WebSocket
  scopes to block DNS rebinding (HTTP 421 / WS 1008), cross-origin CSRF (HTTP 403),
  disallowed ``Sec-Fetch-Site`` (HTTP 403), non-JSON POST bodies (HTTP 415), and
  missing/disallowed WebSocket ``Origin`` headers (WS 1008).
- Path-hardened ``GET /api/artifacts/{filename}`` validates strict filename regex,
  extension allowlist, canonical root containment, ``O_NOFOLLOW | O_NONBLOCK``,
  ``S_ISREG``, ``st_nlink == 1``, and 16 MiB size cap.
- Zero raw motor torque / actuator ``ctrl`` exposure and zero secret/``.env`` access.
"""

from __future__ import annotations

import asyncio
import base64
import importlib.util
import io
import json
import logging
import math
import multiprocessing as mp
import os
import queue
import re
import shutil
import stat
import sys
import tempfile
import threading
import time
from collections.abc import AsyncIterator, Awaitable, Callable
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Annotated, Any, Literal
from urllib.parse import urlsplit

import numpy as np
from fastapi import FastAPI, HTTPException, Query, Request, Response, WebSocket, WebSocketDisconnect
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from fastapi.staticfiles import StaticFiles
from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, StringConstraints

from robot_mem.contracts import (
    ALLOWED_CAMERAS,
    VERIFIER_SIGNALS,
    ScenarioName,
    SceneState,
    SkillResult,
    VerifierSignal,
)
from robot_mem.eval.ablation import run_phase3_ablation
from robot_mem.learning.residual_policy import (
    ResidualPolicyAdapter,
    _validate_dir_path,
)
from robot_mem.memory import (
    EpisodicMemoryStore,
    FailureDiagnostician,
    MemoryRetriever,
    validate_db_path,
)
from robot_mem.memory.recovery import (
    PendingConsolidation,
    consolidate_pending_patches,
    skill_applied_patch,
)
from robot_mem.memory.retriever import extract_spatial_relations
from robot_mem.memory.schema import EpisodeMemoryRecord, FailureDiagnosis, RetrievedPatch
from robot_mem.planner.providers import (
    GeminiProvider,
    GroqProvider,
    MlxVlmProvider,
    MockPlannerProvider,
    PlannerProvider,
    ProviderAuthError,
    ProviderConfigError,
    ProviderError,
    ProviderUnavailableError,
    _scrub_secrets,
    parse_multi_step_mission,
    parse_nl_goal,
)
from robot_mem.planner.scene_graph import build_scene_graph
from robot_mem.planner.system2 import (
    PlannerError,
    System2Planner,
    _sanitize_utf8_str,
    _sanitize_utf8_value,
)
from robot_mem.sim import SimAdapter
from robot_mem.sim.safety import SafetyGate

logger = logging.getLogger(__name__)

STUDIO_VERSION = "0.4.0"
STUDIO_CAMERA_WIDTH = 640
STUDIO_CAMERA_HEIGHT = 480
STUDIO_JPEG_QUALITY = 85
STUDIO_WRIST_WIDTH = 160
STUDIO_WRIST_HEIGHT = 120
STUDIO_WRIST_JPEG_QUALITY = 75
WRIST_CAMERA_NAME = "robot0_eye_in_hand"
STREAM_MIN_FRAME_INTERVAL_S = 0.05
STREAM_CALLBACK_EVERY = 3
STREAM_FRAME_QUEUE_MAXSIZE = 32
STREAM_DRAIN_INTERVAL_S = 0.025
MAX_FORCE_N = 120.0
ALLOWED_ARMS: tuple[str, ...] = ("arm0", "arm1", "arm2", "arm3")
ProviderName = Literal["mock", "gemini", "groq", "mlx_vlm"]
ALLOWED_PROVIDERS: tuple[ProviderName, ...] = ("mock", "gemini", "groq", "mlx_vlm")
ALL_SCENARIOS: tuple[ScenarioName, ...] = (
    "clean",
    "blocking_obstacle",
    "mid_reach_nudge",
    "slippery_grasp",
    "swapped_layout",
    "multi_object_clutter",
)
_LOCALHOST_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})
_ALLOWED_SEC_FETCH_SITES: frozenset[str] = frozenset({"same-origin", "same-site", "none"})
_SAFE_ARTIFACT_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$")
_ARTIFACT_MIME_TYPES: dict[str, str] = {
    ".png": "image/png",
    ".json": "application/json",
    ".csv": "text/csv; charset=utf-8",
    ".gif": "image/gif",
    ".mp4": "video/mp4",
}
_MAX_ARTIFACT_BYTES = 16 * 1024 * 1024  # 16 MiB
_STRICT_CONFIG = ConfigDict(extra="forbid", allow_inf_nan=False)

ArmName = Literal["arm0", "arm1", "arm2", "arm3"]
PerturbKind = Literal["nudge", "slip", "reset_friction"]


# ---------------------------------------------------------------------------
# Strict Pydantic API Models
# ---------------------------------------------------------------------------


def _is_mlx_vlm_installed() -> bool:
    try:
        return importlib.util.find_spec("mlx_vlm") is not None
    except (ImportError, ValueError):
        return False


def _detect_available_providers() -> dict[str, bool]:
    """Report which planner backends are configured without exposing any key values."""
    return {
        "mock": True,
        "gemini": bool(os.environ.get("GEMINI_API_KEY", "").strip()),
        "groq": bool(os.environ.get("GROQ_API_KEY", "").strip()),
        "mlx_vlm": _is_mlx_vlm_installed(),
    }


def _redact_secrets(text: str, *, max_len: int = 300) -> str:
    """Scrub env API keys and credential patterns BEFORE slicing to ``max_len``."""
    active_secrets = tuple(
        val
        for val in (
            os.environ.get("GEMINI_API_KEY", "").strip(),
            os.environ.get("GROQ_API_KEY", "").strip(),
        )
        if val
    )
    cleaned = _scrub_secrets(str(text), secrets=active_secrets)
    if len(cleaned) > max_len:
        return cleaned[:max_len]
    return cleaned


def _validate_provider_available(provider_name: ProviderName) -> None:
    available = _detect_available_providers()
    if available.get(provider_name, False):
        return
    if provider_name == "gemini":
        detail = (
            "Provider 'gemini' is not configured. Export GEMINI_API_KEY in the Studio process "
            "environment."
        )
    elif provider_name == "groq":
        detail = (
            "Provider 'groq' is not configured. Export GROQ_API_KEY in the Studio process "
            "environment."
        )
    elif provider_name == "mlx_vlm":
        detail = (
            "Provider 'mlx_vlm' is not available. Install optional package 'mlx-vlm' on Apple "
            "Silicon in the Studio process environment."
        )
    else:
        detail = f"Provider {provider_name!r} is not available."
    raise HTTPException(status_code=400, detail=detail)


def _build_planner_provider(provider_name: ProviderName) -> PlannerProvider:
    if provider_name == "mock":
        return MockPlannerProvider(naive_baseline=True)
    try:
        if provider_name == "gemini":
            return GeminiProvider()
        if provider_name == "groq":
            return GroqProvider()
        if provider_name == "mlx_vlm":
            return MlxVlmProvider()
    except ValueError as exc:
        raise HTTPException(
            status_code=400,
            detail=f"Provider '{provider_name}' configuration error: {_redact_secrets(str(exc))}",
        ) from exc
    raise HTTPException(status_code=400, detail=f"Unsupported provider {provider_name!r}.")


class ResetRequest(BaseModel):
    model_config = _STRICT_CONFIG

    scenario: ScenarioName | None = None
    seed: int | None = Field(default=None, ge=0, le=1_000_000)
    arm: ArmName | None = None
    camera: str | None = None
    target_object: str | None = None
    destination: str | None = None
    provider: ProviderName | None = None
    pip_wrist: bool | None = None


class CommandRequest(BaseModel):
    model_config = _STRICT_CONFIG

    instruction: Annotated[
        str,
        StringConstraints(strip_whitespace=True, min_length=1, max_length=512),
    ]
    arm: ArmName | None = None
    scenario: ScenarioName | None = None
    target_object: str | None = None
    destination: str | None = None
    max_steps: int = Field(default=8, ge=1, le=20)
    reset_first: bool = False
    provider: ProviderName | None = None
    pip_wrist: bool | None = None


class HealthResponse(BaseModel):
    model_config = _STRICT_CONFIG

    ok: bool
    version: str
    scenarios: list[ScenarioName]
    arms: list[ArmName]
    cameras: list[str]
    busy: bool
    ui_built: bool
    provider: ProviderName = "mock"
    available_providers: dict[str, bool] = Field(default_factory=_detect_available_providers)


class PerturbRequest(BaseModel):
    model_config = _STRICT_CONFIG

    kind: PerturbKind


class AblationRunRequest(BaseModel):
    model_config = _STRICT_CONFIG

    trials: int = Field(default=2, ge=1, le=10)
    train_timesteps: int = Field(default=128, ge=64, le=4096)
    scenarios: list[ScenarioName] | None = None


class SafetyTelemetry(BaseModel):
    model_config = _STRICT_CONFIG

    ee_force_norm: float
    max_force_n: float = MAX_FORCE_N
    gripper_width: float
    holding: str | None
    ee_xyz: list[float]
    violations_total: int
    zero_raw_torque_locked: bool = True


class DiagnosisRecord(BaseModel):
    model_config = _STRICT_CONFIG

    failure_stage: str
    root_cause: str
    verifier_signal: str
    patch_id: str
    patch_type: str
    param_delta: dict[str, float]
    symbolic_prefix: list[dict[str, Any]]


class StepRecord(BaseModel):
    model_config = _STRICT_CONFIG

    step_index: int
    skill_call: dict[str, Any] | None = None
    ok: bool
    status: str
    verifier_signal: str
    steps_taken: int
    duration_ms: float
    task_success: bool
    safety_error: dict[str, Any] | None = None
    diagnosis: dict[str, Any] | None = None
    reused_patch_ids: list[str] = Field(default_factory=list)
    provider_meta: dict[str, Any] = Field(default_factory=dict)
    residual_applied: bool = False


class StateResponse(BaseModel):
    model_config = _STRICT_CONFIG

    scenario: ScenarioName
    arm: ArmName
    camera: str
    seed: int
    trial: int
    running: bool
    target_object: str
    destination: str
    scene_state: dict[str, Any]
    scene_graph: dict[str, Any]
    safety: SafetyTelemetry
    steps: list[StepRecord]
    last_diagnosis: dict[str, Any] | None = None
    retrieved_patches: list[dict[str, Any]]
    frame_b64: str
    provider: ProviderName = "mock"
    available_providers: dict[str, bool] = Field(default_factory=_detect_available_providers)
    pip_wrist: bool = True
    wrist_frame_b64: str | None = None


class EpisodeTraceResponse(BaseModel):
    model_config = _STRICT_CONFIG

    ok: bool
    scenario: ScenarioName
    arm: ArmName
    seed: int
    trial: int
    instruction: str
    target_object: str
    destination: str
    task_success: bool
    first_try_success: bool
    had_failure: bool
    recovered_after_failure: bool
    steps_executed: int
    safety_violations: int
    reused_patch_ids: list[str]
    consolidated_patch_ids: list[str]
    residual_policy_applied_steps: int
    steps: list[StepRecord]
    state: StateResponse


class MemoryItem(BaseModel):
    model_config = _STRICT_CONFIG

    episode_id: str
    scenario: ScenarioName
    verifier_signal: str
    failed_skill_name: str
    root_cause: str
    patch_id: str
    patch_type: str
    param_delta: dict[str, float]
    symbolic_prefix: list[dict[str, Any]]
    uses: int
    success_rate_on_reuse: float
    updated_at: str


def _serialize_diagnosis(diag: FailureDiagnosis) -> dict[str, Any]:
    patch = diag.candidate_patch
    return DiagnosisRecord(
        failure_stage=str(diag.failure_stage),
        root_cause=str(diag.root_cause),
        verifier_signal=str(diag.verifier_signal),
        patch_id=str(patch.patch_id),
        patch_type=str(patch.patch_type),
        param_delta={str(k): float(v) for k, v in patch.param_delta.items()},
        symbolic_prefix=[dict(step) for step in patch.symbolic_prefix],
    ).model_dump()


def _serialize_memory_item(
    record_or_patch: EpisodeMemoryRecord | RetrievedPatch,
    *,
    updated_at: str = "",
) -> dict[str, Any]:
    patch = record_or_patch.recovery_patch
    resolved_updated = (
        record_or_patch.updated_at
        if isinstance(record_or_patch, EpisodeMemoryRecord)
        else updated_at
    )
    return MemoryItem(
        episode_id=record_or_patch.episode_id,
        scenario=record_or_patch.scenario,
        verifier_signal=str(record_or_patch.verifier_signal),
        failed_skill_name=record_or_patch.failed_skill_name,
        root_cause=record_or_patch.root_cause,
        patch_id=patch.patch_id,
        patch_type=patch.patch_type,
        param_delta={str(k): float(v) for k, v in patch.param_delta.items()},
        symbolic_prefix=[dict(step) for step in patch.symbolic_prefix],
        uses=int(record_or_patch.uses),
        success_rate_on_reuse=float(record_or_patch.success_rate_on_reuse),
        updated_at=resolved_updated,
    ).model_dump()


def _sanitize_json_safe(value: Any) -> Any:
    """Recursively sanitize lone surrogates and non-finite floats for safe JSON encoding."""
    if value is None or isinstance(value, (bool, int)):
        return value
    if isinstance(value, float):
        return value if math.isfinite(value) else str(value)
    if isinstance(value, str):
        return _sanitize_utf8_str(value)
    if isinstance(value, dict):
        return {
            (_sanitize_utf8_str(k) if isinstance(k, str) else str(k)): _sanitize_json_safe(v)
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_sanitize_json_safe(item) for item in value]
    return _sanitize_utf8_str(str(value))


# ---------------------------------------------------------------------------
# Security Helpers & Pure ASGI Middleware
# ---------------------------------------------------------------------------


def _allowed_hosts_for_port(port: int, *, allow_testserver: bool) -> frozenset[str]:
    hosts: set[str] = {
        f"127.0.0.1:{port}",
        f"localhost:{port}",
        f"[::1]:{port}",
        "127.0.0.1:5173",
        "localhost:5173",
        "[::1]:5173",
    }
    if port in (80, 443):
        hosts.update({"127.0.0.1", "localhost", "[::1]"})
    if allow_testserver:
        hosts.update({"testserver", f"testserver:{port}"})
    return frozenset(hosts)


def _allowed_cors_origins(port: int) -> list[str]:
    ports = sorted({port, 5173})
    origins: list[str] = []
    for p in ports:
        origins.append(f"http://127.0.0.1:{p}")
        origins.append(f"http://localhost:{p}")
        origins.append(f"http://[::1]:{p}")
    return origins


def _is_allowed_origin(raw_origin: str | None, *, active_port: int) -> bool:
    if not raw_origin:
        return False
    try:
        parts = urlsplit(raw_origin.strip())
    except ValueError:
        return False
    if parts.scheme.lower() != "http":
        return False
    if parts.username is not None or parts.password is not None:
        return False
    if parts.path not in ("", "/") or parts.query or parts.fragment:
        return False
    host = (parts.hostname or "").lower()
    if host not in _LOCALHOST_HOSTS:
        return False
    try:
        port = parts.port
    except ValueError:
        return False
    effective_port = port if port is not None else 80
    return effective_port in {active_port, 5173}


def _is_allowed_referer(raw_referer: str | None, *, active_port: int) -> bool:
    if not raw_referer:
        return False
    try:
        parts = urlsplit(raw_referer.strip())
    except ValueError:
        return False
    if parts.scheme.lower() != "http":
        return False
    if parts.username is not None or parts.password is not None:
        return False
    host = (parts.hostname or "").lower()
    if host not in _LOCALHOST_HOSTS:
        return False
    try:
        port = parts.port
    except ValueError:
        return False
    effective_port = port if port is not None else 80
    return effective_port in {active_port, 5173}


def _get_headers(scope: dict[str, Any], name: bytes) -> list[str]:
    target = name.lower()
    return [
        v.decode("latin-1").strip()
        for k, v in scope.get("headers", ())
        if k.lower() == target
    ]


def _get_header(scope: dict[str, Any], name: bytes) -> str | None:
    values = _get_headers(scope, name)
    return values[0] if values else None


async def _send_json_error(
    send: Callable[[dict[str, Any]], Awaitable[None]],
    status_code: int,
    detail: str,
) -> None:
    body = json.dumps({"detail": detail}).encode("utf-8")
    await send(
        {
            "type": "http.response.start",
            "status": status_code,
            "headers": [
                (b"content-type", b"application/json"),
                (b"content-length", str(len(body)).encode("ascii")),
                (b"x-content-type-options", b"nosniff"),
            ],
        }
    )
    await send({"type": "http.response.body", "body": body})


class LocalhostSecurityMiddleware:
    """Pure ASGI middleware enforcing localhost Host, Origin/CSRF, and WS Origin checks."""

    def __init__(
        self,
        app: Any,
        *,
        active_port: int,
        allow_testserver: bool = False,
    ) -> None:
        self.app = app
        self.active_port = active_port
        self.allowed_hosts = _allowed_hosts_for_port(
            active_port, allow_testserver=allow_testserver
        )

    async def __call__(
        self,
        scope: dict[str, Any],
        receive: Callable[[], Awaitable[dict[str, Any]]],
        send: Callable[[dict[str, Any]], Awaitable[None]],
    ) -> None:
        scope_type = scope.get("type")
        if scope_type not in ("http", "websocket"):
            await self.app(scope, receive, send)
            return

        host_vals = _get_headers(scope, b"host")
        if len(host_vals) != 1:
            if scope_type == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            else:
                await _send_json_error(send, 421, "Disallowed Host header")
            return
        host = host_vals[0].lower()
        if not host or host not in self.allowed_hosts:
            if scope_type == "websocket":
                await send({"type": "websocket.close", "code": 1008})
            else:
                await _send_json_error(send, 421, "Disallowed Host header")
            return

        if scope_type == "websocket":
            origin_vals = _get_headers(scope, b"origin")
            if len(origin_vals) != 1 or not _is_allowed_origin(
                origin_vals[0], active_port=self.active_port
            ):
                await send({"type": "websocket.close", "code": 1008})
                return
            await self.app(scope, receive, send)
            return

        method = str(scope.get("method", "GET")).upper()
        if method == "POST":
            sfs_vals = _get_headers(scope, b"sec-fetch-site")
            if len(sfs_vals) > 1 or (
                sfs_vals and sfs_vals[0].lower() not in _ALLOWED_SEC_FETCH_SITES
            ):
                await _send_json_error(send, 403, "Disallowed Sec-Fetch-Site header")
                return

            origin_vals = _get_headers(scope, b"origin")
            if len(origin_vals) > 1:
                await _send_json_error(send, 403, "Disallowed Origin header")
                return

            referer_vals = _get_headers(scope, b"referer")
            if len(referer_vals) > 1:
                await _send_json_error(send, 403, "Disallowed Referer header")
                return

            origin = origin_vals[0] if origin_vals else None
            referer = referer_vals[0] if referer_vals else None
            if origin is not None:
                if not _is_allowed_origin(origin, active_port=self.active_port):
                    await _send_json_error(send, 403, "Disallowed Origin header")
                    return
            elif referer is not None:
                if not _is_allowed_referer(referer, active_port=self.active_port):
                    await _send_json_error(send, 403, "Disallowed Referer header")
                    return

            ct_vals = _get_headers(scope, b"content-type")
            if len(ct_vals) > 1:
                await _send_json_error(send, 415, "Duplicate Content-Type header")
                return
            ct_raw = ct_vals[0] if ct_vals else None

            content_length_raw = _get_header(scope, b"content-length")
            transfer_encoding = _get_header(scope, b"transfer-encoding")
            has_body = bool(transfer_encoding) or (
                content_length_raw is not None
                and content_length_raw.isdigit()
                and int(content_length_raw) > 0
            )
            path = str(scope.get("path", ""))
            requires_json = has_body or ct_raw is not None or path in ("/api/command", "/api/perturb")
            if requires_json:
                media_type = (ct_raw or "").split(";", 1)[0].strip().lower()
                if media_type != "application/json":
                    await _send_json_error(
                        send, 415, "Content-Type must be application/json"
                    )
                    return

        await self.app(scope, receive, send)


# ---------------------------------------------------------------------------
# Artifact & Image Helpers
# ---------------------------------------------------------------------------


def _encode_rgb_to_jpeg_bytes(rgb: np.ndarray, *, quality: int = STUDIO_JPEG_QUALITY) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8), mode="RGB").save(
        buf, format="JPEG", quality=quality
    )
    return buf.getvalue()


def _encode_wrist_jpeg_bytes(
    rgb: np.ndarray,
    *,
    width: int = STUDIO_WRIST_WIDTH,
    height: int = STUDIO_WRIST_HEIGHT,
    quality: int = STUDIO_WRIST_JPEG_QUALITY,
) -> bytes:
    img = Image.fromarray(np.ascontiguousarray(rgb, dtype=np.uint8), mode="RGB")
    if img.size != (width, height):
        img = img.resize((width, height), Image.Resampling.BILINEAR)
    buf = io.BytesIO()
    img.save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def _read_safe_artifact(ablation_dir: Path, filename: str) -> tuple[bytes, str]:
    """Validate and read a single regular unlinked artifact strictly inside ``ablation_dir``."""
    if not isinstance(filename, str) or not _SAFE_ARTIFACT_RE.fullmatch(filename):
        raise HTTPException(status_code=400, detail="Invalid artifact filename")
    ext = Path(filename).suffix.lower()
    mime = _ARTIFACT_MIME_TYPES.get(ext)
    if mime is None:
        raise HTTPException(status_code=400, detail="Disallowed artifact extension")

    resolved_root = ablation_dir.resolve()
    candidate = resolved_root / filename
    if candidate.parent != resolved_root:
        raise HTTPException(status_code=400, detail="Invalid artifact path")

    try:
        lst = os.lstat(candidate)
    except FileNotFoundError as exc:
        raise HTTPException(status_code=404, detail="Artifact not found") from exc

    if stat.S_ISLNK(lst.st_mode) or not stat.S_ISREG(lst.st_mode) or lst.st_nlink != 1:
        raise HTTPException(status_code=403, detail="Refusing non-regular or linked artifact")

    resolved_file = candidate.resolve()
    try:
        resolved_file.relative_to(resolved_root)
    except ValueError as exc:
        raise HTTPException(status_code=403, detail="Artifact escapes ablation directory") from exc

    flags = os.O_RDONLY
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    if hasattr(os, "O_NONBLOCK"):
        flags |= os.O_NONBLOCK
    try:
        fd = os.open(str(candidate), flags)
    except OSError as exc:
        raise HTTPException(status_code=403, detail="Cannot safely open artifact") from exc

    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink != 1:
            raise HTTPException(status_code=403, detail="Refusing non-regular or linked artifact")
        if st.st_size > _MAX_ARTIFACT_BYTES:
            raise HTTPException(status_code=413, detail="Artifact exceeds 16 MiB cap")
        chunks: list[bytes] = []
        total = 0
        while True:
            chunk = os.read(fd, 65_536)
            if not chunk:
                break
            total += len(chunk)
            if total > _MAX_ARTIFACT_BYTES:
                raise HTTPException(status_code=413, detail="Artifact exceeds 16 MiB cap")
            chunks.append(chunk)
        return b"".join(chunks), mime
    finally:
        os.close(fd)


def _validate_scenario_goal(
    scenario: ScenarioName,
    target_object: str,
    destination: str,
    *,
    allow_cube_destination: bool = False,
) -> tuple[str, str]:
    if scenario == "multi_object_clutter":
        valid_targets = ("red_cube", "blue_cube", "green_cube")
        valid_dests = (
            ("bin", "sort_zone", "red_cube", "blue_cube", "green_cube")
            if allow_cube_destination
            else ("bin", "sort_zone")
        )
    else:
        valid_targets = ("red_cube",)
        valid_dests = ("bin",)
    if target_object not in valid_targets:
        raise HTTPException(
            status_code=400,
            detail=(
                f"target_object {target_object!r} is incompatible with scenario {scenario!r}; "
                f"allowed: {', '.join(valid_targets)}"
            ),
        )
    if destination not in valid_dests or destination == target_object:
        allowed_str = ", ".join(d for d in valid_dests if d != target_object)
        raise HTTPException(
            status_code=400,
            detail=(
                f"destination {destination!r} is incompatible with scenario {scenario!r} "
                f"and target_object {target_object!r}; allowed: {allowed_str}"
            ),
        )
    return target_object, destination


def _has_built_ui(ui_dist_dir: Path | None) -> bool:
    if ui_dist_dir is None:
        return False
    try:
        if ui_dist_dir.is_symlink() or not ui_dist_dir.is_dir():
            return False
        index_html = ui_dist_dir / "index.html"
        if index_html.is_symlink():
            return False
        st = os.lstat(index_html)
        if not stat.S_ISREG(st.st_mode):
            return False
        index_html.resolve().relative_to(ui_dist_dir.resolve())
        return True
    except (OSError, ValueError):
        return False


# ---------------------------------------------------------------------------
# Single-Owner MuJoCo Worker Functions (Main-Thread / Spawn / Thread-Affinity)
# ---------------------------------------------------------------------------

_PROC_ADAPTER: SimAdapter | None = None
_PROC_FRAME_QUEUE: Any = None


def _proc_ensure_adapter(scenario: ScenarioName) -> SimAdapter:
    global _PROC_ADAPTER
    if _PROC_ADAPTER is not None and _PROC_ADAPTER.scenario == scenario:
        return _PROC_ADAPTER
    if _PROC_ADAPTER is not None:
        try:
            _PROC_ADAPTER.close()
        finally:
            _PROC_ADAPTER = None
    _PROC_ADAPTER = SimAdapter(
        viewer=False,
        scenario=scenario,
        camera_height=STUDIO_CAMERA_HEIGHT,
        camera_width=STUDIO_CAMERA_WIDTH,
    )
    return _PROC_ADAPTER


def _proc_set_frame_queue(frame_queue: Any) -> None:
    global _PROC_FRAME_QUEUE
    _PROC_FRAME_QUEUE = frame_queue


def _proc_render_optional_wrist(
    adapter: SimAdapter,
    camera: str,
    pip_wrist: bool,
) -> bytes | None:
    if not pip_wrist or camera == WRIST_CAMERA_NAME:
        return None
    return _encode_wrist_jpeg_bytes(adapter.render_rgb(camera=WRIST_CAMERA_NAME))


def _proc_push_live_frame(
    camera: str,
    step_index: int,
    jpeg_bytes: bytes,
    wrist_jpeg_bytes: bytes | None = None,
) -> None:
    q = _PROC_FRAME_QUEUE
    if q is None:
        return
    item = ("frame", camera, int(step_index), jpeg_bytes, wrist_jpeg_bytes)
    try:
        q.put_nowait(item)
    except queue.Full:
        try:
            q.get_nowait()
        except queue.Empty:
            pass
        try:
            q.put_nowait(item)
        except queue.Full:
            pass


def _proc_reset(
    scenario: ScenarioName,
    seed: int,
    target_object: str,
    destination: str,
    camera: str,
    pip_wrist: bool = True,
) -> tuple[dict[str, Any], bytes, bytes | None]:
    adapter = _proc_ensure_adapter(scenario)
    st = adapter.reset(seed=seed, target_object=target_object, destination=destination)
    jpeg = _encode_rgb_to_jpeg_bytes(adapter.render_rgb(camera=camera))
    wrist_jpeg = _proc_render_optional_wrist(adapter, camera, pip_wrist)
    return st.model_dump(), jpeg, wrist_jpeg


def _proc_set_goal(
    target_object: str,
    destination: str,
    instruction: str | None,
    camera: str,
    pip_wrist: bool = True,
) -> tuple[dict[str, Any], bytes, bytes | None]:
    assert _PROC_ADAPTER is not None
    st = _PROC_ADAPTER.set_goal(
        target_object=target_object,
        destination=destination,
        instruction=instruction,
    )
    jpeg = _encode_rgb_to_jpeg_bytes(_PROC_ADAPTER.render_rgb(camera=camera))
    wrist_jpeg = _proc_render_optional_wrist(_PROC_ADAPTER, camera, pip_wrist)
    return st.model_dump(), jpeg, wrist_jpeg


def _proc_get_state(
    camera: str,
    pip_wrist: bool = True,
) -> tuple[dict[str, Any], bytes, bytes | None]:
    assert _PROC_ADAPTER is not None
    st = _PROC_ADAPTER.get_scene_state()
    jpeg = _encode_rgb_to_jpeg_bytes(_PROC_ADAPTER.render_rgb(camera=camera))
    wrist_jpeg = _proc_render_optional_wrist(_PROC_ADAPTER, camera, pip_wrist)
    return st.model_dump(), jpeg, wrist_jpeg


def _proc_render_jpeg(camera: str) -> bytes:
    assert _PROC_ADAPTER is not None
    return _encode_rgb_to_jpeg_bytes(_PROC_ADAPTER.render_rgb(camera=camera))


def _proc_render_rgb(camera: str) -> np.ndarray:
    assert _PROC_ADAPTER is not None
    return _PROC_ADAPTER.render_rgb(camera=camera)


def _proc_execute_skill(
    skill_call_dict: dict[str, Any],
    camera: str,
    step_index: int = 0,
    pip_wrist: bool = True,
) -> tuple[dict[str, Any], bytes, bytes | None]:
    assert _PROC_ADAPTER is not None
    last_emit = 0.0

    def _on_sim_tick(_tick: int) -> None:
        nonlocal last_emit
        if _PROC_ADAPTER is None or _PROC_FRAME_QUEUE is None:
            return
        now = time.monotonic()
        if last_emit != 0.0 and (now - last_emit) < STREAM_MIN_FRAME_INTERVAL_S:
            return
        last_emit = now
        try:
            rgb = _PROC_ADAPTER.render_rgb(camera=camera)
            jpeg_bytes = _encode_rgb_to_jpeg_bytes(rgb)
            wrist_bytes = _proc_render_optional_wrist(_PROC_ADAPTER, camera, pip_wrist)
            _proc_push_live_frame(camera, step_index, jpeg_bytes, wrist_bytes)
        except Exception:
            pass

    _PROC_ADAPTER.set_step_callback(_on_sim_tick, every=STREAM_CALLBACK_EVERY)
    try:
        res = _PROC_ADAPTER.execute_skill(skill_call_dict)
    finally:
        if _PROC_ADAPTER is not None:
            _PROC_ADAPTER.set_step_callback(None)
    jpeg = _encode_rgb_to_jpeg_bytes(_PROC_ADAPTER.render_rgb(camera=camera))
    wrist_jpeg = _proc_render_optional_wrist(_PROC_ADAPTER, camera, pip_wrist)
    return res.model_dump(), jpeg, wrist_jpeg


def _proc_perturb(
    kind: PerturbKind,
    camera: str,
    pip_wrist: bool = True,
) -> tuple[dict[str, Any], dict[str, Any], bytes, bytes | None]:
    assert _PROC_ADAPTER is not None
    outcome = _PROC_ADAPTER.inject_live_perturbation(kind)
    st = _PROC_ADAPTER.get_scene_state()
    jpeg = _encode_rgb_to_jpeg_bytes(_PROC_ADAPTER.render_rgb(camera=camera))
    wrist_jpeg = _proc_render_optional_wrist(_PROC_ADAPTER, camera, pip_wrist)
    return outcome, st.model_dump(), jpeg, wrist_jpeg


def _proc_close() -> None:
    global _PROC_ADAPTER
    if _PROC_ADAPTER is not None:
        try:
            _PROC_ADAPTER.close()
        finally:
            _PROC_ADAPTER = None


def _proc_run_ablation(
    ablation_dir_str: str,
    scenarios: tuple[ScenarioName, ...],
    trials: int,
    train_timesteps: int,
) -> dict[str, Any]:
    ablation_path = Path(ablation_dir_str)
    return asyncio.run(
        run_phase3_ablation(
            output_dir=ablation_path,
            scenarios=scenarios,
            trials=trials,
            train_timesteps=train_timesteps,
            rl_device="cpu",
            train_seed_start=1000,
            plot_dir=ablation_path,
            root_dir=ablation_path,
            generate_plots=True,
        )
    )


_WORKER_OPS: dict[str, Callable[..., Any]] = {
    "reset": _proc_reset,
    "set_goal": _proc_set_goal,
    "get_state": _proc_get_state,
    "render_jpeg": _proc_render_jpeg,
    "render_rgb": _proc_render_rgb,
    "execute_skill": _proc_execute_skill,
    "perturb": _proc_perturb,
    "close": _proc_close,
    "run_ablation": _proc_run_ablation,
}


def _spawn_worker_main(cmd_q: Any, res_q: Any, frame_q: Any) -> None:
    """Dedicated spawn worker process whose thread 0 owns macOS CGL MuJoCo rendering."""
    _proc_set_frame_queue(frame_q)
    try:
        while True:
            try:
                msg = cmd_q.get()
            except (EOFError, KeyboardInterrupt):
                break
            if not isinstance(msg, tuple) or len(msg) != 3:
                continue
            req_id, op_name, args = msg
            if op_name == "__shutdown__":
                try:
                    _proc_close()
                finally:
                    res_q.put((req_id, True, None))
                break
            fn = _WORKER_OPS.get(op_name)
            if fn is None:
                res_q.put((req_id, False, f"Unknown worker op: {op_name!r}"))
                continue
            try:
                out = fn(*args)
                res_q.put((req_id, True, out))
            except Exception as exc:
                res_q.put((req_id, False, f"{type(exc).__name__}: {exc}"))
    finally:
        _proc_close()
        _proc_set_frame_queue(None)


class _SpawnSimWorker:
    """Single-worker ``spawn`` process with a bounded live frame queue and clean shutdown."""

    def __init__(self) -> None:
        ctx = mp.get_context("spawn")
        self._cmd_q: Any = ctx.Queue()
        self._res_q: Any = ctx.Queue()
        self.frame_queue: Any = ctx.Queue(maxsize=STREAM_FRAME_QUEUE_MAXSIZE)
        self._ipc_executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mujoco-ipc")
        self._req_counter = 0
        self._call_lock = threading.Lock()
        self._closed = False
        self._proc = ctx.Process(
            target=_spawn_worker_main,
            args=(self._cmd_q, self._res_q, self.frame_queue),
            name="mujoco-studio-worker",
            daemon=False,
        )
        self._proc.start()

    def call_sync(self, op_name: str, *args: Any) -> Any:
        with self._call_lock:
            if self._closed or not self._proc.is_alive():
                raise RuntimeError("MuJoCo spawn worker process is not running")
            self._req_counter += 1
            req_id = self._req_counter
            self._cmd_q.put((req_id, op_name, args))
            while True:
                try:
                    resp_id, ok, payload = self._res_q.get(timeout=0.2)
                except queue.Empty:
                    if not self._proc.is_alive():
                        raise RuntimeError("MuJoCo spawn worker process exited unexpectedly")
                    continue
                if resp_id != req_id:
                    continue
                if not ok:
                    raise RuntimeError(str(payload))
                return payload

    async def call(self, op_name: str, *args: Any) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._ipc_executor, self.call_sync, op_name, *args)

    def close_sync(self) -> None:
        acquired = self._call_lock.acquire(timeout=5.0)
        try:
            if self._closed:
                return
            self._closed = True
            if self._proc.is_alive():
                if acquired:
                    self._req_counter += 1
                    req_id = self._req_counter
                    try:
                        self._cmd_q.put((req_id, "__shutdown__", ()))
                        try:
                            self._res_q.get(timeout=5.0)
                        except queue.Empty:
                            pass
                    except Exception:
                        pass
                    self._proc.join(timeout=5.0)
                if self._proc.is_alive():
                    self._proc.terminate()
                    self._proc.join(timeout=2.0)
                if self._proc.is_alive():
                    self._proc.kill()
                    self._proc.join(timeout=1.0)
        finally:
            if acquired:
                self._call_lock.release()
            self._ipc_executor.shutdown(wait=acquired, cancel_futures=not acquired)
            for q in (self._cmd_q, self._res_q, self.frame_queue):
                try:
                    q.close()
                    q.cancel_join_thread()
                except Exception:
                    pass


# ---------------------------------------------------------------------------
# Studio Runtime (Single-Thread / Spawn Affinity & WS Broadcaster)
# ---------------------------------------------------------------------------


def _is_patch_applicable(
    patch: RetrievedPatch,
    state: SceneState,
    *,
    target_object: str,
    stage_index: int,
    workspace_bounds: dict[str, list[float]],
) -> bool:
    """Return False when a push_aside patch targets a cleared/out-of-workspace obstacle or stage > 0."""
    prefix = patch.recovery_patch.symbolic_prefix or []
    for step in prefix:
        if not isinstance(step, dict) or step.get("skill") != "push_aside":
            continue
        if stage_index > 0:
            return False
        obs_name = step.get("target")
        if not isinstance(obs_name, str):
            return False
        obs = state.objects.get(obs_name)
        tgt = state.objects.get(target_object)
        if obs is None or not obs.movable or tgt is None:
            return False
        ox, oy = float(obs.pos_xyz[0]), float(obs.pos_xyz[1])
        tx, ty = float(tgt.pos_xyz[0]), float(tgt.pos_xyz[1])
        x_lo, x_hi = workspace_bounds["x"]
        y_lo, y_hi = workspace_bounds["y"]
        if ox < x_lo or ox > x_hi or oy < y_lo or oy > y_hi:
            return False
        obs_hx = 0.5 * float(obs.bbox_xyz[0])
        obs_hy = 0.5 * float(obs.bbox_xyz[1])
        tgt_hx = 0.5 * float(tgt.bbox_xyz[0])
        tgt_hy = 0.5 * float(tgt.bbox_xyz[1])
        if abs(ox - tx) > (obs_hx + tgt_hx + 0.03) or abs(oy - ty) > (obs_hy + tgt_hy + 0.03):
            return False
    return True


class _StudioRuntime:
    def __init__(
        self,
        *,
        default_scenario: ScenarioName,
        db_path: Path,
        ablation_dir: Path,
        policy_path: Path | None = None,
    ) -> None:
        self.scenario: ScenarioName = default_scenario
        self.arm: ArmName = "arm2"
        self.camera: str = "agentview"
        self.provider: ProviderName = "mock"
        self.pip_wrist: bool = True
        self.seed: int = 0
        self.trial: int = 0
        self.target_object: str = "red_cube"
        self.destination: str = "bin"
        self.violations_total: int = 0
        self.steps: list[StepRecord] = []
        self.last_diagnosis: dict[str, Any] | None = None
        self.retrieved_patches: list[dict[str, Any]] = []
        self._busy: bool = False
        self._op_lock = asyncio.Lock()
        self._ws_clients: set[WebSocket] = set()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="mujoco-studio")
        self._spawn_worker: _SpawnSimWorker | None = None
        self._frame_queue: Any = None
        self._sim_mode: Literal["main_thread", "thread_pool", "spawn_process"] = "thread_pool"

        self.db_path = validate_db_path(db_path)
        self.ablation_dir = _validate_dir_path(ablation_dir, create=True, label="ablation_dir")
        self._policy_path = policy_path
        self._residual_policy: ResidualPolicyAdapter | None = None
        self._safety_gate = SafetyGate()

        self._memory_store: EpisodicMemoryStore | None = None
        self._cached_state: StateResponse | None = None
        self._cached_jpeg: bytes = b""
        self._cached_jpeg_camera: str = self.camera
        self.latest_frame_b64: str = ""
        self.latest_wrist_frame_b64: str | None = None
        self._owns_temp_dir: Path | None = None

    @property
    def busy(self) -> bool:
        return self._busy or self._op_lock.locked()

    async def _run_db(self, fn: Callable[[], Any]) -> Any:
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, fn)

    async def _run_sim(self, op_name: str, *args: Any) -> Any:
        fn = _WORKER_OPS[op_name]
        if self._sim_mode == "main_thread":
            out = fn(*args)
            await asyncio.sleep(0)
            return out
        if self._sim_mode == "spawn_process":
            assert self._spawn_worker is not None
            return await self._spawn_worker.call(op_name, *args)
        loop = asyncio.get_running_loop()
        return await loop.run_in_executor(self._executor, fn, *args)

    def _clear_frame_queue(self) -> None:
        q = self._frame_queue
        if q is None:
            return
        for _ in range(STREAM_FRAME_QUEUE_MAXSIZE * 2):
            try:
                q.get_nowait()
            except queue.Empty:
                break

    async def _drain_frame_queue(self) -> int:
        q = self._frame_queue
        if q is None:
            return 0
        drained = 0
        for _ in range(64):
            try:
                item = q.get_nowait()
            except queue.Empty:
                break
            if not isinstance(item, tuple) or len(item) not in (4, 5) or item[0] != "frame":
                continue
            if len(item) == 5:
                _, cam, step_idx, jpeg_bytes, wrist_bytes = item
            else:
                _, cam, step_idx, jpeg_bytes = item
                wrist_bytes = None
            if not isinstance(jpeg_bytes, (bytes, bytearray)) or not jpeg_bytes:
                continue
            raw_bytes = bytes(jpeg_bytes)
            self._cached_jpeg = raw_bytes
            self._cached_jpeg_camera = str(cam)
            frame_b64 = base64.b64encode(raw_bytes).decode("ascii")
            self.latest_frame_b64 = frame_b64
            wrist_frame_b64: str | None = None
            if (
                self.pip_wrist
                and str(cam) != WRIST_CAMERA_NAME
                and isinstance(wrist_bytes, (bytes, bytearray))
                and wrist_bytes
            ):
                wrist_frame_b64 = base64.b64encode(bytes(wrist_bytes)).decode("ascii")
            self.latest_wrist_frame_b64 = wrist_frame_b64
            if self._cached_state is not None:
                self._cached_state = self._cached_state.model_copy(
                    update={
                        "frame_b64": frame_b64,
                        "wrist_frame_b64": wrist_frame_b64,
                    }
                )
            await self.broadcast(
                "frame",
                {
                    "camera": str(cam),
                    "frame_b64": frame_b64,
                    "wrist_frame_b64": wrist_frame_b64,
                    "step_index": int(step_idx),
                },
            )
            drained += 1
        return drained

    async def _execute_skill_with_streaming(
        self,
        call_dict: dict[str, Any],
        *,
        step_index: int,
    ) -> tuple[dict[str, Any], bytes, bytes | None]:
        self._clear_frame_queue()

        async def _pump_frames() -> None:
            while True:
                await asyncio.sleep(STREAM_DRAIN_INTERVAL_S)
                await self._drain_frame_queue()

        pump_task = asyncio.create_task(_pump_frames())
        try:
            return await self._run_sim(
                "execute_skill", call_dict, self.camera, step_index, self.pip_wrist
            )
        finally:
            pump_task.cancel()
            try:
                await pump_task
            except asyncio.CancelledError:
                pass
            await self._drain_frame_queue()

    def _ensure_store_sync(self) -> EpisodicMemoryStore:
        if self._memory_store is None:
            self._memory_store = EpisodicMemoryStore(self.db_path)
        return self._memory_store

    def _make_snapshot(
        self,
        scene_state: SceneState,
        jpeg_bytes: bytes,
        *,
        running: bool,
        wrist_jpeg_bytes: bytes | None = None,
    ) -> StateResponse:
        self._cached_jpeg = jpeg_bytes
        self._cached_jpeg_camera = self.camera
        frame_b64 = base64.b64encode(jpeg_bytes).decode("ascii")
        self.latest_frame_b64 = frame_b64
        wrist_frame_b64: str | None = None
        if (
            self.pip_wrist
            and self.camera != WRIST_CAMERA_NAME
            and wrist_jpeg_bytes
        ):
            wrist_frame_b64 = base64.b64encode(wrist_jpeg_bytes).decode("ascii")
        self.latest_wrist_frame_b64 = wrist_frame_b64
        sg = build_scene_graph(scene_state)
        safety = SafetyTelemetry(
            ee_force_norm=float(scene_state.robot.ee_force_norm),
            max_force_n=MAX_FORCE_N,
            gripper_width=float(scene_state.robot.gripper_width),
            holding=scene_state.robot.holding,
            ee_xyz=[float(c) for c in scene_state.robot.ee_xyz],
            violations_total=self.violations_total,
            zero_raw_torque_locked=True,
        )
        snap = StateResponse(
            scenario=self.scenario,
            arm=self.arm,
            camera=self.camera,
            seed=self.seed,
            trial=self.trial,
            running=running,
            target_object=self.target_object,
            destination=self.destination,
            scene_state=scene_state.model_dump(),
            scene_graph=sg,
            safety=safety,
            steps=list(self.steps),
            last_diagnosis=self.last_diagnosis,
            retrieved_patches=list(self.retrieved_patches),
            frame_b64=frame_b64,
            provider=self.provider,
            available_providers=_detect_available_providers(),
            pip_wrist=self.pip_wrist,
            wrist_frame_b64=wrist_frame_b64,
        )
        self._cached_state = snap
        return snap

    async def startup(self) -> None:
        if sys.platform == "darwin":
            self._sim_mode = "spawn_process"
            self._spawn_worker = _SpawnSimWorker()
            self._frame_queue = self._spawn_worker.frame_queue
        else:
            self._sim_mode = "thread_pool"
            self._frame_queue = queue.Queue(maxsize=STREAM_FRAME_QUEUE_MAXSIZE)
            await self._run_db(lambda: _proc_set_frame_queue(self._frame_queue))

        def _init_db() -> None:
            self._ensure_store_sync()
            if self._policy_path is not None:
                self._residual_policy = ResidualPolicyAdapter.load(self._policy_path, device="cpu")

        await self._run_db(_init_db)
        st_dict, jpeg, wrist_jpeg = await self._run_sim(
            "reset",
            self.scenario,
            self.seed,
            self.target_object,
            self.destination,
            self.camera,
            self.pip_wrist,
        )
        self._make_snapshot(
            SceneState.model_validate(st_dict),
            jpeg,
            running=False,
            wrist_jpeg_bytes=wrist_jpeg,
        )

    async def shutdown(self) -> None:
        try:
            try:
                if self._sim_mode != "spawn_process":
                    await self._run_sim("close")
            except Exception:
                pass

            def _close_db() -> None:
                if self._sim_mode == "thread_pool":
                    _proc_set_frame_queue(None)
                if self._memory_store is not None:
                    try:
                        self._memory_store.close()
                    finally:
                        self._memory_store = None

            await self._run_db(_close_db)
        finally:
            if self._spawn_worker is not None:
                self._spawn_worker.close_sync()
                self._spawn_worker = None
            self._frame_queue = None
            self._executor.shutdown(wait=True)
            if self._owns_temp_dir is not None:
                shutil.rmtree(self._owns_temp_dir, ignore_errors=True)

    async def broadcast(self, event_type: str, payload: Any) -> None:
        if not self._ws_clients:
            return
        message = {"type": event_type, "payload": payload}
        dead: list[WebSocket] = []
        for ws in list(self._ws_clients):
            try:
                await ws.send_json(message)
            except Exception:
                dead.append(ws)
        for ws in dead:
            self._ws_clients.discard(ws)

    def _check_not_busy(self) -> None:
        if self.busy:
            raise HTTPException(
                status_code=409,
                detail="Simulator is busy executing another operation",
            )

    async def get_state(self) -> StateResponse:
        if self._cached_state is not None:
            return self._cached_state.model_copy(
                update={"available_providers": _detect_available_providers()}
            )
        st_dict, jpeg, wrist_jpeg = await self._run_sim("get_state", self.camera, self.pip_wrist)
        return self._make_snapshot(
            SceneState.model_validate(st_dict),
            jpeg,
            running=self._busy,
            wrist_jpeg_bytes=wrist_jpeg,
        )

    async def get_frame_jpeg(self, camera: str) -> tuple[bytes, str]:
        if camera not in ALLOWED_CAMERAS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid camera {camera!r}; choose from {', '.join(ALLOWED_CAMERAS)}",
            )
        if self.busy and self._cached_jpeg:
            return self._cached_jpeg, (self._cached_jpeg_camera or self.camera)
        return await self._run_sim("render_jpeg", camera), camera

    async def reset(self, req: ResetRequest) -> StateResponse:
        self._check_not_busy()
        next_scenario: ScenarioName = req.scenario or self.scenario
        next_camera = req.camera or self.camera
        if next_camera not in ALLOWED_CAMERAS:
            raise HTTPException(
                status_code=400,
                detail=f"Invalid camera {next_camera!r}; choose from {', '.join(ALLOWED_CAMERAS)}",
            )
        next_target = (
            req.target_object
            if req.target_object is not None
            else (self.target_object if next_scenario == "multi_object_clutter" else "red_cube")
        )
        next_dest = (
            req.destination
            if req.destination is not None
            else (
                self.destination
                if next_scenario == "multi_object_clutter"
                and self.destination in ("bin", "sort_zone")
                else "bin"
            )
        )
        next_provider: ProviderName = req.provider if req.provider is not None else self.provider
        _validate_provider_available(next_provider)
        _build_planner_provider(next_provider)
        next_pip_wrist = bool(req.pip_wrist) if req.pip_wrist is not None else self.pip_wrist
        _validate_scenario_goal(next_scenario, next_target, next_dest)

        async with self._op_lock:
            self._busy = True
            try:
                self.scenario = next_scenario
                if req.seed is not None:
                    self.seed = int(req.seed)
                if req.arm is not None:
                    self.arm = req.arm
                self.provider = next_provider
                self.pip_wrist = next_pip_wrist
                self.camera = next_camera
                self.target_object = next_target
                self.destination = next_dest
                self.steps = []
                self.last_diagnosis = None
                self.retrieved_patches = []

                st_dict, jpeg, wrist_jpeg = await self._run_sim(
                    "reset",
                    self.scenario,
                    self.seed,
                    self.target_object,
                    self.destination,
                    self.camera,
                    self.pip_wrist,
                )
                snap = self._make_snapshot(
                    SceneState.model_validate(st_dict),
                    jpeg,
                    running=False,
                    wrist_jpeg_bytes=wrist_jpeg,
                )
            finally:
                self._busy = False

        await self.broadcast("state", snap.model_dump())
        return snap

    async def perturb(self, req: PerturbRequest) -> dict[str, Any]:
        self._check_not_busy()
        async with self._op_lock:
            self._busy = True
            try:
                outcome, st_dict, jpeg, wrist_jpeg = await self._run_sim(
                    "perturb", req.kind, self.camera, self.pip_wrist
                )
                snap = self._make_snapshot(
                    SceneState.model_validate(st_dict),
                    jpeg,
                    running=False,
                    wrist_jpeg_bytes=wrist_jpeg,
                )
            finally:
                self._busy = False

        await self.broadcast("state", snap.model_dump())
        return {
            "ok": bool(outcome.get("ok", False)),
            "kind": str(outcome.get("kind", req.kind)),
            "target_object": str(outcome.get("target_object", self.target_object)),
            "detail": str(outcome.get("detail", "")),
            "state": snap.model_dump(),
        }

    async def list_memory(self, query: str | None = None) -> dict[str, Any]:
        q = (query or "").strip().lower()

        def _query() -> list[dict[str, Any]]:
            store = self._ensure_store_sync()
            records = store.list_verified_candidates()
            items: list[dict[str, Any]] = []
            for rec in records:
                item = _serialize_memory_item(rec)
                if q:
                    hay = " ".join(
                        (
                            item["episode_id"],
                            item["scenario"],
                            item["verifier_signal"],
                            item["failed_skill_name"],
                            item["root_cause"],
                            item["patch_id"],
                        )
                    ).lower()
                    if q not in hay:
                        continue
                items.append(item)
            return items

        patches = await self._run_db(_query)
        return {"count": len(patches), "patches": patches}

    async def reset_memory(self) -> dict[str, Any]:
        self._check_not_busy()
        async with self._op_lock:
            self._busy = True
            try:
                def _do_clear() -> int:
                    store = self._ensure_store_sync()
                    cleared = store.count_episodes()
                    store.close()
                    self._memory_store = None
                    for suffix in ("", "-wal", "-shm", "-journal"):
                        p = Path(f"{self.db_path}{suffix}")
                        if p.exists():
                            p.unlink()
                    self._memory_store = EpisodicMemoryStore(self.db_path)
                    return cleared

                cleared = await self._run_db(_do_clear)
                self.retrieved_patches = []
                st_dict, jpeg, wrist_jpeg = await self._run_sim(
                    "get_state", self.camera, self.pip_wrist
                )
                snap = self._make_snapshot(
                    SceneState.model_validate(st_dict),
                    jpeg,
                    running=False,
                    wrist_jpeg_bytes=wrist_jpeg,
                )
            finally:
                self._busy = False

        await self.broadcast("state", snap.model_dump())
        return {"ok": True, "cleared": cleared}

    async def run_command(self, req: CommandRequest) -> EpisodeTraceResponse:
        self._check_not_busy()
        target_provider: ProviderName = (
            req.provider if req.provider is not None else self.provider
        )
        _validate_provider_available(target_provider)
        next_pip_wrist = bool(req.pip_wrist) if req.pip_wrist is not None else self.pip_wrist

        mission_stages = parse_multi_step_mission(req.instruction)
        is_multi_step = mission_stages is not None
        if is_multi_step:
            assert mission_stages is not None
            if req.scenario is not None and req.scenario != "multi_object_clutter":
                raise HTTPException(
                    status_code=400,
                    detail=(
                        "Multi-step missions require scenario 'multi_object_clutter', "
                        f"got {req.scenario!r}"
                    ),
                )
            target_scenario: ScenarioName = "multi_object_clutter"
            stages: list[tuple[str, str]] = list(mission_stages)
            for st_target, st_dest in stages:
                _validate_scenario_goal(
                    target_scenario,
                    st_target,
                    st_dest,
                    allow_cube_destination=True,
                )
            if req.target_object is not None or req.destination is not None:
                val_target = (
                    req.target_object if req.target_object is not None else stages[0][0]
                )
                val_dest = req.destination if req.destination is not None else stages[0][1]
                _validate_scenario_goal(
                    target_scenario,
                    val_target,
                    val_dest,
                    allow_cube_destination=True,
                )
            should_reset = bool(req.reset_first) or (target_scenario != self.scenario)
        else:
            target_scenario = req.scenario or self.scenario
            nl_target, nl_dest = parse_nl_goal(req.instruction)
            chosen_target = (
                req.target_object
                or nl_target
                or (
                    self.target_object
                    if target_scenario == "multi_object_clutter"
                    else "red_cube"
                )
            )
            fallback_dest = (
                self.destination
                if target_scenario == "multi_object_clutter"
                and self.destination in ("bin", "sort_zone")
                else "bin"
            )
            chosen_dest = req.destination or nl_dest or fallback_dest
            if (
                req.destination is None
                and nl_dest is None
                and chosen_dest == chosen_target
            ):
                chosen_dest = "bin"
            _validate_scenario_goal(
                target_scenario,
                chosen_target,
                chosen_dest,
                allow_cube_destination=True,
            )
            stages = [(chosen_target, chosen_dest)]
            should_reset = bool(req.reset_first) or (
                req.scenario is not None and req.scenario != self.scenario
            )

        # Assign non-overlapping side-by-side X slots when a multi-step mission places
        # multiple cubes into the same static zone (e.g. red_cube + green_cube into bin).
        stage_slot_offsets: list[float | None] = [None] * len(stages)
        if is_multi_step:
            zone_indices: dict[str, list[int]] = {}
            for idx, (_, st_dest) in enumerate(stages):
                if st_dest in ("bin", "sort_zone"):
                    zone_indices.setdefault(st_dest, []).append(idx)
            for idxs in zone_indices.values():
                count = len(idxs)
                if count >= 2:
                    for pos, stage_i in enumerate(idxs):
                        frac = (pos / (count - 1)) * 2.0 - 1.0  # -1.0 .. +1.0
                        stage_slot_offsets[stage_i] = round(0.032 * frac, 4)

        provider = _build_planner_provider(target_provider)
        target_arm: ArmName = req.arm or self.arm
        use_memory = target_arm in ("arm2", "arm3")
        use_reflect = target_arm in ("arm1", "arm2", "arm3")
        use_residual = target_arm == "arm3" and self._residual_policy is not None

        prev_scenario = self.scenario
        prev_arm = self.arm
        prev_provider = self.provider
        prev_pip_wrist = self.pip_wrist
        prev_target = self.target_object
        prev_dest = self.destination
        prev_instruction: str | None = None
        if self._cached_state is not None:
            raw_goal = self._cached_state.scene_state.get("goal")
            if isinstance(raw_goal, dict) and isinstance(raw_goal.get("instruction"), str):
                prev_instruction = raw_goal["instruction"]
        prev_trial = self.trial
        prev_steps = list(self.steps)
        prev_last_diagnosis = self.last_diagnosis
        prev_retrieved_patches = list(self.retrieved_patches)

        async with self._op_lock:
            self._busy = True
            try:
                self.scenario = target_scenario
                self.arm = target_arm
                self.provider = target_provider
                self.pip_wrist = next_pip_wrist
                first_target, first_dest = stages[0]
                self.target_object = first_target
                self.destination = first_dest
                self.trial += 1
                self.steps = []
                self.last_diagnosis = None
                self.retrieved_patches = []

                planner = System2Planner(provider=provider)
                diagnostician = FailureDiagnostician() if use_reflect else None

                all_history: list[SkillResult] = []
                all_shown_patch_ids: list[str] = []
                all_consolidated_ids: list[str] = []
                had_failure = False
                overall_success = True
                episode_violations = 0
                residual_applied_steps = 0
                episode_error: str | None = None
                global_step_idx = 0

                if should_reset:
                    reset_dest = first_dest if first_dest in ("bin", "sort_zone") else "bin"
                    st_dict, init_jpeg, init_wrist_jpeg = await self._run_sim(
                        "reset",
                        self.scenario,
                        self.seed,
                        first_target,
                        reset_dest,
                        self.camera,
                        self.pip_wrist,
                    )
                    if reset_dest != first_dest:
                        stage0_inst = None if is_multi_step else req.instruction
                        st_dict, init_jpeg, init_wrist_jpeg = await self._run_sim(
                            "set_goal",
                            first_target,
                            first_dest,
                            stage0_inst,
                            self.camera,
                            self.pip_wrist,
                        )
                else:
                    stage0_inst = None if is_multi_step else req.instruction
                    st_dict, init_jpeg, init_wrist_jpeg = await self._run_sim(
                        "set_goal",
                        first_target,
                        first_dest,
                        stage0_inst,
                        self.camera,
                        self.pip_wrist,
                    )
                state = SceneState.model_validate(st_dict)
                current_jpeg = init_jpeg
                current_wrist_jpeg = init_wrist_jpeg

                for stage_i, (stage_target, stage_dest) in enumerate(stages):
                    self.target_object = stage_target
                    self.destination = stage_dest
                    slot_offset_x = stage_slot_offsets[stage_i]

                    if stage_i > 0:
                        st_dict, init_jpeg, init_wrist_jpeg = await self._run_sim(
                            "set_goal",
                            stage_target,
                            stage_dest,
                            None,
                            self.camera,
                            self.pip_wrist,
                        )
                        state = SceneState.model_validate(st_dict)
                        current_jpeg = init_jpeg
                        current_wrist_jpeg = init_wrist_jpeg

                    proactive_patches: list[RetrievedPatch] = []
                    updated_at_map: dict[str, str] = {}
                    # Only run proactive retrieval on Stage 0 so Stage 1+ never replays
                    # a cleared obstacle patch against an unblocked cube.
                    if use_memory and stage_i == 0 and not state.goal.success:
                        init_sg = build_scene_graph(state)

                        def _proactive() -> tuple[list[RetrievedPatch], dict[str, str]]:
                            store = self._ensure_store_sync()
                            patches_found = MemoryRetriever(store).retrieve(
                                init_sg,
                                scenario=self.scenario,
                                top_k=3,
                            )
                            ts_map = {
                                rec.episode_id: rec.updated_at
                                for rec in store.list_verified_candidates(scenario=self.scenario)
                            }
                            return patches_found, ts_map

                        proactive_patches, ts_map = await self._run_db(_proactive)
                        updated_at_map.update(ts_map)
                        proactive_patches = [
                            p
                            for p in proactive_patches
                            if _is_patch_applicable(
                                p,
                                state,
                                target_object=stage_target,
                                stage_index=stage_i,
                                workspace_bounds=self._safety_gate.workspace_bounds,
                            )
                        ]
                    self.retrieved_patches = [
                        _serialize_memory_item(
                            p, updated_at=updated_at_map.get(p.episode_id, "")
                        )
                        for p in proactive_patches
                    ]
                    init_snap = self._make_snapshot(
                        state,
                        init_jpeg,
                        running=True,
                        wrist_jpeg_bytes=init_wrist_jpeg,
                    )
                    await self.broadcast("state", init_snap.model_dump())

                    history: list[SkillResult] = []
                    last_error = None
                    last_verifier_signal = "ok"
                    stage_success = bool(state.goal.success)

                    active_patches: list[RetrievedPatch] = list(proactive_patches)
                    retrieved_patch_map: dict[str, RetrievedPatch] = {
                        p.episode_id: p for p in proactive_patches
                    }
                    shown_patch_ids: list[str] = []
                    applied_patch_ids: set[str] = set()
                    reuse_outcomes: dict[str, bool] = {}
                    failed_reused_ids: set[str] = set()
                    pending_consolidations: list[PendingConsolidation] = []

                    for stage_step_idx in range(req.max_steps):
                        if state.goal.success:
                            stage_success = True
                            break

                        image_rgb: np.ndarray | None = None
                        if target_provider != "mock":
                            image_rgb = await self._run_sim("render_rgb", "agentview")

                        try:
                            skill_call, raw_meta = await planner.plan_next(
                                state,
                                history,
                                last_error=last_error,
                                image_rgb=image_rgb,
                                retrieved_patches=active_patches if active_patches else None,
                            )
                        except ProviderError as exc:
                            safe_detail = _redact_secrets(str(exc))
                            http_status = (
                                400
                                if isinstance(exc, (ProviderAuthError, ProviderConfigError))
                                else 503
                            )
                            if global_step_idx == 0:
                                restored_sim = False
                                try:
                                    if should_reset:
                                        prev_reset_dest = (
                                            prev_dest
                                            if prev_dest in ("bin", "sort_zone")
                                            else "bin"
                                        )
                                        r_st, r_jpeg, r_wrist_jpeg = await self._run_sim(
                                            "reset",
                                            prev_scenario,
                                            self.seed,
                                            prev_target,
                                            prev_reset_dest,
                                            self.camera,
                                            prev_pip_wrist,
                                        )
                                        if prev_reset_dest != prev_dest:
                                            r_st, r_jpeg, r_wrist_jpeg = await self._run_sim(
                                                "set_goal",
                                                prev_target,
                                                prev_dest,
                                                prev_instruction,
                                                self.camera,
                                                prev_pip_wrist,
                                            )
                                    else:
                                        r_st, r_jpeg, r_wrist_jpeg = await self._run_sim(
                                            "set_goal",
                                            prev_target,
                                            prev_dest,
                                            prev_instruction,
                                            self.camera,
                                            prev_pip_wrist,
                                        )
                                    state = SceneState.model_validate(r_st)
                                    current_jpeg = r_jpeg
                                    current_wrist_jpeg = r_wrist_jpeg
                                    restored_sim = True
                                except Exception as restore_exc:
                                    logger.warning(
                                        "studio_step0_rollback_failed detail=%s",
                                        _redact_secrets(str(restore_exc)),
                                    )
                                self.provider = prev_provider
                                self.trial = prev_trial
                                self.steps = prev_steps
                                self.last_diagnosis = prev_last_diagnosis
                                self.retrieved_patches = prev_retrieved_patches
                                if restored_sim:
                                    self.scenario = prev_scenario
                                    self.arm = prev_arm
                                    self.pip_wrist = prev_pip_wrist
                                    self.target_object = prev_target
                                    self.destination = prev_dest
                            err_snap = self._make_snapshot(
                                state,
                                current_jpeg,
                                running=False,
                                wrist_jpeg_bytes=current_wrist_jpeg,
                            )
                            await self.broadcast("error", {"detail": safe_detail})
                            await self.broadcast("state", err_snap.model_dump())
                            raise HTTPException(
                                status_code=http_status, detail=safe_detail
                            ) from exc
                        except PlannerError as exc:
                            episode_error = _redact_secrets(str(exc))
                            await self.broadcast("error", {"detail": episode_error})
                            break

                        step_meta = _sanitize_utf8_value(raw_meta) if raw_meta else {}

                        for p in active_patches:
                            if (
                                p.episode_id in retrieved_patch_map
                                and p.episode_id not in shown_patch_ids
                            ):
                                shown_patch_ids.append(p.episode_id)

                        base_call_dict = skill_call.model_dump()
                        sg_before = build_scene_graph(state)
                        call_to_run = skill_call
                        step_residual_applied = False
                        if use_residual and self._residual_policy is not None:
                            try:
                                call_to_run = self._residual_policy.refine_skill_call(
                                    skill_call,
                                    state,
                                    scene_graph=sg_before,
                                    last_verifier_signal=last_verifier_signal,
                                    step_index=stage_step_idx,
                                    max_steps=req.max_steps,
                                    safety_gate=self._safety_gate,
                                )
                                residual_applied_steps += 1
                                step_residual_applied = True
                            except ValueError:
                                pass

                        call_dict = call_to_run.model_dump()
                        if (
                            slot_offset_x is not None
                            and call_dict.get("skill") == "place"
                            and call_dict.get("destination") == stage_dest
                            and call_dict.get("target_xyz") is None
                            and stage_dest in state.objects
                        ):
                            dest_obj = state.objects[stage_dest]
                            dest_top_z = float(dest_obj.pos_xyz[2]) + 0.5 * float(
                                dest_obj.bbox_xyz[2]
                            )
                            call_dict["target_xyz"] = [
                                float(dest_obj.pos_xyz[0]) + slot_offset_x,
                                float(dest_obj.pos_xyz[1]),
                                dest_top_z,
                            ]

                        res_dict, step_jpeg, step_wrist_jpeg = (
                            await self._execute_skill_with_streaming(
                                call_dict, step_index=global_step_idx
                            )
                        )
                        current_jpeg = step_jpeg
                        current_wrist_jpeg = step_wrist_jpeg
                        result = SkillResult.model_validate(res_dict)
                        history.append(result)
                        all_history.append(result)
                        last_verifier_signal = str(result.verifier_signal)

                        for pending_item in pending_consolidations:
                            cand_patch = pending_item.diagnosis.candidate_patch
                            matched_call = (
                                call_dict
                                if skill_applied_patch(call_dict, cand_patch)
                                else (
                                    base_call_dict
                                    if use_residual
                                    and skill_applied_patch(base_call_dict, cand_patch)
                                    else call_dict
                                )
                            )
                            pending_item.post_diagnosis_skills.append(
                                (matched_call, bool(result.ok))
                            )
                            if result.ok and skill_applied_patch(matched_call, cand_patch):
                                pending_item.effect_verified = True

                        for p in active_patches:
                            if p.episode_id in retrieved_patch_map and (
                                skill_applied_patch(call_dict, p.recovery_patch)
                                or (
                                    use_residual
                                    and skill_applied_patch(base_call_dict, p.recovery_patch)
                                )
                            ):
                                applied_patch_ids.add(p.episode_id)

                        if (
                            result.status == "REJECTED_BY_SAFETY"
                            or result.safety_error is not None
                        ):
                            episode_violations += 1
                            self.violations_total += 1
                        if not result.ok:
                            had_failure = True
                            last_error = result.safety_error
                        else:
                            last_error = None

                        step_diag: dict[str, Any] | None = None
                        if not result.ok:
                            sig_raw = result.verifier_signal
                            sig: VerifierSignal = (
                                sig_raw
                                if sig_raw in VERIFIER_SIGNALS
                                else "runtime_exception"  # type: ignore[assignment]
                            )
                            for p in active_patches:
                                if (
                                    p.episode_id in retrieved_patch_map
                                    and p.episode_id in applied_patch_ids
                                    and (
                                        p.verifier_signal == sig
                                        or result.status == "REJECTED_BY_SAFETY"
                                    )
                                    and p.episode_id not in failed_reused_ids
                                ):
                                    reuse_outcomes[p.episode_id] = False
                                    failed_reused_ids.add(p.episode_id)
                            if failed_reused_ids:
                                active_patches = [
                                    p
                                    for p in active_patches
                                    if p.episode_id not in failed_reused_ids
                                ]

                            post_sg = build_scene_graph(result.state_after)
                            recovered: list[RetrievedPatch] = []
                            if use_memory:
                                def _reactive_retrieve() -> tuple[
                                    list[RetrievedPatch], dict[str, str]
                                ]:
                                    store = self._ensure_store_sync()
                                    found = MemoryRetriever(store).retrieve(
                                        post_sg,
                                        scenario=self.scenario,
                                        skill_name=call_to_run.skill,
                                        verifier_signal=sig,
                                        top_k=3,
                                    )
                                    ts_map = {
                                        rec.episode_id: rec.updated_at
                                        for rec in store.list_verified_candidates(
                                            scenario=self.scenario
                                        )
                                    }
                                    return found, ts_map

                                cands, reactive_ts_map = await self._run_db(_reactive_retrieve)
                                updated_at_map.update(reactive_ts_map)
                                recovered = [
                                    c
                                    for c in cands
                                    if c.episode_id not in failed_reused_ids
                                    and _is_patch_applicable(
                                        c,
                                        result.state_after,
                                        target_object=stage_target,
                                        stage_index=stage_i,
                                        workspace_bounds=self._safety_gate.workspace_bounds,
                                    )
                                ]

                            if recovered:
                                active_patches = recovered
                                for p in recovered:
                                    retrieved_patch_map[p.episode_id] = p
                            elif diagnostician is not None:
                                diag = diagnostician.diagnose(
                                    post_sg,
                                    scenario=self.scenario,
                                    failed_skill=call_to_run,
                                    verifier_signal=sig,
                                    safety_error=result.safety_error,
                                )
                                if diag is not None:
                                    step_diag = _serialize_diagnosis(diag)
                                    self.last_diagnosis = step_diag
                                    updated_at_map[diag.candidate_patch.patch_id] = (
                                        datetime.now(timezone.utc).isoformat()
                                    )
                                    pending_consolidations.append(
                                        PendingConsolidation(
                                            scenario=self.scenario,
                                            task_name=f"{self.scenario}_pick_place",
                                            instruction=result.state_after.goal.instruction,
                                            object_tags=sorted(post_sg.get("objects", {}).keys()),
                                            spatial_relations=extract_spatial_relations(post_sg),
                                            failed_skill_name=call_to_run.skill,
                                            failed_skill_args=call_dict,
                                            diagnosis=diag,
                                        )
                                    )
                                    active_patches = [
                                        RetrievedPatch(
                                            episode_id=diag.candidate_patch.patch_id,
                                            scenario=self.scenario,
                                            verifier_signal=diag.verifier_signal,
                                            failed_skill_name=call_to_run.skill,
                                            root_cause=diag.root_cause,
                                            recovery_patch=diag.candidate_patch,
                                            uses=1,
                                            success_rate_on_reuse=1.0,
                                            vec_sim=1.0,
                                            object_overlap=1.0,
                                            score=1.0,
                                        )
                                    ]

                        self.retrieved_patches = [
                            _serialize_memory_item(
                                p, updated_at=updated_at_map.get(p.episode_id, "")
                            )
                            for p in active_patches
                        ]
                        step_rec = StepRecord(
                            step_index=global_step_idx,
                            skill_call=call_dict,
                            ok=bool(result.ok),
                            status=str(result.status),
                            verifier_signal=str(result.verifier_signal),
                            steps_taken=int(result.steps_taken),
                            duration_ms=round(float(result.duration_ms), 2),
                            task_success=bool(result.task_success),
                            safety_error=(
                                result.safety_error.model_dump()
                                if result.safety_error is not None
                                else None
                            ),
                            diagnosis=step_diag,
                            reused_patch_ids=list(shown_patch_ids),
                            provider_meta=step_meta,
                            residual_applied=step_residual_applied,
                        )
                        self.steps.append(step_rec)
                        step_snap = self._make_snapshot(
                            result.state_after,
                            step_jpeg,
                            running=True,
                            wrist_jpeg_bytes=step_wrist_jpeg,
                        )

                        await self.broadcast("step", step_rec.model_dump())
                        await self.broadcast(
                            "frame",
                            {
                                "frame_b64": step_snap.frame_b64,
                                "wrist_frame_b64": step_snap.wrist_frame_b64,
                                "camera": self.camera,
                                "step_index": global_step_idx,
                            },
                        )
                        await self.broadcast("state", step_snap.model_dump())

                        global_step_idx += 1
                        state = result.state_after
                        stage_success = bool(state.goal.success or result.task_success)
                        if stage_success:
                            break

                    if use_memory and episode_error is None:
                        def _consolidate() -> list[str]:
                            store = self._ensure_store_sync()
                            for pid in shown_patch_ids:
                                outcome = reuse_outcomes.get(pid, stage_success)
                                store.record_reuse_outcome(pid, succeeded=outcome)
                            return consolidate_pending_patches(
                                store,
                                pending_consolidations,
                                task_success=stage_success,
                                reused_patch_ids=shown_patch_ids,
                            )

                        stage_consolidated = await self._run_db(_consolidate)
                        for pid in stage_consolidated:
                            if pid not in all_consolidated_ids:
                                all_consolidated_ids.append(pid)

                    for pid in shown_patch_ids:
                        if pid not in all_shown_patch_ids:
                            all_shown_patch_ids.append(pid)

                    if not stage_success or episode_error is not None:
                        overall_success = False
                        break

                task_success = bool(overall_success and episode_error is None)
                final_st_dict, final_jpeg, final_wrist_jpeg = await self._run_sim(
                    "get_state", self.camera, self.pip_wrist
                )
                final_snap = self._make_snapshot(
                    SceneState.model_validate(final_st_dict),
                    final_jpeg,
                    running=False,
                    wrist_jpeg_bytes=final_wrist_jpeg,
                )
            finally:
                self._busy = False

        resp = EpisodeTraceResponse(
            ok=episode_error is None,
            scenario=self.scenario,
            arm=self.arm,
            seed=self.seed,
            trial=self.trial,
            instruction=req.instruction,
            target_object=self.target_object,
            destination=self.destination,
            task_success=task_success,
            first_try_success=bool(task_success and not had_failure),
            had_failure=had_failure,
            recovered_after_failure=bool(had_failure and task_success),
            steps_executed=len(all_history),
            safety_violations=episode_violations,
            reused_patch_ids=all_shown_patch_ids,
            consolidated_patch_ids=all_consolidated_ids,
            residual_policy_applied_steps=residual_applied_steps,
            steps=list(self.steps),
            state=final_snap,
        )
        await self.broadcast("state", final_snap.model_dump())
        await self.broadcast("done", resp.model_dump())
        return resp

    def get_ablation_status(self) -> dict[str, Any]:
        summary_path = self.ablation_dir / "phase3_ablation_summary.json"
        summary_data: dict[str, Any] | None = None
        if summary_path.is_file() and not summary_path.is_symlink():
            try:
                raw_bytes, _ = _read_safe_artifact(self.ablation_dir, summary_path.name)
                parsed = json.loads(raw_bytes.decode("utf-8"))
                if isinstance(parsed, dict):
                    summary_data = parsed
            except (HTTPException, ValueError, UnicodeDecodeError):
                summary_data = None

        artifact_urls: dict[str, str] = {}
        mapping = {
            "success_rate_png": "ablation_success_rate.png",
            "steps_by_scenario_png": "ablation_steps_by_scenario.png",
            "summary_json": "phase3_ablation_summary.json",
            "metrics_csv": "phase3_ablation_metrics.csv",
        }
        for key, fname in mapping.items():
            cand = self.ablation_dir / fname
            if cand.is_file() and not cand.is_symlink():
                artifact_urls[key] = f"/api/artifacts/{fname}"

        return {
            "available": summary_data is not None,
            "summary": summary_data,
            "artifact_urls": artifact_urls,
        }

    async def run_ablation(self, req: AblationRunRequest) -> dict[str, Any]:
        self._check_not_busy()
        async with self._op_lock:
            self._busy = True
            try:
                scenarios = (
                    tuple(req.scenarios)
                    if req.scenarios
                    else ("blocking_obstacle", "slippery_grasp", "mid_reach_nudge", "swapped_layout")
                )
                if self._sim_mode == "main_thread":
                    await run_phase3_ablation(
                        output_dir=self.ablation_dir,
                        scenarios=scenarios,
                        trials=req.trials,
                        train_timesteps=req.train_timesteps,
                        rl_device="cpu",
                        train_seed_start=1000,
                        plot_dir=self.ablation_dir,
                        root_dir=self.ablation_dir,
                        generate_plots=True,
                    )
                else:
                    await self._run_sim(
                        "run_ablation",
                        str(self.ablation_dir),
                        scenarios,
                        req.trials,
                        req.train_timesteps,
                    )
            finally:
                self._busy = False

        return self.get_ablation_status()


# ---------------------------------------------------------------------------
# FastAPI App Factory
# ---------------------------------------------------------------------------


def create_studio_app(
    *,
    port: int = 8765,
    default_scenario: ScenarioName = "blocking_obstacle",
    db_path: str | Path | None = None,
    ablation_dir: str | Path | None = None,
    policy_path: str | Path | None = None,
    ui_dist_dir: str | Path | None = None,
    allow_testserver: bool = False,
) -> FastAPI:
    """Create the security-hardened Mission Control Studio FastAPI application."""
    if isinstance(port, bool) or not isinstance(port, int) or not (1024 <= port <= 65535):
        raise ValueError(f"port must be an integer in 1024..65535, got {port!r}")

    temp_root: Path | None = None
    if db_path is None or ablation_dir is None:
        temp_root = Path(tempfile.mkdtemp(prefix="robot_mem_studio_"))
        os.chmod(temp_root, 0o700)

    resolved_db = Path(db_path) if db_path is not None else (temp_root / "studio_memory.db")  # type: ignore[operator]
    resolved_ablation = (
        Path(ablation_dir) if ablation_dir is not None else (temp_root / "ablation")  # type: ignore[operator]
    )
    resolved_policy = Path(policy_path) if policy_path is not None else None

    if ui_dist_dir is None:
        repo_root = Path(__file__).resolve().parents[3]
        candidate_ui = repo_root / "ui" / "dist"
    else:
        candidate_ui = Path(ui_dist_dir)
    ui_built = _has_built_ui(candidate_ui)

    runtime = _StudioRuntime(
        default_scenario=default_scenario,
        db_path=resolved_db,
        ablation_dir=resolved_ablation,
        policy_path=resolved_policy,
    )
    runtime._owns_temp_dir = temp_root

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        try:
            await runtime.startup()
            yield
        finally:
            await runtime.shutdown()

    app = FastAPI(
        title="Autonomous Robot Mission Control Studio",
        version=STUDIO_VERSION,
        lifespan=lifespan,
    )

    @app.exception_handler(RequestValidationError)
    async def _validation_exception_handler(
        _request: Request, exc: RequestValidationError
    ) -> JSONResponse:
        stripped = [
            {k: v for k, v in err.items() if k != "input"} if isinstance(err, dict) else err
            for err in exc.errors()
        ]
        safe_errors = _sanitize_json_safe(stripped)
        return JSONResponse(status_code=422, content={"detail": safe_errors})

    # CORSMiddleware first, then LocalhostSecurityMiddleware outermost
    app.add_middleware(
        CORSMiddleware,
        allow_origins=_allowed_cors_origins(port),
        allow_credentials=False,
        allow_methods=["GET", "POST"],
        allow_headers=["Content-Type"],
    )
    app.add_middleware(
        LocalhostSecurityMiddleware,
        active_port=port,
        allow_testserver=allow_testserver,
    )

    @app.get("/api/health", response_model=HealthResponse)
    async def api_health() -> HealthResponse:
        return HealthResponse(
            ok=True,
            version=STUDIO_VERSION,
            scenarios=list(ALL_SCENARIOS),
            arms=list(ALLOWED_ARMS),
            cameras=list(ALLOWED_CAMERAS),
            busy=runtime.busy,
            ui_built=ui_built,
            provider=runtime.provider,
            available_providers=_detect_available_providers(),
        )

    @app.get("/api/state", response_model=StateResponse)
    async def api_state() -> StateResponse:
        return await runtime.get_state()

    @app.get("/api/frame.jpg")
    async def api_frame(camera: str = Query(default="agentview")) -> Response:
        jpeg, actual_camera = await runtime.get_frame_jpeg(camera)
        return Response(
            content=jpeg,
            media_type="image/jpeg",
            headers={
                "Cache-Control": "no-store",
                "X-Content-Type-Options": "nosniff",
                "X-Studio-Camera": actual_camera,
            },
        )

    @app.post("/api/reset", response_model=StateResponse)
    async def api_reset(req: ResetRequest | None = None) -> StateResponse:
        return await runtime.reset(req or ResetRequest())

    @app.post("/api/command", response_model=EpisodeTraceResponse)
    async def api_command(req: CommandRequest) -> EpisodeTraceResponse:
        return await runtime.run_command(req)

    @app.post("/api/perturb")
    async def api_perturb(req: PerturbRequest) -> dict[str, Any]:
        return await runtime.perturb(req)

    @app.get("/api/memory")
    async def api_memory(q: str | None = Query(default=None, max_length=200)) -> dict[str, Any]:
        return await runtime.list_memory(query=q)

    @app.post("/api/memory/reset")
    async def api_memory_reset() -> dict[str, Any]:
        return await runtime.reset_memory()

    @app.get("/api/ablation")
    async def api_ablation_get() -> dict[str, Any]:
        return runtime.get_ablation_status()

    @app.post("/api/ablation/run")
    async def api_ablation_run(req: AblationRunRequest | None = None) -> dict[str, Any]:
        return await runtime.run_ablation(req or AblationRunRequest())

    @app.get("/api/artifacts/{filename}")
    async def api_artifacts(filename: str) -> Response:
        data, mime = _read_safe_artifact(runtime.ablation_dir, filename)
        return Response(
            content=data,
            media_type=mime,
            headers={"X-Content-Type-Options": "nosniff"},
        )

    @app.websocket("/ws/live")
    async def ws_live(websocket: WebSocket) -> None:
        origins = websocket.headers.getlist("origin")
        if len(origins) != 1 or not _is_allowed_origin(origins[0], active_port=port):
            await websocket.close(code=1008)
            return
        await websocket.accept()
        runtime._ws_clients.add(websocket)
        try:
            snap = await runtime.get_state()
            await websocket.send_json({"type": "state", "payload": snap.model_dump()})
            while True:
                await websocket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            runtime._ws_clients.discard(websocket)

    if ui_built:
        app.mount("/", StaticFiles(directory=str(candidate_ui), html=True), name="studio_ui")

    return app
