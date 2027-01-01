"""Async multi-provider interface for System-2 VLM/LLM planning.

Supports:
- ``gemini``: Google Gemini REST API (free-tier multimodal ``generateContent``)
- ``groq``: Groq OpenAI-compatible Chat Completions REST API
- ``mlx_vlm``: Optional local Apple Silicon MLX VLM (``SmolVLM2-2.2B-Instruct`` 4-bit), lazy-imported
- ``mock``: Zero-cost deterministic offline provider over Scene Graph JSON
- ``FallbackProvider``: Ordered failover chain logging every attempt without leaking credentials
"""

from __future__ import annotations

import asyncio
import base64
import email.utils
import importlib
import importlib.util
import io
import json
import logging
import math
import os
import random
import re
import tempfile
import time
from collections.abc import Awaitable, Callable, Sequence
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Protocol, runtime_checkable

import httpx
import numpy as np
from PIL import Image

logger = logging.getLogger(__name__)

SUPPORTED_PROVIDERS: tuple[str, ...] = ("mock", "gemini", "groq", "mlx_vlm")

DEFAULT_GEMINI_MODEL = "gemini-3.5-flash-lite"
DEFAULT_GROQ_MODEL = "qwen/qwen3.8-27b"
DEFAULT_MLX_MODEL = "mlx-community/SmolVLM2-2.2B-Instruct-mlx"

GEMINI_API_BASE = "https://generativelanguage.googleapis.com/v1beta/models"
GROQ_CHAT_COMPLETIONS_URL = "https://api.groq.com/openai/v1/chat/completions"

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"(?i)(api[_-]?key|key)\s*[:=]\s*[^\s&\"']+"),
    re.compile(r"(?i)Bearer\s+[A-Za-z0-9._\-]+"),
    re.compile(r"AIza[0-9A-Za-z_\-]{10,}"),
    re.compile(r"gsk_[0-9A-Za-z_\-]{10,}"),
)

_GROQ_REASONING_PREFIXES: tuple[str, ...] = (
    "qwen/",
    "deepseek",
    "openai/gpt-oss",
)

_GEMINI_MODEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", re.ASCII)
_GROQ_MODEL_RE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/-]{0,127}", re.ASCII)


def _validate_gemini_model(raw_model: str) -> str:
    candidate = raw_model.strip()
    if candidate.startswith("models/"):
        candidate = candidate[len("models/") :]
    if not candidate or ".." in candidate or not _GEMINI_MODEL_RE.fullmatch(candidate):
        raise ValueError(
            f"Invalid Gemini model ID {raw_model!r}: expected '[models/]<id>' matching "
            "^[A-Za-z0-9][A-Za-z0-9._-]{0,127}$ without '..'."
        )
    return candidate


def _validate_groq_model(raw_model: str) -> str:
    candidate = raw_model.strip()
    if (
        not candidate
        or ".." in candidate
        or "//" in candidate
        or candidate.startswith("/")
        or candidate.endswith("/")
        or not _GROQ_MODEL_RE.fullmatch(candidate)
    ):
        raise ValueError(
            f"Invalid Groq model ID {raw_model!r}: expected ^[A-Za-z0-9][A-Za-z0-9._/-]{{0,127}}$ "
            "without '..', '//', or leading/trailing '/'."
        )
    return candidate


def _validate_mlx_model(raw_model: str) -> str:
    candidate = raw_model.strip()
    if (
        not candidate
        or len(candidate) > 256
        or ".." in candidate
        or "\x00" in candidate
        or any(ch.isspace() or ord(ch) < 32 or ord(ch) == 127 for ch in candidate)
    ):
        raise ValueError(
            f"Invalid mlx_vlm model ID {raw_model!r}: must be 1..256 printable non-whitespace "
            "characters without '..' or control characters."
        )
    try:
        candidate.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("Invalid mlx_vlm model ID: contains lone UTF-16 surrogates") from exc
    return candidate


class ProviderError(RuntimeError):
    """Base error raised by a PlannerProvider."""

    def __init__(
        self,
        message: str,
        *,
        provider: str,
        status_code: int | None = None,
        retryable: bool = False,
    ) -> None:
        super().__init__(message)
        self.provider = provider
        self.status_code = status_code
        self.retryable = retryable


class ProviderAuthError(ProviderError):
    """Raised on missing credentials or HTTP 401/403/API_KEY_INVALID (never retried)."""


class ProviderConfigError(ProviderError):
    """Raised on invalid request/model configuration (HTTP 400/404/422, never retried)."""


class ProviderUnavailableError(ProviderError):
    """Raised when retries exhaust on 429/5xx/network/timeout or optional backend is absent."""


@runtime_checkable
class PlannerProvider(Protocol):
    """Async structured-JSON generation interface for System-2 planning."""

    name: str
    model: str

    async def generate_json(
        self,
        system_prompt: str,
        user_payload: str,
        image_rgb: np.ndarray | None = None,
    ) -> tuple[str, dict[str, Any]]:
        """Return ``(raw_text, meta)`` where ``meta`` has provider/model/latency_ms/tokens."""
        ...


def _validate_timeout(timeout_s: float) -> float:
    if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)):
        raise ValueError("timeout_s must be a positive finite float")
    val = float(timeout_s)
    if not math.isfinite(val) or val <= 0.0:
        raise ValueError("timeout_s must be a positive finite float")
    return val


def _validate_max_retries(max_retries: int) -> int:
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError("max_retries must be a non-negative integer")
    return max_retries


def _scrub_secrets(text: str, secrets: Sequence[str] = ()) -> str:
    """Sanitize UTF-8 surrogates/newlines and remove explicit keys and credential patterns."""
    out = text.encode("utf-8", errors="replace").decode("utf-8")
    for secret in secrets:
        if secret:
            out = out.replace(secret, "[REDACTED]")
    for pat in _SECRET_PATTERNS:
        out = pat.sub("[REDACTED]", out)
    return out.replace("\r", " ").replace("\n", " ")


def _encode_image_jpeg_b64(image_rgb: np.ndarray, *, quality: int = 85) -> str:
    arr = np.asarray(image_rgb)
    if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
        raise ValueError(
            f"image_rgb must be uint8 array of shape (H, W, 3), got {arr.shape} {arr.dtype}"
        )
    buf = io.BytesIO()
    Image.fromarray(arr, mode="RGB").save(buf, format="JPEG", quality=quality)
    return base64.b64encode(buf.getvalue()).decode("ascii")


def _parse_retry_after(header_value: str | None, max_backoff_s: float) -> float | None:
    """Parse HTTP Retry-After header (seconds or HTTP-date) and cap to max_backoff_s."""
    if not header_value:
        return None
    raw = header_value.strip()
    if not raw:
        return None
    try:
        seconds = float(raw)
        if math.isfinite(seconds) and seconds >= 0.0:
            return min(seconds, max_backoff_s)
    except ValueError:
        pass
    try:
        dt = email.utils.parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        delta = (dt - datetime.now(timezone.utc)).total_seconds()
        if math.isfinite(delta):
            return min(max(0.0, delta), max_backoff_s)
    except (TypeError, ValueError):
        return None
    return None


def _compute_backoff(
    attempt: int,
    *,
    base_backoff_s: float,
    max_backoff_s: float,
    retry_after_header: str | None = None,
) -> float:
    retry_after = _parse_retry_after(retry_after_header, max_backoff_s)
    if retry_after is not None:
        return retry_after
    raw = min(max_backoff_s, base_backoff_s * (2**attempt))
    jitter = random.uniform(0.75, 1.25)
    return min(max_backoff_s, raw * jitter)


def _is_google_invalid_key_400(body_text: str) -> bool:
    if "API_KEY_INVALID" in body_text:
        return True
    try:
        parsed = json.loads(body_text)
    except ValueError:
        return False
    err = parsed.get("error") if isinstance(parsed, dict) else None
    if not isinstance(err, dict):
        return False
    details = err.get("details")
    if isinstance(details, list):
        for item in details:
            if isinstance(item, dict) and item.get("reason") == "API_KEY_INVALID":
                return True
    return False


async def _post_json_with_retries(
    *,
    provider_name: str,
    model: str,
    url: str,
    headers: dict[str, str],
    payload: dict[str, Any],
    timeout_s: float,
    max_retries: int,
    base_backoff_s: float = 0.5,
    max_backoff_s: float = 8.0,
    secrets: Sequence[str] = (),
    transport: httpx.AsyncBaseTransport | None = None,
    sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
) -> tuple[dict[str, Any], float]:
    """POST JSON with bounded retries on 429/5xx/network/timeout only.

    Never retries 400/401/403/404, never swallows ``asyncio.CancelledError``,
    and scrubs secrets from all logs and raised errors.
    """
    t0 = time.perf_counter()
    timeout = httpx.Timeout(timeout_s)
    last_exc: ProviderError | None = None

    async with httpx.AsyncClient(
        timeout=timeout,
        transport=transport,
        follow_redirects=False,
    ) as client:
        for attempt in range(max_retries + 1):
            try:
                resp = await asyncio.wait_for(
                    client.post(url, headers=headers, json=payload),
                    timeout=timeout_s,
                )
            except asyncio.CancelledError:
                raise
            except (
                asyncio.TimeoutError,
                httpx.TimeoutException,
                httpx.NetworkError,
                httpx.RemoteProtocolError,
            ) as exc:
                safe_detail = _scrub_secrets(f"{type(exc).__name__}: {exc}", secrets)
                logger.warning(
                    "provider=%s model=%s attempt=%d/%d transient_error=%s",
                    provider_name,
                    model,
                    attempt + 1,
                    max_retries + 1,
                    safe_detail,
                )
                last_exc = ProviderUnavailableError(
                    f"{provider_name} request failed ({safe_detail})",
                    provider=provider_name,
                    status_code=None,
                    retryable=True,
                )
                if attempt < max_retries:
                    delay = _compute_backoff(
                        attempt,
                        base_backoff_s=base_backoff_s,
                        max_backoff_s=max_backoff_s,
                    )
                    await sleep_fn(delay)
                    continue
                raise last_exc from exc

            status = resp.status_code
            if 200 <= status < 300:
                try:
                    data = resp.json()
                except ValueError as exc:
                    raise ProviderError(
                        f"{provider_name} returned non-JSON HTTP {status} body",
                        provider=provider_name,
                        status_code=status,
                        retryable=False,
                    ) from exc
                if not isinstance(data, dict):
                    raise ProviderError(
                        f"{provider_name} returned non-object JSON payload",
                        provider=provider_name,
                        status_code=status,
                        retryable=False,
                    )
                latency_ms = (time.perf_counter() - t0) * 1000.0
                return data, latency_ms

            snippet = _scrub_secrets(resp.text[:4096], secrets)[:300]
            if status in (401, 403) or (
                provider_name == "gemini" and status == 400 and _is_google_invalid_key_400(resp.text)
            ):
                logger.error(
                    "provider=%s model=%s status=%d auth_error",
                    provider_name,
                    model,
                    status,
                )
                raise ProviderAuthError(
                    f"{provider_name} authentication failed (HTTP {status}): {snippet}",
                    provider=provider_name,
                    status_code=status,
                    retryable=False,
                )

            if status == 429 or 500 <= status < 600:
                retry_after = resp.headers.get("Retry-After")
                logger.warning(
                    "provider=%s model=%s attempt=%d/%d status=%d retry_after=%s",
                    provider_name,
                    model,
                    attempt + 1,
                    max_retries + 1,
                    status,
                    retry_after,
                )
                last_exc = ProviderUnavailableError(
                    f"{provider_name} transient HTTP {status}: {snippet}",
                    provider=provider_name,
                    status_code=status,
                    retryable=True,
                )
                if attempt < max_retries:
                    delay = _compute_backoff(
                        attempt,
                        base_backoff_s=base_backoff_s,
                        max_backoff_s=max_backoff_s,
                        retry_after_header=retry_after,
                    )
                    await sleep_fn(delay)
                    continue
                raise last_exc

            # All other 4xx (400, 404, 422, etc.) are non-retryable config/request errors.
            logger.error(
                "provider=%s model=%s status=%d config_error=%s",
                provider_name,
                model,
                status,
                snippet,
            )
            raise ProviderConfigError(
                f"{provider_name} rejected request (HTTP {status}): {snippet}",
                provider=provider_name,
                status_code=status,
                retryable=False,
            )

    assert last_exc is not None
    raise last_exc


class GeminiProvider:
    """Async Google Gemini REST provider (reads GEMINI_API_KEY from os.environ only)."""

    name = "gemini"

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 15.0,
        max_retries: int = 2,
        base_backoff_s: float = 0.5,
        max_backoff_s: float = 8.0,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        raw_model = model if model is not None else (os.environ.get("GEMINI_MODEL") or DEFAULT_GEMINI_MODEL)
        self.model = _validate_gemini_model(raw_model)
        self._api_key = api_key if api_key is not None else os.environ.get("GEMINI_API_KEY", "")
        self.timeout_s = _validate_timeout(timeout_s)
        self.max_retries = _validate_max_retries(max_retries)
        self.base_backoff_s = _validate_timeout(base_backoff_s)
        self.max_backoff_s = _validate_timeout(max_backoff_s)
        self._transport = transport
        self._sleep_fn = sleep_fn

    def _require_key(self) -> str:
        key = self._api_key or os.environ.get("GEMINI_API_KEY", "")
        if not key.strip():
            raise ProviderAuthError(
                "GEMINI_API_KEY is not set in the environment. Export GEMINI_API_KEY or use --provider mock.",
                provider=self.name,
                status_code=None,
                retryable=False,
            )
        return key.strip()

    async def generate_json(
        self,
        system_prompt: str,
        user_payload: str,
        image_rgb: np.ndarray | None = None,
    ) -> tuple[str, dict[str, Any]]:
        api_key = self._require_key()
        parts: list[dict[str, Any]] = [{"text": user_payload}]
        if image_rgb is not None:
            parts.append(
                {
                    "inlineData": {
                        "mimeType": "image/jpeg",
                        "data": _encode_image_jpeg_b64(image_rgb),
                    }
                }
            )

        body: dict[str, Any] = {
            "systemInstruction": {"parts": [{"text": system_prompt}]},
            "contents": [{"role": "user", "parts": parts}],
            "generationConfig": {
                "responseMimeType": "application/json",
                "temperature": 0.0,
            },
        }
        url = f"{GEMINI_API_BASE}/{self.model}:generateContent"
        headers = {
            "Content-Type": "application/json",
            "x-goog-api-key": api_key,
        }

        data, latency_ms = await _post_json_with_retries(
            provider_name=self.name,
            model=self.model,
            url=url,
            headers=headers,
            payload=body,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
            base_backoff_s=self.base_backoff_s,
            max_backoff_s=self.max_backoff_s,
            secrets=(api_key,),
            transport=self._transport,
            sleep_fn=self._sleep_fn,
        )

        text = self._extract_text(data)
        usage = data.get("usageMetadata") if isinstance(data.get("usageMetadata"), dict) else {}
        tokens = {
            "prompt": int(usage.get("promptTokenCount", 0) or 0),
            "completion": int(usage.get("candidatesTokenCount", 0) or 0),
            "total": int(usage.get("totalTokenCount", 0) or 0),
        }
        meta = {
            "provider": self.name,
            "model": self.model,
            "latency_ms": round(latency_ms, 2),
            "tokens": tokens,
        }
        return text, meta

    def _extract_text(self, data: dict[str, Any]) -> str:
        candidates = data.get("candidates")
        if not isinstance(candidates, list) or not candidates:
            raise ProviderError(
                f"Gemini returned no candidates for model '{self.model}'",
                provider=self.name,
                retryable=False,
            )
        first = candidates[0]
        content = first.get("content") if isinstance(first, dict) else None
        parts = content.get("parts") if isinstance(content, dict) else None
        if not isinstance(parts, list):
            raise ProviderError(
                f"Gemini candidate missing content parts for model '{self.model}'",
                provider=self.name,
                retryable=False,
            )
        texts = [p["text"] for p in parts if isinstance(p, dict) and isinstance(p.get("text"), str)]
        if not texts:
            raise ProviderError(
                f"Gemini candidate contained no text parts for model '{self.model}'",
                provider=self.name,
                retryable=False,
            )
        return "\n".join(texts)


class GroqProvider:
    """Async Groq OpenAI-compatible REST provider (reads GROQ_API_KEY from os.environ only)."""

    name = "groq"

    def __init__(
        self,
        *,
        model: str | None = None,
        api_key: str | None = None,
        timeout_s: float = 15.0,
        max_retries: int = 2,
        base_backoff_s: float = 0.5,
        max_backoff_s: float = 8.0,
        transport: httpx.AsyncBaseTransport | None = None,
        sleep_fn: Callable[[float], Awaitable[None]] = asyncio.sleep,
    ) -> None:
        raw_model = model if model is not None else (os.environ.get("GROQ_MODEL") or DEFAULT_GROQ_MODEL)
        self.model = _validate_groq_model(raw_model)
        self._api_key = api_key if api_key is not None else os.environ.get("GROQ_API_KEY", "")
        self.timeout_s = _validate_timeout(timeout_s)
        self.max_retries = _validate_max_retries(max_retries)
        self.base_backoff_s = _validate_timeout(base_backoff_s)
        self.max_backoff_s = _validate_timeout(max_backoff_s)
        self._transport = transport
        self._sleep_fn = sleep_fn

    def _require_key(self) -> str:
        key = self._api_key or os.environ.get("GROQ_API_KEY", "")
        if not key.strip():
            raise ProviderAuthError(
                "GROQ_API_KEY is not set in the environment. Export GROQ_API_KEY or use --provider mock.",
                provider=self.name,
                status_code=None,
                retryable=False,
            )
        return key.strip()

    @staticmethod
    def _is_reasoning_model(model_id: str) -> bool:
        low = model_id.lower()
        return any(low.startswith(prefix) or prefix in low for prefix in _GROQ_REASONING_PREFIXES)

    async def generate_json(
        self,
        system_prompt: str,
        user_payload: str,
        image_rgb: np.ndarray | None = None,
    ) -> tuple[str, dict[str, Any]]:
        api_key = self._require_key()
        if image_rgb is not None:
            b64 = _encode_image_jpeg_b64(image_rgb)
            user_content: Any = [
                {"type": "text", "text": user_payload},
                {
                    "type": "image_url",
                    "image_url": {"url": f"data:image/jpeg;base64,{b64}"},
                },
            ]
        else:
            user_content = user_payload

        body: dict[str, Any] = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "response_format": {"type": "json_object"},
            "temperature": 0.0,
        }
        if self._is_reasoning_model(self.model):
            body["reasoning_format"] = "hidden"

        headers = {
            "Content-Type": "application/json",
            "Authorization": f"Bearer {api_key}",
        }

        data, latency_ms = await _post_json_with_retries(
            provider_name=self.name,
            model=self.model,
            url=GROQ_CHAT_COMPLETIONS_URL,
            headers=headers,
            payload=body,
            timeout_s=self.timeout_s,
            max_retries=self.max_retries,
            base_backoff_s=self.base_backoff_s,
            max_backoff_s=self.max_backoff_s,
            secrets=(api_key,),
            transport=self._transport,
            sleep_fn=self._sleep_fn,
        )

        text = self._extract_text(data)
        usage = data.get("usage") if isinstance(data.get("usage"), dict) else {}
        tokens = {
            "prompt": int(usage.get("prompt_tokens", 0) or 0),
            "completion": int(usage.get("completion_tokens", 0) or 0),
            "total": int(usage.get("total_tokens", 0) or 0),
        }
        meta = {
            "provider": self.name,
            "model": self.model,
            "latency_ms": round(latency_ms, 2),
            "tokens": tokens,
        }
        return text, meta

    def _extract_text(self, data: dict[str, Any]) -> str:
        choices = data.get("choices")
        if not isinstance(choices, list) or not choices:
            raise ProviderError(
                f"Groq returned no choices for model '{self.model}'",
                provider=self.name,
                retryable=False,
            )
        msg = choices[0].get("message") if isinstance(choices[0], dict) else None
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, str) or not content.strip():
            raise ProviderError(
                f"Groq choice missing message content for model '{self.model}'",
                provider=self.name,
                retryable=False,
            )
        return content


class MlxVlmProvider:
    """Optional offline Apple Silicon MLX VLM provider (lazy-imported)."""

    name = "mlx_vlm"

    def __init__(
        self,
        *,
        model: str | None = None,
        timeout_s: float = 30.0,
        max_tokens: int = 256,
    ) -> None:
        raw_model = model if model is not None else (os.environ.get("MLX_VLM_MODEL") or DEFAULT_MLX_MODEL)
        self.model = _validate_mlx_model(raw_model)
        self.timeout_s = _validate_timeout(timeout_s)
        if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens <= 0:
            raise ValueError("max_tokens must be a positive integer")
        self.max_tokens = max_tokens
        self._mlx_vlm: Any | None = None
        self._prompt_utils: Any | None = None
        self._utils: Any | None = None
        self._loaded_model: Any | None = None
        self._loaded_processor: Any | None = None
        self._loaded_config: Any | None = None

    def _ensure_loaded(self) -> None:
        if self._loaded_model is not None:
            return
        try:
            self._mlx_vlm = importlib.import_module("mlx_vlm")
            self._prompt_utils = importlib.import_module("mlx_vlm.prompt_utils")
            self._utils = importlib.import_module("mlx_vlm.utils")
        except ModuleNotFoundError as exc:
            raise ProviderUnavailableError(
                "Optional dependency 'mlx-vlm' is not installed. "
                "To use --provider mlx_vlm on Apple Silicon macOS (16 GB RAM, ~1.65 GB for "
                f"'{DEFAULT_MLX_MODEL}'), install it with: pip install -U mlx-vlm",
                provider=self.name,
                retryable=False,
            ) from exc

        self._loaded_model, self._loaded_processor = self._mlx_vlm.load(self.model)
        self._loaded_config = self._utils.load_config(self.model)

    def _run_sync(
        self,
        system_prompt: str,
        user_payload: str,
        image_rgb: np.ndarray | None,
    ) -> str:
        self._ensure_loaded()
        assert self._mlx_vlm is not None
        assert self._prompt_utils is not None

        prompt_text = f"{system_prompt}\n\n{user_payload}"
        tmp_path: Path | None = None
        images: list[str] = []
        try:
            if image_rgb is not None:
                arr = np.asarray(image_rgb)
                if arr.ndim != 3 or arr.shape[2] != 3 or arr.dtype != np.uint8:
                    raise ValueError(
                        f"image_rgb must be uint8 (H, W, 3), got {arr.shape} {arr.dtype}"
                    )
                fd, raw_name = tempfile.mkstemp(prefix="robot_mem_mlx_", suffix=".jpg")
                os.close(fd)
                tmp_path = Path(raw_name)
                Image.fromarray(arr, mode="RGB").save(tmp_path, format="JPEG", quality=85)
                images = [str(tmp_path)]

            formatted = self._prompt_utils.apply_chat_template(
                self._loaded_processor,
                self._loaded_config,
                prompt_text,
                num_images=len(images),
            )
            output = self._mlx_vlm.generate(
                self._loaded_model,
                self._loaded_processor,
                formatted,
                images if images else None,
                max_tokens=self.max_tokens,
                verbose=False,
            )
            return output.text if hasattr(output, "text") else str(output)
        finally:
            if tmp_path is not None and tmp_path.exists():
                try:
                    tmp_path.unlink()
                except OSError:
                    pass

    async def generate_json(
        self,
        system_prompt: str,
        user_payload: str,
        image_rgb: np.ndarray | None = None,
    ) -> tuple[str, dict[str, Any]]:
        t0 = time.perf_counter()
        try:
            text = await asyncio.wait_for(
                asyncio.to_thread(self._run_sync, system_prompt, user_payload, image_rgb),
                timeout=self.timeout_s,
            )
        except asyncio.CancelledError:
            raise
        except asyncio.TimeoutError as exc:
            raise ProviderUnavailableError(
                f"mlx_vlm generation timed out after {self.timeout_s:.1f}s",
                provider=self.name,
                retryable=True,
            ) from exc

        latency_ms = (time.perf_counter() - t0) * 1000.0
        meta = {
            "provider": self.name,
            "model": self.model,
            "latency_ms": round(latency_ms, 2),
            "tokens": {"prompt": 0, "completion": 0, "total": 0},
        }
        return text, meta


_NL_TARGET_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"\bred_cube\b|\bred\b", re.IGNORECASE), "red_cube"),
    (re.compile(r"\bblue_cube\b|\bblue\b", re.IGNORECASE), "blue_cube"),
    (re.compile(r"\bgreen_cube\b|\bgreen\b", re.IGNORECASE), "green_cube"),
)
_NL_DEST_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (
        re.compile(r"\bsort_zone\b|\bsort\s+zone\b|\bsorting\b|\btray\b", re.IGNORECASE),
        "sort_zone",
    ),
    (re.compile(r"\bbin\b|\bdrop\s+zone\b|\bbasket\b", re.IGNORECASE), "bin"),
)
_NL_CUBE_TOKEN = (
    r"(red_cube|blue_cube|green_cube|"
    r"red(?:\s+(?:cube|block))?|"
    r"blue(?:\s+(?:cube|block))?|"
    r"green(?:\s+(?:cube|block))?)"
)
_NL_STACK_PATTERN = re.compile(
    rf"\b{_NL_CUBE_TOKEN}\b\s+(?:on\s+top\s+of|onto|atop|on)\s+(?:the\s+)?\b{_NL_CUBE_TOKEN}\b",
    re.IGNORECASE,
)
_NL_TOWER_NEGATION_PATTERN = re.compile(
    r"\b(?:do\s+not|don['’]t|never|avoid|skip|without|not\s+(?:a|the))\b[^.;!?,]{0,40}\b(?:tower|stack\s+all)\b",
    re.IGNORECASE,
)
_NL_TOWER_MISSION_PATTERN = re.compile(
    r"\b(?:build|stack|make|create|construct|assemble)\b[^.;!?,]{0,30}\btower\b|\bstack\s+all\b",
    re.IGNORECASE,
)
_NL_SORT_ALL_MISSION_PATTERN = re.compile(
    r"\bsort\s+all\b|\bsort\s+(?:the\s+)?cubes\b", re.IGNORECASE
)


def _normalize_cube_token(raw: str) -> str:
    low = raw.strip().lower()
    if low.startswith("red"):
        return "red_cube"
    if low.startswith("blue"):
        return "blue_cube"
    return "green_cube"


def parse_nl_goal(instruction: str) -> tuple[str | None, str | None]:
    """Parse natural-language target object and destination tokens from ``instruction``.

    Supports both static zone destinations (``bin``, ``sort_zone``) and cube-on-cube
    stacking phrases (e.g. ``"stack blue cube on red cube"``, ``"put green on blue"``).
    Returns ``(target_object, destination)`` with ``None`` for unspecified components.
    """
    if not isinstance(instruction, str) or not instruction.strip():
        return (None, None)
    text = instruction.strip()
    stack_match = _NL_STACK_PATTERN.search(text)
    if stack_match is not None:
        src = _normalize_cube_token(stack_match.group(1))
        dst = _normalize_cube_token(stack_match.group(2))
        if src != dst:
            return (src, dst)
    target: str | None = None
    for pat, name in _NL_TARGET_PATTERNS:
        if pat.search(text):
            target = name
            break
    dest: str | None = None
    for pat, name in _NL_DEST_PATTERNS:
        if pat.search(text):
            dest = name
            break
    return (target, dest)


def parse_multi_step_mission(instruction: str) -> list[tuple[str, str]] | None:
    """Parse chained multi-step missions into sequential ``(target_object, destination)`` stages."""
    if not isinstance(instruction, str) or not instruction.strip():
        return None
    text = instruction.strip()
    if _NL_TOWER_MISSION_PATTERN.search(text) and not _NL_TOWER_NEGATION_PATTERN.search(text):
        return [
            ("red_cube", "bin"),
            ("blue_cube", "red_cube"),
            ("green_cube", "blue_cube"),
        ]
    if _NL_SORT_ALL_MISSION_PATTERN.search(text):
        return [
            ("red_cube", "bin"),
            ("blue_cube", "sort_zone"),
            ("green_cube", "bin"),
        ]
    return None


def _resolve_mock_goal(
    goal: dict[str, Any],
    objects: dict[str, Any],
) -> tuple[str, str]:
    """Honor explicit goal fields and apply NL instruction overrides when present in ``objects``."""
    target = str(goal.get("target_object") or "red_cube")
    destination = str(goal.get("destination") or "bin")
    instruction = goal.get("instruction")
    if (
        isinstance(instruction, str)
        and instruction.strip()
        and parse_multi_step_mission(instruction) is None
    ):
        nl_target, nl_dest = parse_nl_goal(instruction)
        if nl_target is not None:
            node = objects.get(nl_target)
            if isinstance(node, dict) and node.get("movable", False):
                target = nl_target
        if nl_dest is not None and nl_dest in objects and nl_dest != target:
            destination = nl_dest
    return target, destination


class MockPlannerProvider:
    """Zero-cost deterministic offline provider over Scene Graph JSON.

    When ``naive_baseline=False`` (Phase 1 default), uses basic scene-graph heuristics.
    When ``naive_baseline=True`` (Phase 2 fair Arm 0 / Arm 2 base planner), emits purely
    nominal ``grasp(z_offset=0.0, speed_scale=0.5)`` -> ``place(release_height=0.04, speed_scale=0.5)``
    with zero hand-coded perturbation logic, applying advisory ``retrieved_patches`` only
    when injected by ``System2Planner`` (Arm 2).
    """

    name = "mock"

    def __init__(
        self,
        *,
        model: str = "deterministic-scene-graph-v1",
        naive_baseline: bool = False,
    ) -> None:
        self.model = model
        self.naive_baseline = bool(naive_baseline)

    @staticmethod
    def _prefix_already_succeeded(
        step: dict[str, Any], recent_history: Sequence[dict[str, Any]]
    ) -> bool:
        want_skill = step.get("skill")
        want_target = step.get("target")
        for entry in recent_history:
            if not isinstance(entry, dict) or not entry.get("ok"):
                continue
            sk = entry.get("skill")
            if isinstance(sk, dict) and sk.get("skill") == want_skill and sk.get("target") == want_target:
                return True
        return False

    @staticmethod
    def _find_overhead_blocker(
        target_node: Any, objects: dict[str, Any]
    ) -> str | None:
        if not isinstance(target_node, dict):
            return None
        for rel in target_node.get("relations", []):
            if isinstance(rel, str) and rel.startswith("blocked_top_by(") and rel.endswith(")"):
                cand = rel[len("blocked_top_by(") : -1]
                cand_node = objects.get(cand)
                if isinstance(cand_node, dict) and cand_node.get("movable", False):
                    return cand
        return None

    def _plan_naive_with_optional_patches(
        self,
        *,
        goal: dict[str, Any],
        objects: dict[str, Any],
        robot: dict[str, Any],
        recent_history: Sequence[dict[str, Any]],
        retrieved_patches: Sequence[dict[str, Any]],
    ) -> dict[str, Any]:
        target, destination = _resolve_mock_goal(goal, objects)
        holding = robot.get("holding")

        best = retrieved_patches[0] if retrieved_patches and isinstance(retrieved_patches[0], dict) else None
        delta = best.get("delta", {}) if isinstance(best, dict) and isinstance(best.get("delta"), dict) else {}
        prefix = best.get("prefix", []) if isinstance(best, dict) and isinstance(best.get("prefix"), list) else []
        signal = best.get("signal", "") if isinstance(best, dict) else ""

        if holding is not None:
            release_height = float(delta.get("release_height", 0.04))
            if "place_speed_scale" in delta:
                place_speed = float(delta["place_speed_scale"])
            elif "speed_scale" in delta and signal in (
                "object_slipped_during_lift",
                "object_dropped",
                "placement_missed_bin",
            ):
                place_speed = min(0.35, float(delta["speed_scale"]))
            elif destination in ("red_cube", "blue_cube", "green_cube"):
                place_speed = 0.4
            else:
                place_speed = 0.5
            return {
                "skill": "place",
                "destination": destination,
                "release_height": release_height,
                "speed_scale": place_speed,
            }

        # Apply unexecuted symbolic prefix steps (e.g., push_aside movable obstacle) when advised
        for step in prefix:
            if not isinstance(step, dict):
                continue
            if self._prefix_already_succeeded(step, recent_history):
                continue
            step_skill = step.get("skill")
            step_target = step.get("target")
            if step_skill == "push_aside" and isinstance(step_target, str):
                node = objects.get(step_target)
                if isinstance(node, dict) and node.get("movable", False):
                    dx = float(step.get("dx", 0.15))
                    dy = float(step.get("dy", 0.0))
                    pos = node.get("pos_xyz", [0.0, 0.0, 0.85])
                    ox = float(pos[0])
                    # Orient learned push magnitude toward workspace center (x=0) for full arm reach
                    if abs(dx) > 1e-6:
                        dx = abs(dx) if ox <= 0.0 else -abs(dx)
                    return {
                        "skill": "push_aside",
                        "target": step_target,
                        "dx": dx,
                        "dy": dy,
                        "speed_scale": float(step.get("speed_scale", 0.45)),
                    }

        target_node = objects.get(target, {})
        # Preserve Phase 1 overhead-blocker heuristic so Arm 0 is never weaker than Phase 1.
        if not prefix and not delta:
            blocker_to_push = self._find_overhead_blocker(target_node, objects)
            if blocker_to_push is not None:
                return {
                    "skill": "push_aside",
                    "target": blocker_to_push,
                    "dx": 0.10,
                    "dy": 0.0,
                    "speed_scale": 0.4,
                }

        if isinstance(target_node, dict) and target_node.get("movable", False):
            z_offset = float(delta.get("z_offset", 0.0))
            pitch_deg = float(delta.get("approach_pitch_deg", 0.0))
            speed_scale = float(delta.get("speed_scale", 0.5))
            return {
                "skill": "grasp",
                "target": target,
                "approach": "angled" if pitch_deg > 0.0 else "top_down",
                "z_offset": z_offset,
                "approach_pitch_deg": pitch_deg,
                "speed_scale": speed_scale,
            }

        return {
            "skill": "move_to",
            "target_xyz": [0.0, 0.0, 1.0],
            "speed_scale": 0.5,
        }

    async def generate_json(
        self,
        system_prompt: str,
        user_payload: str,
        image_rgb: np.ndarray | None = None,
    ) -> tuple[str, dict[str, Any]]:
        del system_prompt, image_rgb
        t0 = time.perf_counter()
        try:
            payload = json.loads(user_payload)
        except ValueError as exc:
            raise ProviderConfigError(
                f"MockPlannerProvider requires valid JSON user_payload: {exc}",
                provider=self.name,
                retryable=False,
            ) from exc
        if not isinstance(payload, dict):
            raise ProviderConfigError(
                f"MockPlannerProvider requires a JSON object user_payload, got {type(payload).__name__}",
                provider=self.name,
                retryable=False,
            )
        sg = payload.get("scene_graph", {})
        goal = sg.get("goal", {})
        objects = sg.get("objects", {})
        robot = sg.get("robot", {})

        if self.naive_baseline:
            recent_history = payload.get("recent_history", [])
            retrieved_patches = payload.get("retrieved_patches", [])
            call = self._plan_naive_with_optional_patches(
                goal=goal if isinstance(goal, dict) else {},
                objects=objects if isinstance(objects, dict) else {},
                robot=robot if isinstance(robot, dict) else {},
                recent_history=recent_history if isinstance(recent_history, list) else [],
                retrieved_patches=retrieved_patches if isinstance(retrieved_patches, list) else [],
            )
        else:
            target, destination = _resolve_mock_goal(
                goal if isinstance(goal, dict) else {},
                objects if isinstance(objects, dict) else {},
            )
            holding = robot.get("holding")

            if holding is not None:
                call = {
                    "skill": "place",
                    "destination": destination,
                    "release_height": 0.04,
                    "speed_scale": 0.5,
                }
            else:
                target_node = objects.get(target, {})
                relations = target_node.get("relations", [])
                blocker_to_push: str | None = None
                for rel in relations:
                    if isinstance(rel, str) and rel.startswith("blocked_top_by(") and rel.endswith(")"):
                        cand = rel[len("blocked_top_by(") : -1]
                        cand_node = objects.get(cand)
                        if isinstance(cand_node, dict) and cand_node.get("movable", False):
                            blocker_to_push = cand
                            break

                if blocker_to_push is not None:
                    call = {
                        "skill": "push_aside",
                        "target": blocker_to_push,
                        "dx": 0.10,
                        "dy": 0.0,
                        "speed_scale": 0.4,
                    }
                elif isinstance(target_node, dict) and target_node.get("movable", False):
                    call = {
                        "skill": "grasp",
                        "target": target,
                        "approach": "top_down",
                        "z_offset": 0.0,
                        "approach_pitch_deg": 0.0,
                        "speed_scale": 0.5,
                    }
                else:
                    # Safe fallback: move to workspace center above table without grasping immovable objects
                    call = {
                        "skill": "move_to",
                        "target_xyz": [0.0, 0.0, 1.0],
                        "speed_scale": 0.5,
                    }

        raw_text = json.dumps(call, separators=(",", ":"), allow_nan=False)
        latency_ms = (time.perf_counter() - t0) * 1000.0
        meta = {
            "provider": self.name,
            "model": self.model,
            "latency_ms": round(latency_ms, 2),
            "tokens": {"prompt": 0, "completion": 0, "total": 0},
        }
        return raw_text, meta


class FallbackProvider:
    """Ordered provider fallback chain logging every failed attempt without secrets."""

    def __init__(self, providers: Sequence[PlannerProvider]) -> None:
        if not providers:
            raise ValueError("FallbackProvider requires at least one provider")
        self._providers = list(providers)
        self.name = self._providers[0].name
        self.model = self._providers[0].model

    async def generate_json(
        self,
        system_prompt: str,
        user_payload: str,
        image_rgb: np.ndarray | None = None,
    ) -> tuple[str, dict[str, Any]]:
        failures: list[dict[str, Any]] = []
        for idx, provider in enumerate(self._providers):
            try:
                raw_text, meta = await provider.generate_json(
                    system_prompt, user_payload, image_rgb=image_rgb
                )
                enriched = dict(meta)
                enriched["fallback_attempts"] = list(failures)
                if idx > 0:
                    logger.info(
                        "fallback_succeeded provider=%s model=%s after_failures=%d",
                        enriched.get("provider", provider.name),
                        enriched.get("model", provider.model),
                        len(failures),
                    )
                return raw_text, enriched
            except asyncio.CancelledError:
                raise
            except ProviderError as exc:
                safe_msg = _scrub_secrets(str(exc))
                failure_entry = {
                    "provider": getattr(provider, "name", type(provider).__name__),
                    "model": getattr(provider, "model", "unknown"),
                    "error_type": type(exc).__name__,
                    "message": safe_msg[:200],
                }
                failures.append(failure_entry)
                logger.warning(
                    "provider_attempt_failed provider=%s model=%s error_type=%s detail=%s",
                    failure_entry["provider"],
                    failure_entry["model"],
                    failure_entry["error_type"],
                    failure_entry["message"],
                )

        summary = "; ".join(f"{f['provider']}: {f['error_type']} ({f['message']})" for f in failures)
        raise ProviderUnavailableError(
            f"All {len(self._providers)} planner providers failed: {summary}",
            provider="fallback",
            retryable=False,
        )


def check_provider_readiness(provider_name: str) -> str | None:
    """Return an actionable error string if ``provider_name`` cannot run in this env, else None."""
    name = provider_name.strip().lower()
    if name not in SUPPORTED_PROVIDERS:
        return f"Unsupported provider {provider_name!r}. Choose one of: {', '.join(SUPPORTED_PROVIDERS)}."
    if name == "gemini" and not os.environ.get("GEMINI_API_KEY", "").strip():
        return (
            "Provider 'gemini' requires GEMINI_API_KEY in the shell environment "
            "(never loaded from .env files). Export GEMINI_API_KEY or run with --provider mock."
        )
    if name == "groq" and not os.environ.get("GROQ_API_KEY", "").strip():
        return (
            "Provider 'groq' requires GROQ_API_KEY in the shell environment "
            "(never loaded from .env files). Export GROQ_API_KEY or run with --provider mock."
        )
    if name == "mlx_vlm" and importlib.util.find_spec("mlx_vlm") is None:
        return (
            "Provider 'mlx_vlm' requires optional package 'mlx-vlm' (not installed in this venv). "
            "Install on Apple Silicon macOS with 'pip install -U mlx-vlm' or use --provider mock."
        )
    return None


def _build_single_provider(
    provider_name: str,
    *,
    model: str | None = None,
    timeout_s: float = 15.0,
    max_retries: int = 2,
    transport: httpx.AsyncBaseTransport | None = None,
    naive_baseline: bool = False,
) -> PlannerProvider:
    name = provider_name.strip().lower()
    if name == "mock":
        return MockPlannerProvider(
            model=model or "deterministic-scene-graph-v1",
            naive_baseline=naive_baseline,
        )
    if name == "gemini":
        return GeminiProvider(
            model=model,
            timeout_s=timeout_s,
            max_retries=max_retries,
            transport=transport,
        )
    if name == "groq":
        return GroqProvider(
            model=model,
            timeout_s=timeout_s,
            max_retries=max_retries,
            transport=transport,
        )
    if name == "mlx_vlm":
        return MlxVlmProvider(model=model, timeout_s=timeout_s)
    raise ValueError(
        f"Unsupported provider {provider_name!r}. Supported: {', '.join(SUPPORTED_PROVIDERS)}"
    )


def create_provider(
    provider_name: str,
    *,
    model: str | None = None,
    fallback_provider: str | None = None,
    fallback_model: str | None = None,
    timeout_s: float = 15.0,
    max_retries: int = 2,
    transport: httpx.AsyncBaseTransport | None = None,
    naive_baseline: bool = False,
) -> PlannerProvider:
    """Factory creating a configured PlannerProvider (with optional ordered fallback)."""
    primary = _build_single_provider(
        provider_name,
        model=model,
        timeout_s=timeout_s,
        max_retries=max_retries,
        transport=transport,
        naive_baseline=naive_baseline,
    )
    if fallback_provider:
        secondary = _build_single_provider(
            fallback_provider,
            model=fallback_model,
            timeout_s=timeout_s,
            max_retries=max_retries,
            transport=transport,
            naive_baseline=naive_baseline,
        )
        return FallbackProvider([primary, secondary])
    return primary
