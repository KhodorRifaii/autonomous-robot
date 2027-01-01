"""Async System-2 VLM/LLM planner, strict SkillCall parser, and episode loop."""

from __future__ import annotations

import asyncio
import json
import logging
import os
import platform
import re
import stat
from collections.abc import Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from robot_mem.learning.residual_policy import ResidualPolicyAdapter

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter, ValidationError

from robot_mem.contracts import (
    VERIFIER_SIGNALS,
    RobotEnvAdapter,
    SafetyError,
    ScenarioName,
    SceneState,
    SkillCall,
    SkillResult,
    VerifierSignal,
)
from robot_mem.memory.recovery import (
    FailureDiagnostician,
    PendingConsolidation,
    consolidate_pending_patches,
    skill_applied_patch,
)
from robot_mem.memory.retriever import MemoryRetriever, extract_spatial_relations
from robot_mem.memory.schema import RetrievedPatch
from robot_mem.memory.store import EpisodicMemoryStore
from robot_mem.planner.prompts import build_system_prompt, build_user_payload
from robot_mem.planner.providers import PlannerProvider, ProviderError, _scrub_secrets
from robot_mem.planner.scene_graph import build_scene_graph
from robot_mem.sim.recorder import RolloutRecorder

logger = logging.getLogger(__name__)

_SKILL_CALL_ADAPTER: TypeAdapter[SkillCall] = TypeAdapter(SkillCall)
_FENCE_RE = re.compile(r"^\s*```(?:json|JSON)?\s*\n?(.*?)\n?\s*```\s*$", re.DOTALL)
_MAX_RAW_OUTPUT_CHARS = 65_536
_FAILED_STATUSES: frozenset[str] = frozenset(
    {"REJECTED_BY_SAFETY", "EXECUTION_FAILED", "TIMEOUT"}
)
_MACOS_ALLOWED_SYSTEM_SYMLINKS: frozenset[Path] = frozenset(
    {Path("/tmp"), Path("/var"), Path("/etc")}
)


def _sanitize_utf8_str(text: str) -> str:
    """Replace lone UTF-16 surrogates so strict UTF-8 / JSON serialization never fails."""
    return text.encode("utf-8", errors="replace").decode("utf-8")


def _sanitize_utf8_value(value: Any) -> Any:
    """Recursively sanitize strings inside metadata dicts/lists against lone surrogates."""
    if isinstance(value, str):
        return _sanitize_utf8_str(value)
    if isinstance(value, dict):
        return {
            (_sanitize_utf8_str(k) if isinstance(k, str) else k): _sanitize_utf8_value(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_sanitize_utf8_value(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_sanitize_utf8_value(item) for item in value)
    return value


class PlannerError(RuntimeError):
    """Raised when System2Planner exhausts bounded replans on invalid model output."""

    def __init__(
        self,
        message: str,
        *,
        attempts: int,
        last_raw_output: str | None = None,
        last_reason: str = "",
    ) -> None:
        super().__init__(message)
        self.attempts = attempts
        self.last_raw_output = last_raw_output
        self.last_reason = last_reason


def _sanitize_snippet(text: str, max_len: int = 240) -> str:
    active_secrets = tuple(
        val
        for val in (
            os.environ.get("GEMINI_API_KEY", "").strip(),
            os.environ.get("GROQ_API_KEY", "").strip(),
        )
        if val
    )
    clean = _scrub_secrets(str(text), secrets=active_secrets)
    if len(clean) > max_len:
        return clean[:max_len] + "...<truncated>"
    return clean


def _reject_json_constant(token: str) -> Any:
    raise ValueError(f"Non-finite JSON constant {token!r} is forbidden")


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Strip optional markdown code fences, parse strict JSON (no NaN/Inf), require dict.

    Rejects arbitrary surrounding prose or trailing junk so malformed VLM output
    triggers bounded structured replanning instead of silent substring scraping.
    """
    if not isinstance(raw_text, str):
        raise ValueError(f"Expected string output from provider, got {type(raw_text).__name__}")
    if len(raw_text) > _MAX_RAW_OUTPUT_CHARS:
        raise ValueError(
            f"Provider output length {len(raw_text)} exceeds limit {_MAX_RAW_OUTPUT_CHARS}"
        )
    stripped = raw_text.strip()
    if not stripped:
        raise ValueError("Provider returned empty output")

    match = _FENCE_RE.match(stripped)
    candidate = match.group(1).strip() if match else stripped

    try:
        parsed = json.loads(candidate, parse_constant=_reject_json_constant)
    except (ValueError, RecursionError) as err:
        raise ValueError(f"Invalid or excessively nested JSON output: {err}") from err

    if not isinstance(parsed, dict):
        raise ValueError(f"Expected top-level JSON object, got {type(parsed).__name__}")
    return parsed


class EpisodeStepLog(BaseModel):
    """Structured per-step trace written to JSONL and retained in EpisodeTrace."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    seed: int
    step_index: int
    scene_graph: dict[str, Any]
    skill_call: dict[str, Any] | None = None
    skill_result: dict[str, Any] | None = None
    provider_meta: dict[str, Any] = Field(default_factory=dict)
    planner_error: str | None = None


class EpisodeTrace(BaseModel):
    """Summary and per-step trace of one headless System-2 + System-1 episode."""

    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)

    seed: int
    scene_id: str
    scenario: str = "clean"
    task_success: bool
    first_try_success: bool = False
    had_failure: bool = False
    recovered_after_failure: bool = False
    steps_executed: int
    safety_violations: int
    total_planner_latency_ms: float
    avg_planner_latency_ms: float
    providers_used: list[str]
    reused_patch_ids: list[str] = Field(default_factory=list)
    consolidated_patch_ids: list[str] = Field(default_factory=list)
    residual_policy_applied_steps: int = 0
    mp4_path: str | None = None
    jsonl_path: str | None = None
    error: str | None = None
    steps: list[EpisodeStepLog]


class System2Planner:
    """Async System-2 VLM/LLM planner with strict SkillCall validation & bounded replanning."""

    def __init__(
        self,
        provider: PlannerProvider,
        *,
        max_replans_per_step: int = 3,
        workspace_bounds: dict[str, list[float]] | None = None,
        max_history: int = 5,
    ) -> None:
        if (
            isinstance(max_replans_per_step, bool)
            or not isinstance(max_replans_per_step, int)
            or max_replans_per_step < 1
        ):
            raise ValueError("max_replans_per_step must be an integer >= 1")
        if isinstance(max_history, bool) or not isinstance(max_history, int) or max_history < 0:
            raise ValueError("max_history must be a non-negative integer")
        self.provider = provider
        self.max_replans_per_step = max_replans_per_step
        self.workspace_bounds = workspace_bounds
        self.max_history = max_history

    async def plan_next(
        self,
        state: SceneState,
        history: list[SkillResult],
        last_error: SafetyError | None = None,
        image_rgb: np.ndarray | None = None,
        *,
        retrieved_patches: Sequence[RetrievedPatch] | Sequence[dict[str, Any]] | None = None,
    ) -> tuple[SkillCall, dict[str, Any]]:
        """Generate and validate the next ``SkillCall`` for ``state``.

        Returns:
            ``(skill_call, provider_meta)`` where ``provider_meta`` contains
            ``provider``, ``model``, ``latency_ms``, ``tokens``, and ``replan_attempts``.

        Raises:
            PlannerError: If the model fails to emit valid ``SkillCall`` JSON within
                ``max_replans_per_step`` attempts.
            ProviderError: If the underlying provider fails after its own bounded retries.
        """
        scene_graph = build_scene_graph(state)
        system_prompt = build_system_prompt(self.workspace_bounds)

        parse_feedback: str | None = None
        last_raw: str | None = None
        last_reason = ""
        total_latency_ms = 0.0
        total_tokens = {"prompt": 0, "completion": 0, "total": 0}
        last_meta: dict[str, Any] = {}

        for attempt in range(1, self.max_replans_per_step + 1):
            user_payload = build_user_payload(
                scene_graph,
                history,
                last_error=last_error,
                parse_feedback=parse_feedback,
                max_history=self.max_history,
                retrieved_patches=retrieved_patches,
            )
            try:
                raw_text, meta = await self.provider.generate_json(
                    system_prompt,
                    user_payload,
                    image_rgb=image_rgb,
                )
            except asyncio.CancelledError:
                raise

            last_raw = raw_text
            last_meta = dict(meta)
            total_latency_ms += float(meta.get("latency_ms", 0.0) or 0.0)
            tok = meta.get("tokens")
            if isinstance(tok, dict):
                total_tokens["prompt"] += int(tok.get("prompt", 0) or 0)
                total_tokens["completion"] += int(tok.get("completion", 0) or 0)
                total_tokens["total"] += int(tok.get("total", 0) or 0)

            try:
                parsed_dict = extract_json_object(raw_text)
                skill_call: SkillCall = _SKILL_CALL_ADAPTER.validate_python(parsed_dict)
            except (ValueError, ValidationError) as exc:
                if isinstance(exc, ValidationError) and exc.errors():
                    first = exc.errors()[0]
                    loc = ".".join(str(p) for p in first.get("loc", ()))
                    msg = first.get("msg", str(exc))
                    last_reason = f"Schema validation error at '{loc}': {msg}" if loc else f"Schema validation error: {msg}"
                else:
                    last_reason = str(exc)
                last_reason = _sanitize_snippet(last_reason, max_len=240)
                parse_feedback = (
                    f"Previous output was invalid ({last_reason}). "
                    "Return ONLY a single strict JSON object matching one allowed SkillCall "
                    "(move_to, grasp, place, or push_aside) with no extra keys or prose."
                )
                logger.warning(
                    "planner_parse_retry attempt=%d/%d provider=%s reason=%s",
                    attempt,
                    self.max_replans_per_step,
                    last_meta.get("provider", getattr(self.provider, "name", "unknown")),
                    last_reason,
                )
                continue

            combined_meta = dict(last_meta)
            combined_meta["latency_ms"] = round(total_latency_ms, 2)
            combined_meta["tokens"] = total_tokens
            combined_meta["replan_attempts"] = attempt
            return skill_call, combined_meta

        raise PlannerError(
            f"System2Planner failed to obtain a valid SkillCall after "
            f"{self.max_replans_per_step} attempts (last error: {last_reason})",
            attempts=self.max_replans_per_step,
            last_raw_output=_sanitize_snippet(last_raw or "", max_len=240),
            last_reason=last_reason,
        )


def _append_jsonl_line(
    jsonl_path: Path,
    record: dict[str, Any],
    *,
    root_dir: Path | None = None,
) -> None:
    """Append one strict JSON line safely, refusing symlinks, hard links, and root escapes."""
    raw = str(jsonl_path)
    if not raw or "\x00" in raw:
        raise ValueError("jsonl_path must be a non-empty path without null bytes")
    if ".." in jsonl_path.parts:
        raise ValueError("jsonl_path must not contain parent-directory traversal ('..')")

    abs_unnormalized = jsonl_path if jsonl_path.is_absolute() else (Path.cwd() / jsonl_path)
    is_darwin = platform.system() == "Darwin"

    # Walk every parent directory component to reject user-controlled symlinks even when root_dir is None.
    parent_unnormalized = abs_unnormalized.parent
    current = Path(parent_unnormalized.anchor) if parent_unnormalized.anchor else Path("/")
    parent_parts = (
        parent_unnormalized.parts[1:] if parent_unnormalized.anchor else parent_unnormalized.parts
    )
    for part in parent_parts:
        current = current / part
        if current.is_symlink():
            if is_darwin and current in _MACOS_ALLOWED_SYSTEM_SYMLINKS and current != parent_unnormalized:
                continue
            raise ValueError(f"Refusing symlinked parent directory for JSONL path: {current}")
        if current.exists() and not current.is_dir():
            raise ValueError(f"JSONL parent path component is not a directory: {current}")

    if abs_unnormalized.is_symlink():
        raise ValueError(f"Refusing to write to symlinked JSONL path: {jsonl_path}")

    resolved = abs_unnormalized.resolve()
    if root_dir is not None:
        resolved_root = root_dir.resolve()
        try:
            resolved.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError(
                f"jsonl_path '{resolved}' escapes allowed root_dir '{resolved_root}'"
            ) from exc

    resolved.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(record, separators=(",", ":"), allow_nan=False) + "\n"
    flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(resolved), flags, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
            raise ValueError(
                f"Refusing non-regular or hard-linked JSONL file (nlink={st.st_nlink}): {resolved}"
            )
        fh = os.fdopen(fd, "w", encoding="utf-8")
    except BaseException:
        os.close(fd)
        raise
    with fh:
        fh.write(line)
        fh.flush()


async def run_episode(
    adapter: RobotEnvAdapter,
    planner: System2Planner,
    seed: int,
    max_steps: int = 12,
    record_mp4_path: Path | None = None,
    *,
    record_root_dir: Path | None = None,
    jsonl_path: Path | None = None,
    jsonl_root_dir: Path | None = None,
    send_image: bool = False,
    close_adapter: bool = True,
    scenario: ScenarioName | None = None,
    memory_store: EpisodicMemoryStore | None = None,
    retriever: MemoryRetriever | None = None,
    diagnostician: FailureDiagnostician | None = None,
    residual_policy: ResidualPolicyAdapter | None = None,
) -> EpisodeTrace:
    """Run one bounded System-2 -> SafetyGate -> System-1 episode cleanly.

    Stops immediately on ``state.goal.success`` (``task_success=True``), appends
    every step to ``jsonl_path`` when given, and guarantees recorder detach/close
    and ``adapter.close()`` inside ``finally``.

    When Phase 2 memory components (``memory_store``, ``retriever``, ``diagnostician``)
    are supplied, proactively retrieves verified patches before Step 0, diagnoses
    mid-episode failures with clamped patches, consolidates verified patches ONLY
    on ``task_success=True``, and updates reuse utility/decay on retrieved patches.
    """
    if isinstance(max_steps, bool) or not isinstance(max_steps, int) or max_steps < 1:
        raise ValueError("max_steps must be an integer >= 1")
    if isinstance(seed, bool) or not isinstance(seed, int):
        raise ValueError("seed must be an integer")

    effective_scenario: ScenarioName = (
        scenario
        if scenario is not None
        else getattr(adapter, "scenario", "clean")
    )
    active_retriever = retriever or (
        MemoryRetriever(memory_store) if memory_store is not None else None
    )

    recorder: RolloutRecorder | None = None
    recorder_attached = False
    steps_log: list[EpisodeStepLog] = []
    history: list[SkillResult] = []
    last_error: SafetyError | None = None
    safety_violations = 0
    total_latency_ms = 0.0
    planner_calls = 0
    providers_used: list[str] = []
    episode_error: str | None = None
    scene_id = f"seed_{seed}"
    task_success = False
    had_failure = False
    last_verifier_signal = "ok"
    residual_policy_applied_steps = 0

    active_patches: list[RetrievedPatch] = []
    retrieved_patch_map: dict[str, RetrievedPatch] = {}
    shown_patch_ids: list[str] = []
    applied_patch_ids: set[str] = set()
    reuse_outcomes: dict[str, bool] = {}
    failed_reused_ids: set[str] = set()
    pending_consolidations: list[PendingConsolidation] = []
    consolidated_patch_ids: list[str] = []

    try:
        if record_mp4_path is not None:
            recorder = RolloutRecorder(
                record_mp4_path,
                fps=20,
                capture_every=2,
                root_dir=record_root_dir,
            )
            if hasattr(adapter, "attach_recorder"):
                adapter.attach_recorder(recorder)  # type: ignore[attr-defined]
                recorder_attached = True

        state = adapter.reset(seed=seed)
        scene_id = state.scene_id
        task_success = bool(state.goal.success)

        # Proactive Step-0 memory retrieval for Trial 2+ first-try recovery
        if active_retriever is not None and not task_success:
            initial_sg = build_scene_graph(state)
            proactive = active_retriever.retrieve(
                initial_sg,
                scenario=effective_scenario,
                top_k=3,
            )
            if proactive:
                active_patches = list(proactive)
                for p in proactive:
                    retrieved_patch_map[p.episode_id] = p

        for step_idx in range(max_steps):
            if state.goal.success:
                task_success = True
                break

            scene_graph = build_scene_graph(state)
            image_rgb: np.ndarray | None = None
            if send_image:
                image_rgb = adapter.render_rgb()

            try:
                skill_call, provider_meta = await planner.plan_next(
                    state,
                    history,
                    last_error=last_error,
                    image_rgb=image_rgb,
                    retrieved_patches=active_patches if active_patches else None,
                )
            except asyncio.CancelledError:
                raise
            except (PlannerError, ProviderError) as exc:
                episode_error = _sanitize_utf8_str(str(exc))
                err_step = EpisodeStepLog(
                    seed=seed,
                    step_index=step_idx,
                    scene_graph=scene_graph,
                    skill_call=None,
                    skill_result=None,
                    provider_meta={},
                    planner_error=episode_error,
                )
                steps_log.append(err_step)
                if jsonl_path is not None:
                    _append_jsonl_line(
                        jsonl_path, err_step.model_dump(), root_dir=jsonl_root_dir
                    )
                break

            for p in active_patches:
                if p.episode_id in retrieved_patch_map and p.episode_id not in shown_patch_ids:
                    shown_patch_ids.append(p.episode_id)

            provider_meta = _sanitize_utf8_value(provider_meta)
            planner_calls += 1
            total_latency_ms += float(provider_meta.get("latency_ms", 0.0) or 0.0)
            prov_tag = _sanitize_utf8_str(
                f"{provider_meta.get('provider', 'unknown')}:{provider_meta.get('model', 'unknown')}"
            )
            if prov_tag not in providers_used:
                providers_used.append(prov_tag)

            base_call_dict = skill_call.model_dump()
            if residual_policy is not None:
                try:
                    skill_call = residual_policy.refine_skill_call(
                        skill_call,
                        state,
                        scene_graph=scene_graph,
                        last_verifier_signal=last_verifier_signal,
                        step_index=step_idx,
                        max_steps=max_steps,
                        safety_gate=getattr(adapter, "safety_gate", None),
                    )
                    residual_policy_applied_steps += 1
                except ValueError as exc:
                    logger.warning(
                        "residual_policy_refinement_fallback step=%d reason=%s",
                        step_idx,
                        _sanitize_utf8_str(str(exc)),
                    )

            result = adapter.execute_skill(skill_call)
            history.append(result)
            last_verifier_signal = str(result.verifier_signal)

            call_dict = skill_call.model_dump()
            for pending_item in pending_consolidations:
                cand_patch = pending_item.diagnosis.candidate_patch
                matched_call = (
                    call_dict
                    if skill_applied_patch(call_dict, cand_patch)
                    else (
                        base_call_dict
                        if residual_policy is not None
                        and skill_applied_patch(base_call_dict, cand_patch)
                        else call_dict
                    )
                )
                pending_item.post_diagnosis_skills.append((matched_call, bool(result.ok)))
                if result.ok and skill_applied_patch(matched_call, cand_patch):
                    pending_item.effect_verified = True
            for p in active_patches:
                if p.episode_id in retrieved_patch_map and (
                    skill_applied_patch(call_dict, p.recovery_patch)
                    or (
                        residual_policy is not None
                        and skill_applied_patch(base_call_dict, p.recovery_patch)
                    )
                ):
                    applied_patch_ids.add(p.episode_id)

            if result.status == "REJECTED_BY_SAFETY" or result.safety_error is not None:
                safety_violations += 1

            if not result.ok:
                had_failure = True

            if result.status in _FAILED_STATUSES:
                last_error = result.safety_error
            else:
                last_error = None

            step_entry = EpisodeStepLog(
                seed=seed,
                step_index=step_idx,
                scene_graph=scene_graph,
                skill_call=call_dict,
                skill_result=result.model_dump(),
                provider_meta=provider_meta,
                planner_error=None,
            )
            steps_log.append(step_entry)
            if jsonl_path is not None:
                _append_jsonl_line(
                    jsonl_path, step_entry.model_dump(), root_dir=jsonl_root_dir
                )

            state = result.state_after
            task_success = bool(state.goal.success or result.task_success)
            if task_success:
                break

            # Reactive failure attribution & recovery patch lookup/diagnosis
            if not result.ok:
                sig_raw = result.verifier_signal
                sig: VerifierSignal = (
                    sig_raw if sig_raw in VERIFIER_SIGNALS else "runtime_exception"  # type: ignore[assignment]
                )
                # Penalize a reused patch ONLY if the same failure signal recurs after it was applied
                for p in active_patches:
                    if (
                        p.episode_id in retrieved_patch_map
                        and p.episode_id in applied_patch_ids
                        and p.verifier_signal == sig
                        and p.episode_id not in failed_reused_ids
                    ):
                        reuse_outcomes[p.episode_id] = False
                        failed_reused_ids.add(p.episode_id)

                post_sg = build_scene_graph(state)
                recovered_patches: list[RetrievedPatch] = []
                if active_retriever is not None:
                    candidates = active_retriever.retrieve(
                        post_sg,
                        scenario=effective_scenario,
                        skill_name=skill_call.skill,
                        verifier_signal=sig,
                        top_k=3,
                    )
                    recovered_patches = [
                        c for c in candidates if c.episode_id not in failed_reused_ids
                    ]

                if recovered_patches:
                    active_patches = recovered_patches
                    for p in recovered_patches:
                        retrieved_patch_map[p.episode_id] = p
                elif diagnostician is not None:
                    diagnosis = diagnostician.diagnose(
                        post_sg,
                        scenario=effective_scenario,
                        failed_skill=skill_call,
                        verifier_signal=sig,
                        safety_error=result.safety_error,
                    )
                    if diagnosis is not None:
                        pending_consolidations.append(
                            PendingConsolidation(
                                scenario=effective_scenario,
                                task_name=f"{effective_scenario}_pick_place",
                                instruction=state.goal.instruction,
                                object_tags=sorted(post_sg.get("objects", {}).keys()),
                                spatial_relations=extract_spatial_relations(post_sg),
                                failed_skill_name=skill_call.skill,
                                failed_skill_args=call_dict,
                                diagnosis=diagnosis,
                            )
                        )
                        active_patches = [
                            RetrievedPatch(
                                episode_id=diagnosis.candidate_patch.patch_id,
                                scenario=effective_scenario,
                                verifier_signal=diagnosis.verifier_signal,
                                failed_skill_name=skill_call.skill,
                                root_cause=diagnosis.root_cause,
                                recovery_patch=diagnosis.candidate_patch,
                                uses=1,
                                success_rate_on_reuse=1.0,
                                vec_sim=1.0,
                                object_overlap=1.0,
                                score=1.0,
                            )
                        ]

        # Post-episode verified-only consolidation & single per-episode reuse utility updates
        # (completely skipped on provider/planner outages)
        if memory_store is not None and episode_error is None:
            for pid in shown_patch_ids:
                outcome = reuse_outcomes.get(pid, task_success)
                memory_store.record_reuse_outcome(pid, succeeded=outcome)
            consolidated_patch_ids = consolidate_pending_patches(
                memory_store,
                pending_consolidations,
                task_success=task_success,
                reused_patch_ids=shown_patch_ids,
            )
    finally:
        if recorder_attached and hasattr(adapter, "attach_recorder"):
            try:
                adapter.attach_recorder(None)  # type: ignore[attr-defined]
            except Exception:
                logger.exception("Failed to detach RolloutRecorder")
        if recorder is not None:
            try:
                recorder.close()
            except Exception:
                logger.exception("Failed to close RolloutRecorder")
        if close_adapter:
            try:
                adapter.close()
            except Exception:
                logger.exception("Failed to close RobotEnvAdapter")

    avg_latency = (total_latency_ms / planner_calls) if planner_calls > 0 else 0.0
    return EpisodeTrace(
        seed=seed,
        scene_id=scene_id,
        scenario=effective_scenario,
        task_success=task_success,
        first_try_success=bool(task_success and not had_failure),
        had_failure=had_failure,
        recovered_after_failure=bool(had_failure and task_success),
        steps_executed=len(history),
        safety_violations=safety_violations,
        total_planner_latency_ms=round(total_latency_ms, 2),
        avg_planner_latency_ms=round(avg_latency, 2),
        providers_used=providers_used,
        reused_patch_ids=shown_patch_ids,
        consolidated_patch_ids=consolidated_patch_ids,
        residual_policy_applied_steps=residual_policy_applied_steps,
        mp4_path=str(recorder.output_path) if recorder is not None else None,
        jsonl_path=str(jsonl_path.resolve()) if jsonl_path is not None else None,
        error=episode_error,
        steps=steps_log,
    )
