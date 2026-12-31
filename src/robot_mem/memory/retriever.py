"""Three-stage filtered episodic memory retriever and <400-token prompt formatter."""

from __future__ import annotations

import json
import logging
import math
import re
from collections.abc import Sequence
from typing import Any

from robot_mem.contracts import ScenarioName, VerifierSignal
from robot_mem.memory.recovery import clamp_recovery_patch
from robot_mem.memory.schema import RetrievedPatch
from robot_mem.memory.store import EpisodicMemoryStore, build_embedding_text

logger = logging.getLogger(__name__)
_ALNUM_RUN_RE = re.compile(r"[A-Za-z0-9]+")
_NON_WS_NON_ALNUM_RE = re.compile(r"[^\sA-Za-z0-9]")


def extract_spatial_relations(scene_graph: dict[str, Any]) -> list[str]:
    """Extract sorted unique symbolic relation strings from a Scene Graph dict."""
    objects = scene_graph.get("objects", {})
    if not isinstance(objects, dict):
        return []
    rels: set[str] = set()
    for name in sorted(objects.keys()):
        node = objects[name]
        if isinstance(node, dict):
            for rel in node.get("relations", []):
                if isinstance(rel, str) and rel:
                    rels.add(f"{name}:{rel}")
    return sorted(rels)


def estimate_tokens(text: str) -> int:
    """Conservative encoding-independent subword token upper bound.

    Charges ``ceil(len(run) / 3)`` per alphanumeric run plus ``1`` per non-whitespace
    punctuation/Unicode symbol so long unbroken strings cannot undercount BPE tokens.
    """
    if not text:
        return 0
    alnum_tokens = sum(math.ceil(len(m.group(0)) / 3) for m in _ALNUM_RUN_RE.finditer(text))
    sym_tokens = len(_NON_WS_NON_ALNUM_RE.findall(text))
    return alnum_tokens + sym_tokens


def _jaccard_overlap(active_tags: set[str], stored_tags: set[str]) -> float:
    if not active_tags and not stored_tags:
        return 0.0
    union = active_tags | stored_tags
    if not union:
        return 0.0
    return float(len(active_tags & stored_tags)) / float(len(union))


class MemoryRetriever:
    """Three-stage filtered retriever: SQL symbolic filter -> sqlite-vec cosine -> utility re-rank."""

    def __init__(self, store: EpisodicMemoryStore) -> None:
        self.store = store

    def retrieve(
        self,
        scene_graph: dict[str, Any],
        *,
        scenario: ScenarioName,
        skill_name: str | None = None,
        verifier_signal: VerifierSignal | None = None,
        top_k: int = 3,
    ) -> list[RetrievedPatch]:
        """Retrieve up to ``top_k`` verified patches ranked by weighted utility score."""
        if isinstance(top_k, bool) or not isinstance(top_k, int) or top_k < 1:
            raise ValueError(f"top_k must be an integer >= 1, got {top_k!r}")

        objects = scene_graph.get("objects", {})
        active_tags = sorted(objects.keys()) if isinstance(objects, dict) else []
        goal = scene_graph.get("goal", {})
        instruction = (
            str(goal.get("instruction", ""))
            if isinstance(goal, dict)
            else ""
        )
        spatial_relations = extract_spatial_relations(scene_graph)

        # Stage 1: parameterized SQL symbolic filter (verified_success = 1)
        candidates = self.store.list_verified_candidates(
            scenario=scenario,
            object_tags=active_tags,
            skill_name=skill_name,
            verifier_signal=verifier_signal,
        )
        if not candidates:
            return []

        # Stage 2: sqlite-vec cosine vector rank over Stage-1 candidates
        query_text = build_embedding_text(
            scenario=scenario,
            instruction=instruction,
            spatial_relations=spatial_relations,
            verifier_signal=verifier_signal,
        )
        query_vec = self.store.embedder.embed(query_text)
        distances = self.store.query_vector_distances(
            query_vec, [rec.episode_id for rec in candidates]
        )

        # Stage 3: utility re-rank = 0.5*vec_sim + 0.3*success_rate_on_reuse + 0.2*object_overlap
        active_set = set(active_tags)
        ranked: list[RetrievedPatch] = []
        for rec in candidates:
            try:
                safe_patch = clamp_recovery_patch(rec.recovery_patch)
            except ValueError as exc:
                logger.warning("Skipping unclampable candidate patch %r: %s", rec.episode_id, exc)
                continue
            dist = distances.get(rec.episode_id, 1.0)
            vec_sim = min(1.0, max(0.0, 1.0 - float(dist)))
            overlap = _jaccard_overlap(active_set, set(rec.object_tags))
            score = (
                0.5 * vec_sim
                + 0.3 * float(rec.success_rate_on_reuse)
                + 0.2 * overlap
            )
            ranked.append(
                RetrievedPatch(
                    episode_id=rec.episode_id,
                    scenario=rec.scenario,
                    verifier_signal=rec.verifier_signal,
                    failed_skill_name=rec.failed_skill_name,
                    root_cause=rec.root_cause,
                    recovery_patch=safe_patch,
                    uses=rec.uses,
                    success_rate_on_reuse=rec.success_rate_on_reuse,
                    vec_sim=round(vec_sim, 6),
                    object_overlap=round(overlap, 6),
                    score=round(score, 6),
                )
            )

        ranked.sort(
            key=lambda item: (-item.score, -item.success_rate_on_reuse, item.episode_id)
        )
        return ranked[:top_k]


def _compact_patch_entry(patch: RetrievedPatch, *, max_root_cause_chars: int) -> dict[str, Any]:
    cause = patch.root_cause
    if len(cause) > max_root_cause_chars:
        cause = cause[: max(0, max_root_cause_chars - 3)] + "..."
    return {
        "patch_id": patch.recovery_patch.patch_id,
        "signal": patch.verifier_signal,
        "type": patch.recovery_patch.patch_type,
        "prefix": patch.recovery_patch.symbolic_prefix,
        "delta": patch.recovery_patch.param_delta,
        "cause": cause,
        "rate": round(float(patch.success_rate_on_reuse), 3),
        "score": round(float(patch.score), 3),
    }


def format_patches_for_prompt(
    patches: Sequence[RetrievedPatch],
    *,
    max_tokens: int = 400,
    max_chars: int = 1400,
) -> str:
    """Format retrieved patches into compact JSON obeying BOTH token and <=1400 char caps."""
    if isinstance(max_tokens, bool) or not isinstance(max_tokens, int) or max_tokens < 1:
        raise ValueError(f"max_tokens must be an integer >= 1, got {max_tokens!r}")
    if isinstance(max_chars, bool) or not isinstance(max_chars, int) or max_chars < 2:
        raise ValueError(f"max_chars must be an integer >= 2, got {max_chars!r}")

    effective_max_chars = min(max_chars, 1400)
    if not patches:
        return "[]"

    items = list(patches)
    while items:
        for cause_cap in (120, 72, 40, 20, 0):
            entries = [_compact_patch_entry(p, max_root_cause_chars=cause_cap) for p in items]
            rendered = json.dumps(entries, separators=(",", ":"), allow_nan=False)
            if len(rendered) <= effective_max_chars and estimate_tokens(rendered) <= max_tokens:
                return rendered
        items.pop()
    return "[]"
