"""REFLECT-style failure diagnostician, SafetyGate-bound patch clamping, and consolidation."""

from __future__ import annotations

import math
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

from robot_mem.contracts import (
    SafetyError,
    ScenarioName,
    SkillCall,
    VerifierSignal,
)
from robot_mem.memory.schema import (
    EpisodeMemoryRecord,
    FailureDiagnosis,
    RecoveryPatch,
)
from robot_mem.sim.safety import (
    ALLOWED_SKILLS,
    FORBIDDEN_RAW_KEYS,
    PARAM_BOUNDS,
    SPEED_BOUNDS,
)

if TYPE_CHECKING:
    from robot_mem.memory.store import EpisodicMemoryStore

_ALLOWED_DELTA_BOUNDS: dict[str, tuple[float, float]] = {
    "z_offset": (float(PARAM_BOUNDS["z_offset"][0]), float(PARAM_BOUNDS["z_offset"][1])),
    "approach_pitch_deg": (
        float(PARAM_BOUNDS["approach_pitch_deg"][0]),
        float(PARAM_BOUNDS["approach_pitch_deg"][1]),
    ),
    "release_height": (
        float(PARAM_BOUNDS["release_height"][0]),
        float(PARAM_BOUNDS["release_height"][1]),
    ),
    "dx": (float(PARAM_BOUNDS["dx"][0]), float(PARAM_BOUNDS["dx"][1])),
    "dy": (float(PARAM_BOUNDS["dy"][0]), float(PARAM_BOUNDS["dy"][1])),
    "speed_scale": (
        float(SPEED_BOUNDS["grasp"][0]),
        float(SPEED_BOUNDS["grasp"][1]),
    ),
    "place_speed_scale": (
        float(SPEED_BOUNDS["place"][0]),
        float(SPEED_BOUNDS["place"][1]),
    ),
}


def _normalize_key(key: str) -> str:
    nfkc = unicodedata.normalize("NFKC", key)
    stripped = "".join(ch for ch in nfkc if unicodedata.category(ch) != "Cf")
    return stripped.strip().lower()


def _assert_no_forbidden_keys(obj: Any, *, depth: int = 0) -> None:
    if depth > 12:
        raise ValueError("symbolic_prefix payload exceeds maximum nesting depth")
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            if not isinstance(k, str):
                raise ValueError(f"symbolic_prefix keys must be strings, got {type(k).__name__}")
            if _normalize_key(k) in FORBIDDEN_RAW_KEYS:
                raise ValueError(f"Forbidden raw-control key {k!r} is not allowed in RecoveryPatch")
            _assert_no_forbidden_keys(v, depth=depth + 1)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _assert_no_forbidden_keys(item, depth=depth + 1)


def _clamp_val(val: float, lo: float, hi: float) -> float:
    return round(min(max(float(val), lo), hi), 6)


def clamp_recovery_patch(patch: RecoveryPatch) -> RecoveryPatch:
    """Clamp every continuous param_delta inside SafetyGate bounds and vet symbolic_prefix.

    Raises ``ValueError`` if ``symbolic_prefix`` contains forbidden raw-control keys
    or unknown skills, or if ``param_delta`` contains unknown parameter names.
    """
    cleaned_prefix: list[dict[str, Any]] = []
    for idx, step in enumerate(patch.symbolic_prefix):
        if not isinstance(step, dict):
            raise ValueError(f"symbolic_prefix[{idx}] must be a dict")
        _assert_no_forbidden_keys(step)

        skill = step.get("skill")
        if not isinstance(skill, str) or skill not in ALLOWED_SKILLS:
            raise ValueError(
                f"symbolic_prefix[{idx}].skill={skill!r} not in allowlist {sorted(ALLOWED_SKILLS)}"
            )

        clamped_step = dict(step)
        if "speed_scale" in clamped_step:
            raw_spd = clamped_step["speed_scale"]
            if isinstance(raw_spd, bool) or not isinstance(raw_spd, (int, float)) or not math.isfinite(raw_spd):
                raise ValueError(f"symbolic_prefix[{idx}].speed_scale must be a finite number")
            spd_lo, spd_hi = SPEED_BOUNDS[skill]
            clamped_step["speed_scale"] = _clamp_val(float(raw_spd), float(spd_lo), float(spd_hi))

        for pname in ("z_offset", "approach_pitch_deg", "release_height", "dx", "dy"):
            if pname in clamped_step:
                raw_p = clamped_step[pname]
                if isinstance(raw_p, bool) or not isinstance(raw_p, (int, float)) or not math.isfinite(raw_p):
                    raise ValueError(f"symbolic_prefix[{idx}].{pname} must be a finite number")
                p_lo, p_hi = PARAM_BOUNDS[pname]
                clamped_step[pname] = _clamp_val(float(raw_p), float(p_lo), float(p_hi))

        if skill == "push_aside":
            dx = float(clamped_step.get("dx", 0.0))
            dy = float(clamped_step.get("dy", 0.0))
            if math.hypot(dx, dy) < 1e-6:
                raise ValueError(f"symbolic_prefix[{idx}] push_aside requires non-zero (dx, dy)")

        cleaned_prefix.append(clamped_step)

    cleaned_delta: dict[str, float] = {}
    for key, val in patch.param_delta.items():
        if key not in _ALLOWED_DELTA_BOUNDS:
            raise ValueError(
                f"Unknown recovery param_delta key {key!r}; allowed: {sorted(_ALLOWED_DELTA_BOUNDS)}"
            )
        lo, hi = _ALLOWED_DELTA_BOUNDS[key]
        cleaned_delta[key] = _clamp_val(float(val), lo, hi)

    return RecoveryPatch(
        patch_id=patch.patch_id,
        patch_type=patch.patch_type,
        symbolic_prefix=cleaned_prefix,
        param_delta=cleaned_delta,
        root_cause=patch.root_cause,
    )


def _find_movable_obstacle(scene_graph: dict[str, Any]) -> tuple[str | None, float]:
    """Identify the movable blocking object name and its current X coordinate."""
    objects = scene_graph.get("objects", {})
    goal = scene_graph.get("goal", {})
    target = goal.get("target_object", "red_cube")

    target_node = objects.get(target) if isinstance(objects, dict) else None
    if isinstance(target_node, dict):
        for rel in target_node.get("relations", []):
            if isinstance(rel, str) and rel.startswith("blocked_top_by(") and rel.endswith(")"):
                cand = rel[len("blocked_top_by(") : -1]
                node = objects.get(cand)
                if isinstance(node, dict) and node.get("movable", False):
                    pos = node.get("pos_xyz", [0.0, 0.0, 0.85])
                    return cand, float(pos[0])

    if isinstance(objects, dict):
        obs = objects.get("obstacle")
        if isinstance(obs, dict) and obs.get("movable", False):
            pos = obs.get("pos_xyz", [0.0, 0.0, 0.85])
            return "obstacle", float(pos[0])
    return None, 0.0


class FailureDiagnostician:
    """REFLECT-style deterministic failure diagnostician producing clamped RecoveryPatches."""

    def diagnose(
        self,
        scene_graph: dict[str, Any],
        *,
        scenario: ScenarioName,
        failed_skill: SkillCall | dict[str, Any] | None,
        verifier_signal: VerifierSignal,
        safety_error: SafetyError | None = None,
    ) -> FailureDiagnosis | None:
        """Map an observed failure signature to a structured root cause and clamped patch."""
        del failed_skill
        if verifier_signal == "ok":
            return None

        if verifier_signal == "blocked_by_obstacle":
            obs_name, obs_x = _find_movable_obstacle(scene_graph)
            if obs_name is None:
                return None
            dx = 0.18 if obs_x <= 0.0 else -0.18
            root_cause = (
                f"Movable obstacle '{obs_name}' overhangs target and blocked top-down grasp; "
                f"push '{obs_name}' aside laterally by dx={dx:+.2f} m before grasping."
            )
            patch = clamp_recovery_patch(
                RecoveryPatch(
                    patch_id=f"{scenario}:blocked_by_obstacle:push_{obs_name}",
                    patch_type="symbolic_prefix",
                    symbolic_prefix=[
                        {
                            "skill": "push_aside",
                            "target": obs_name,
                            "dx": dx,
                            "dy": 0.0,
                            "speed_scale": 0.45,
                        }
                    ],
                    param_delta={},
                    root_cause=root_cause,
                )
            )
            return FailureDiagnosis(
                failure_stage="execution",
                root_cause=root_cause,
                verifier_signal=verifier_signal,
                candidate_patch=patch,
            )

        if verifier_signal == "object_slipped_during_lift":
            root_cause = (
                "Object engaged briefly then slipped out during lift (low upper-surface friction); "
                "grasp deeper (z_offset=-0.012) at lower speed (speed_scale=0.25) and transport gently."
            )
            patch = clamp_recovery_patch(
                RecoveryPatch(
                    patch_id=f"{scenario}:object_slipped_during_lift:deep_slow_grasp",
                    patch_type="param_delta",
                    symbolic_prefix=[],
                    param_delta={
                        "z_offset": -0.012,
                        "speed_scale": 0.25,
                        "place_speed_scale": 0.35,
                    },
                    root_cause=root_cause,
                )
            )
            return FailureDiagnosis(
                failure_stage="execution",
                root_cause=root_cause,
                verifier_signal=verifier_signal,
                candidate_patch=patch,
            )

        if verifier_signal == "target_shifted":
            root_cause = (
                "Target displaced laterally during grasp descent; re-localize from current "
                "SceneGraph coordinates and re-grasp decisively (z_offset=-0.004, speed_scale=0.65)."
            )
            patch = clamp_recovery_patch(
                RecoveryPatch(
                    patch_id=f"{scenario}:target_shifted:relocalize_grasp",
                    patch_type="param_delta",
                    symbolic_prefix=[],
                    param_delta={"z_offset": -0.004, "speed_scale": 0.65},
                    root_cause=root_cause,
                )
            )
            return FailureDiagnosis(
                failure_stage="execution",
                root_cause=root_cause,
                verifier_signal=verifier_signal,
                candidate_patch=patch,
            )

        if verifier_signal == "placement_missed_bin":
            root_cause = (
                "Released object landed outside bin containment zone; lower release_height (0.02) "
                "and reduce placement speed (place_speed_scale=0.35) over live destination center."
            )
            patch = clamp_recovery_patch(
                RecoveryPatch(
                    patch_id=f"{scenario}:placement_missed_bin:low_gentle_release",
                    patch_type="param_delta",
                    symbolic_prefix=[],
                    param_delta={"release_height": 0.02, "place_speed_scale": 0.35},
                    root_cause=root_cause,
                )
            )
            return FailureDiagnosis(
                failure_stage="placement",
                root_cause=root_cause,
                verifier_signal=verifier_signal,
                candidate_patch=patch,
            )

        if verifier_signal == "gripper_closed_empty_after_lift":
            root_cause = (
                "Gripper closed empty without lifting target; descend slightly deeper "
                "(z_offset=-0.010) and slower (speed_scale=0.30) to secure grasp."
            )
            patch = clamp_recovery_patch(
                RecoveryPatch(
                    patch_id=f"{scenario}:gripper_closed_empty_after_lift:deeper_grasp",
                    patch_type="param_delta",
                    symbolic_prefix=[],
                    param_delta={"z_offset": -0.010, "speed_scale": 0.30},
                    root_cause=root_cause,
                )
            )
            return FailureDiagnosis(
                failure_stage="execution",
                root_cause=root_cause,
                verifier_signal=verifier_signal,
                candidate_patch=patch,
            )

        if verifier_signal == "object_dropped":
            root_cause = (
                "Held object slipped during transport before release; re-grasp deeper "
                "(z_offset=-0.012, speed_scale=0.25) and slow placement transit (place_speed_scale=0.30)."
            )
            patch = clamp_recovery_patch(
                RecoveryPatch(
                    patch_id=f"{scenario}:object_dropped:secure_retransport",
                    patch_type="param_delta",
                    symbolic_prefix=[],
                    param_delta={
                        "z_offset": -0.012,
                        "speed_scale": 0.25,
                        "place_speed_scale": 0.30,
                    },
                    root_cause=root_cause,
                )
            )
            return FailureDiagnosis(
                failure_stage="placement",
                root_cause=root_cause,
                verifier_signal=verifier_signal,
                candidate_patch=patch,
            )

        if verifier_signal == "safety_rejected" and safety_error is not None:
            root_cause = (
                f"Skill rejected by SafetyGate ({safety_error.code}); keep parameters strictly "
                "inside workspace and velocity limits."
            )
            patch = clamp_recovery_patch(
                RecoveryPatch(
                    patch_id=f"{scenario}:safety_rejected:{safety_error.code.lower()}",
                    patch_type="param_delta",
                    symbolic_prefix=[],
                    param_delta={"speed_scale": 0.4},
                    root_cause=root_cause,
                )
            )
            return FailureDiagnosis(
                failure_stage="safety",
                root_cause=root_cause,
                verifier_signal=verifier_signal,
                candidate_patch=patch,
            )

        return None


@dataclass
class PendingConsolidation:
    """Candidate failure-recovery entry held in RAM until episode verification succeeds."""

    scenario: ScenarioName
    task_name: str
    instruction: str
    object_tags: list[str]
    spatial_relations: list[str]
    failed_skill_name: str
    failed_skill_args: dict[str, Any]
    diagnosis: FailureDiagnosis
    episode_id: str = field(default="")


def consolidate_pending_patches(
    store: EpisodicMemoryStore | None,
    pending: Sequence[PendingConsolidation],
    *,
    task_success: bool,
) -> list[str]:
    """Persist diagnosed patches ONLY after the episode ends with ``task_success=True``."""
    if store is None or not task_success or not pending:
        return []

    now_iso = datetime.now(timezone.utc).isoformat()
    saved_ids: list[str] = []
    seen_patch_ids: set[str] = set()

    for item in pending:
        patch = clamp_recovery_patch(item.diagnosis.candidate_patch)
        if patch.patch_id in seen_patch_ids:
            continue
        seen_patch_ids.add(patch.patch_id)

        episode_id = item.episode_id or patch.patch_id
        existing = store.get_episode(episode_id)
        if existing is not None:
            store.record_reuse_outcome(episode_id, succeeded=True)
            saved_ids.append(episode_id)
            continue

        record = EpisodeMemoryRecord(
            episode_id=episode_id,
            scenario=item.scenario,
            task_name=item.task_name,
            instruction=item.instruction,
            object_tags=sorted(set(item.object_tags)),
            failed_skill_name=item.failed_skill_name,
            failed_skill_args=dict(item.failed_skill_args),
            verifier_signal=item.diagnosis.verifier_signal,
            failure_stage=item.diagnosis.failure_stage,
            root_cause=item.diagnosis.root_cause,
            recovery_patch=patch,
            verified_success=True,
            uses=1,
            success_rate_on_reuse=1.0,
            created_at=now_iso,
            updated_at=now_iso,
        )
        store.upsert_episode(record, spatial_relations=item.spatial_relations)
        saved_ids.append(episode_id)

    return saved_ids
