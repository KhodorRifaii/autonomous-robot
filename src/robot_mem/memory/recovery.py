"""REFLECT-style failure diagnostician, SafetyGate-bound patch clamping, and consolidation."""

from __future__ import annotations

import math
import numbers
import unicodedata
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import TYPE_CHECKING, Any

import numpy as np
from pydantic import BaseModel, TypeAdapter, ValidationError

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
    DEFAULT_WORKSPACE_BOUNDS,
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


_SKILL_CALL_ADAPTER: TypeAdapter[SkillCall] = TypeAdapter(SkillCall)

_SKILL_ALLOWED_KEYS: dict[str, frozenset[str]] = {
    "move_to": frozenset({"skill", "target_xyz", "speed_scale"}),
    "grasp": frozenset(
        {"skill", "target", "approach", "z_offset", "approach_pitch_deg", "speed_scale"}
    ),
    "place": frozenset(
        {"skill", "destination", "target_xyz", "release_height", "speed_scale"}
    ),
    "push_aside": frozenset({"skill", "target", "dx", "dy", "speed_scale"}),
}


def _normalize_key(key: str) -> str:
    nfkc = unicodedata.normalize("NFKC", key)
    stripped = "".join(ch for ch in nfkc if unicodedata.category(ch) != "Cf")
    return stripped.strip().lower()


def _assert_valid_utf8_str(value: Any, *, field_name: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"{field_name} must be a string, got {type(value).__name__}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"{field_name} contains invalid UTF-8 lone surrogate characters") from exc
    return value


def _safe_finite_float(value: Any, *, field_name: str) -> float:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{field_name} must be a finite number, got {type(value).__name__}")
    try:
        out = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} cannot be converted to a finite float: {exc}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{field_name} must be finite (NaN/Inf forbidden)")
    return out


def _validate_symbolic_payload(obj: Any, *, depth: int = 0) -> None:
    if depth > 12:
        raise ValueError("symbolic_prefix payload exceeds maximum nesting depth")
    if isinstance(obj, Mapping):
        for k, v in obj.items():
            _assert_valid_utf8_str(k, field_name="symbolic_prefix key")
            if _normalize_key(k) in FORBIDDEN_RAW_KEYS:
                raise ValueError(f"Forbidden raw-control key {k!r} is not allowed in RecoveryPatch")
            _validate_symbolic_payload(v, depth=depth + 1)
    elif isinstance(obj, (list, tuple)):
        for item in obj:
            _validate_symbolic_payload(item, depth=depth + 1)
    elif isinstance(obj, str):
        _assert_valid_utf8_str(obj, field_name="symbolic_prefix string")
    elif isinstance(obj, (bool, np.bool_)):
        raise ValueError("Boolean values are not allowed in symbolic_prefix")
    elif isinstance(obj, numbers.Real):
        _safe_finite_float(obj, field_name="symbolic_prefix number")
    elif obj is None:
        return
    else:
        raise ValueError(f"Unsupported value type in symbolic_prefix: {type(obj).__name__}")


def _clamp_val(val: float, lo: float, hi: float) -> float:
    return round(min(max(_safe_finite_float(val, field_name="patch_value"), lo), hi), 6)


def _validate_workspace_xyz(raw_xyz: Any, *, idx: int) -> list[float]:
    if not isinstance(raw_xyz, (list, tuple)) or len(raw_xyz) != 3:
        raise ValueError(f"symbolic_prefix[{idx}].target_xyz must be a 3-element coordinate list")
    coords: list[float] = []
    for axis, raw_coord in zip(("x", "y", "z"), raw_xyz):
        coord = _safe_finite_float(raw_coord, field_name=f"symbolic_prefix[{idx}].target_xyz.{axis}")
        lo, hi = DEFAULT_WORKSPACE_BOUNDS[axis]
        if coord < lo or coord > hi:
            raise ValueError(
                f"symbolic_prefix[{idx}].target_xyz.{axis}={coord} outside "
                f"DEFAULT_WORKSPACE_BOUNDS [{lo}, {hi}]"
            )
        coords.append(round(coord, 6))
    return coords


def clamp_recovery_patch(patch: RecoveryPatch) -> RecoveryPatch:
    """Clamp every continuous param_delta inside SafetyGate bounds and vet symbolic_prefix.

    Raises ``ValueError`` if ``symbolic_prefix`` contains forbidden raw-control keys,
    unknown skills or extra keys, out-of-workspace coordinates, lone surrogates,
    booleans, non-finite numbers, or overflow integers, or if ``param_delta`` contains
    unknown parameter names or invalid numbers.
    """
    _assert_valid_utf8_str(patch.patch_id, field_name="patch_id")
    _assert_valid_utf8_str(patch.root_cause, field_name="root_cause")
    if not isinstance(patch.symbolic_prefix, list):
        raise ValueError("symbolic_prefix must be a list")
    if not isinstance(patch.param_delta, Mapping):
        raise ValueError("param_delta must be a mapping")

    cleaned_prefix: list[dict[str, Any]] = []
    for idx, step in enumerate(patch.symbolic_prefix):
        if not isinstance(step, dict):
            raise ValueError(f"symbolic_prefix[{idx}] must be a dict")
        _validate_symbolic_payload(step)

        skill = step.get("skill")
        if not isinstance(skill, str) or skill not in ALLOWED_SKILLS:
            raise ValueError(
                f"symbolic_prefix[{idx}].skill={skill!r} not in allowlist {sorted(ALLOWED_SKILLS)}"
            )

        allowed_keys = _SKILL_ALLOWED_KEYS[skill]
        extra_keys = set(step.keys()) - allowed_keys
        if extra_keys:
            raise ValueError(
                f"Unknown keys in symbolic_prefix[{idx}] for skill {skill!r}: {sorted(extra_keys)}"
            )

        clamped_step = dict(step)
        if "speed_scale" in clamped_step:
            raw_spd = _safe_finite_float(
                clamped_step["speed_scale"], field_name=f"symbolic_prefix[{idx}].speed_scale"
            )
            spd_lo, spd_hi = SPEED_BOUNDS[skill]
            clamped_step["speed_scale"] = _clamp_val(raw_spd, float(spd_lo), float(spd_hi))

        for pname in ("z_offset", "approach_pitch_deg", "release_height", "dx", "dy"):
            if pname in clamped_step:
                raw_p = _safe_finite_float(
                    clamped_step[pname], field_name=f"symbolic_prefix[{idx}].{pname}"
                )
                p_lo, p_hi = PARAM_BOUNDS[pname]
                clamped_step[pname] = _clamp_val(raw_p, float(p_lo), float(p_hi))

        if "target_xyz" in clamped_step:
            if clamped_step["target_xyz"] is None:
                if skill == "move_to":
                    raise ValueError(f"symbolic_prefix[{idx}].target_xyz cannot be None for move_to")
            else:
                clamped_step["target_xyz"] = _validate_workspace_xyz(
                    clamped_step["target_xyz"], idx=idx
                )

        if skill == "push_aside":
            dx = float(clamped_step.get("dx", 0.0))
            dy = float(clamped_step.get("dy", 0.0))
            if math.hypot(dx, dy) < 1e-6:
                raise ValueError(f"symbolic_prefix[{idx}] push_aside requires non-zero (dx, dy)")

        try:
            _SKILL_CALL_ADAPTER.validate_python(clamped_step)
        except ValidationError as exc:
            raise ValueError(
                f"symbolic_prefix[{idx}] failed SkillCall validation: {exc}"
            ) from exc

        cleaned_prefix.append(clamped_step)

    cleaned_delta: dict[str, float] = {}
    for key, val in patch.param_delta.items():
        _assert_valid_utf8_str(key, field_name="param_delta key")
        if key not in _ALLOWED_DELTA_BOUNDS:
            raise ValueError(
                f"Unknown recovery param_delta key {key!r}; allowed: {sorted(_ALLOWED_DELTA_BOUNDS)}"
            )
        fval = _safe_finite_float(val, field_name=f"param_delta[{key!r}]")
        lo, hi = _ALLOWED_DELTA_BOUNDS[key]
        cleaned_delta[key] = _clamp_val(fval, lo, hi)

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


def skill_applied_patch(
    skill_call: SkillCall | Mapping[str, Any],
    patch: RecoveryPatch,
) -> bool:
    """Return True if ``skill_call`` carries ``patch``'s ``symbolic_prefix`` or ``param_delta``."""
    if isinstance(skill_call, BaseModel):
        call_dict = skill_call.model_dump()
    elif isinstance(skill_call, Mapping):
        call_dict = dict(skill_call)
    else:
        return False

    skill_name = call_dict.get("skill")
    if not isinstance(skill_name, str):
        return False

    for pstep in patch.symbolic_prefix:
        if not isinstance(pstep, Mapping) or pstep.get("skill") != skill_name:
            continue
        if "target" in pstep and call_dict.get("target") != pstep.get("target"):
            continue
        if "destination" in pstep and call_dict.get("destination") != pstep.get("destination"):
            continue
        if skill_name == "push_aside":
            dx = float(call_dict.get("dx", 0.0) or 0.0)
            dy = float(call_dict.get("dy", 0.0) or 0.0)
            if math.hypot(dx, dy) < 1e-6:
                continue
        elif skill_name == "move_to":
            pt_want = pstep.get("target_xyz")
            pt_got = call_dict.get("target_xyz")
            if (
                isinstance(pt_want, (list, tuple))
                and isinstance(pt_got, (list, tuple))
                and len(pt_want) == 3
                and len(pt_got) == 3
                and any(abs(float(a) - float(b)) > 1e-3 for a, b in zip(pt_want, pt_got))
            ):
                continue
        return True

    if patch.param_delta:
        checks: list[tuple[str, float]] = []
        if skill_name == "grasp":
            for k in ("z_offset", "approach_pitch_deg", "speed_scale"):
                if k in patch.param_delta:
                    checks.append((k, float(patch.param_delta[k])))
        elif skill_name == "place":
            if "release_height" in patch.param_delta:
                checks.append(("release_height", float(patch.param_delta["release_height"])))
            if "place_speed_scale" in patch.param_delta:
                checks.append(("speed_scale", float(patch.param_delta["place_speed_scale"])))
            elif "speed_scale" in patch.param_delta and "z_offset" not in patch.param_delta:
                checks.append(("speed_scale", float(patch.param_delta["speed_scale"])))
        elif skill_name == "push_aside":
            for k in ("dx", "dy", "speed_scale"):
                if k in patch.param_delta:
                    checks.append((k, float(patch.param_delta[k])))
        elif skill_name == "move_to":
            if "speed_scale" in patch.param_delta:
                checks.append(("speed_scale", float(patch.param_delta["speed_scale"])))

        if checks and all(
            cfield in call_dict
            and call_dict[cfield] is not None
            and abs(float(call_dict[cfield]) - target_v) <= 1e-3
            for cfield, target_v in checks
        ):
            return True

    return False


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
    post_diagnosis_skills: list[tuple[dict[str, Any], bool]] = field(default_factory=list)
    effect_verified: bool = False


def consolidate_pending_patches(
    store: EpisodicMemoryStore | None,
    pending: Sequence[PendingConsolidation],
    *,
    task_success: bool,
    reused_patch_ids: Sequence[str] = (),
) -> list[str]:
    """Persist diagnosed patches ONLY after ``task_success=True`` and verified patch application."""
    if store is None or not task_success or not pending:
        return []

    now_iso = datetime.now(timezone.utc).isoformat()
    saved_ids: list[str] = []
    seen_patch_ids: set[str] = set()
    reused_set = set(reused_patch_ids)

    for item in pending:
        patch = clamp_recovery_patch(item.diagnosis.candidate_patch)
        if patch.patch_id in seen_patch_ids:
            continue
        seen_patch_ids.add(patch.patch_id)

        if item.post_diagnosis_skills:
            effect_ok = any(
                ok and skill_applied_patch(call_dict, patch)
                for call_dict, ok in item.post_diagnosis_skills
            )
        else:
            effect_ok = bool(item.effect_verified)
        if not effect_ok:
            continue

        episode_id = item.episode_id or patch.patch_id
        existing = store.get_episode(episode_id)
        if existing is not None:
            if episode_id in reused_set or patch.patch_id in reused_set:
                continue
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
