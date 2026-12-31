"""Phase 3A M4 Bounded Residual Skill Environment (ResiP pattern) and pure helpers.

Wraps ``SimAdapter`` + ``SafetyGate`` + ``OutcomeVerifier`` + ``build_scene_graph``
behind a deterministic, Gymnasium 1.4 / Stable-Baselines3 compliant ``Env`` where a
learned residual policy outputs bounded continuous parameter deltas on top of
high-level System-2 ``SkillCall`` primitives. Raw joint torques, joint angles, and
actuator ``ctrl`` vectors are strictly unreachable.
"""

from __future__ import annotations

import math
import numbers
import unicodedata
from collections.abc import Mapping, Sequence
from typing import Any

import gymnasium
import numpy as np
from pydantic import BaseModel, TypeAdapter, ValidationError

from robot_mem.contracts import (
    RESIDUAL_ACTION_DIM,
    RESIDUAL_ACTION_NAMES,
    RESIDUAL_ACTION_SCALES,
    RESIDUAL_ENV_SCHEMA_VERSION,
    RESIDUAL_OBS_DIM,
    VERIFIER_SIGNALS,
    GraspCall,
    MoveToCall,
    PerturbationConfig,
    PlaceCall,
    PushAsideCall,
    ResidualEnvSpec,
    ScenarioName,
    SceneState,
    SkillCall,
)
from robot_mem.sim.adapter import SimAdapter
from robot_mem.sim.safety import (
    ALLOWED_SKILLS,
    FORBIDDEN_RAW_KEYS,
    PARAM_BOUNDS,
    SPEED_BOUNDS,
    SafetyGate,
)

_SKILL_CALL_ADAPTER: TypeAdapter[SkillCall] = TypeAdapter(SkillCall)
_VERIFIER_SIGNAL_INDEX: dict[str, int] = {
    signal: idx for idx, signal in enumerate(VERIFIER_SIGNALS)
}

_ACTION_PARAM_SPECS: tuple[tuple[str, str], ...] = (
    ("z_offset_delta", "z_offset"),
    ("speed_scale_delta", "speed_scale"),
    ("approach_pitch_deg_delta", "approach_pitch_deg"),
    ("push_dx_delta", "dx"),
    ("push_dy_delta", "dy"),
    ("release_height_delta", "release_height"),
)

_SKILL_RESIDUAL_KEYS: dict[str, tuple[str, ...]] = {
    "grasp": ("z_offset", "speed_scale", "approach_pitch_deg"),
    "place": ("speed_scale", "release_height"),
    "push_aside": ("dx", "dy", "speed_scale"),
    "move_to": ("speed_scale",),
}

_ALLOWED_RESIDUAL_MAPPING_KEYS: frozenset[str] = frozenset(
    {
        "z_offset",
        "speed_scale",
        "place_speed_scale",
        "approach_pitch_deg",
        "dx",
        "dy",
        "release_height",
    }
)

_OBS_CLIP_LOW = -10.0
_OBS_CLIP_HIGH = 10.0
_FORCE_NORM_SCALE = 120.0
_ZERO_PUSH_GUARD_NORM = 1e-3
_BLOCKED_OVERHANG_MIN_Z = 0.005
_BLOCKED_OVERHANG_MAX_GAP_Z = 0.30
_MAX_CAMERA_DIM = 4096
_MAX_SCAN_DEPTH = 16
_MAX_SCAN_NODES = 512


def _normalize_key(key: str) -> str:
    """NFKC-normalize and strip invisible Unicode Cf characters before key checks."""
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


def _validate_finite_real(value: Any, *, field_name: str) -> float:
    """Reject bool/np.bool_, non-real, overflow, NaN, and Inf values fail-closed."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"{field_name} must be a finite real number, got {type(value).__name__}")
    try:
        out = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"{field_name} cannot be converted to a finite float: {exc}") from exc
    if not math.isfinite(out):
        raise ValueError(f"{field_name} must be finite (NaN/Inf forbidden)")
    return out


def _validate_non_bool_int(value: Any, *, field_name: str) -> int:
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError(f"{field_name} must be an integer, got {type(value).__name__}")
    return int(value)


def _clamp_finite(value: float, lo: float, hi: float, *, field_name: str) -> float:
    if not math.isfinite(value):
        raise ValueError(f"{field_name} became non-finite after applying residual")
    return float(min(max(value, float(lo)), float(hi)))


def _extract_model_fields(model: BaseModel) -> dict[str, Any]:
    """Extract raw fields + __pydantic_extra__ without trusting model_construct."""
    data: dict[str, Any] = {}
    for k, v in vars(model).items():
        if not k.startswith("_"):
            data[k] = v
    extra = getattr(model, "__pydantic_extra__", None)
    if isinstance(extra, Mapping):
        for k, v in extra.items():
            data[k] = v
    return data


def _scan_forbidden_keys(
    obj: Any,
    *,
    path: str = "",
    depth: int = 0,
    seen: set[int] | None = None,
    budget: list[int] | None = None,
) -> None:
    """Recursively reject forbidden raw-control keys, non-str/surrogate keys, and cycles."""
    if seen is None:
        seen = set()
    if budget is None:
        budget = [_MAX_SCAN_NODES]

    if depth > _MAX_SCAN_DEPTH:
        raise ValueError(f"Payload nesting exceeds maximum depth {_MAX_SCAN_DEPTH}")
    if budget[0] <= 0:
        raise ValueError(f"Payload exceeds maximum node budget {_MAX_SCAN_NODES}")
    budget[0] -= 1

    if isinstance(obj, BaseModel):
        obj_id = id(obj)
        if obj_id in seen:
            raise ValueError("Cyclic reference detected in payload")
        seen.add(obj_id)
        try:
            _scan_forbidden_keys(
                _extract_model_fields(obj),
                path=path,
                depth=depth + 1,
                seen=seen,
                budget=budget,
            )
        finally:
            seen.discard(obj_id)
        return

    if isinstance(obj, Mapping):
        obj_id = id(obj)
        if obj_id in seen:
            raise ValueError("Cyclic reference detected in payload")
        seen.add(obj_id)
        try:
            for k, v in obj.items():
                _assert_valid_utf8_str(k, field_name="payload key")
                child_path = f"{path}.{k}" if path else k
                if _normalize_key(k) in FORBIDDEN_RAW_KEYS:
                    raise ValueError(
                        f"Raw motor/joint control key {child_path!r} is strictly forbidden."
                    )
                _scan_forbidden_keys(
                    v, path=child_path, depth=depth + 1, seen=seen, budget=budget
                )
        finally:
            seen.discard(obj_id)
        return

    if isinstance(obj, (list, tuple)):
        obj_id = id(obj)
        if obj_id in seen:
            raise ValueError("Cyclic reference detected in payload")
        seen.add(obj_id)
        try:
            for idx, item in enumerate(obj):
                _scan_forbidden_keys(
                    item,
                    path=f"{path}[{idx}]",
                    depth=depth + 1,
                    seen=seen,
                    budget=budget,
                )
        finally:
            seen.discard(obj_id)


def _validate_box_action(action: np.ndarray | Sequence[float]) -> np.ndarray:
    """Validate and clip a raw 6-D residual Box action vector fail-closed."""
    if (
        isinstance(action, (str, bytes, bytearray, memoryview, Mapping, bool, np.bool_))
        or action is None
    ):
        raise ValueError(
            f"Residual action must be a 1-D sequence or ndarray of length {RESIDUAL_ACTION_DIM}, "
            f"got {type(action).__name__}"
        )

    if isinstance(action, np.ndarray):
        if action.dtype == np.bool_:
            raise ValueError("Residual action must not have boolean dtype")
        if action.shape != (RESIDUAL_ACTION_DIM,):
            raise ValueError(
                f"Residual action must have shape ({RESIDUAL_ACTION_DIM},), got {action.shape}"
            )
        elements = [
            _validate_finite_real(action[idx], field_name=f"action[{idx}]")
            for idx in range(RESIDUAL_ACTION_DIM)
        ]
    elif isinstance(action, Sequence):
        if len(action) != RESIDUAL_ACTION_DIM:
            raise ValueError(
                f"Residual action must have length {RESIDUAL_ACTION_DIM}, got {len(action)}"
            )
        elements = [
            _validate_finite_real(action[idx], field_name=f"action[{idx}]")
            for idx in range(RESIDUAL_ACTION_DIM)
        ]
    else:
        raise ValueError(
            f"Residual action must be a 1-D sequence or ndarray of length {RESIDUAL_ACTION_DIM}, "
            f"got {type(action).__name__}"
        )

    return np.clip(np.asarray(elements, dtype=np.float64), -1.0, 1.0)


def _find_blocking_object(
    state: SceneState,
    scene_graph: Mapping[str, Any],
    *,
    movable_only: bool = False,
) -> str | None:
    """Return the first object name blocking ``state.goal.target_object`` from above."""
    target_name = state.goal.target_object
    destination = state.goal.destination
    held_name = state.robot.holding

    target_obj = state.objects.get(target_name)
    if target_obj is not None and (target_obj.in_gripper or held_name == target_name):
        return None

    objects_sg = scene_graph.get("objects", {})
    target_node = objects_sg.get(target_name) if isinstance(objects_sg, Mapping) else None
    relations = target_node.get("relations", []) if isinstance(target_node, Mapping) else None
    if isinstance(relations, (list, tuple)):
        for rel in relations:
            if isinstance(rel, str) and rel.startswith("blocked_top_by(") and rel.endswith(")"):
                cand = rel[len("blocked_top_by(") : -1]
                if cand == target_name or cand == destination or cand == held_name:
                    continue
                cand_obj = state.objects.get(cand)
                if cand_obj is not None and cand_obj.in_gripper:
                    continue
                if not movable_only:
                    return cand
                if cand_obj is not None and cand_obj.movable:
                    return cand

    # Geometric XY-footprint + vertical-overhang fallback when scene_graph lacks
    # blocked_top_by(...) (e.g., straddling arch obstacles whose legs touch the table).
    if target_obj is None:
        return None

    target_hx = float(target_obj.bbox_xyz[0]) * 0.5
    target_hy = float(target_obj.bbox_xyz[1]) * 0.5
    target_hz = float(target_obj.bbox_xyz[2]) * 0.5
    target_z_max = float(target_obj.pos_xyz[2]) + target_hz

    for cand in sorted(state.objects.keys()):
        if cand == target_name or cand == destination or cand == held_name:
            continue
        cand_obj = state.objects[cand]
        if cand_obj.in_gripper:
            continue
        if movable_only and not cand_obj.movable:
            continue

        cand_hx = float(cand_obj.bbox_xyz[0]) * 0.5
        cand_hy = float(cand_obj.bbox_xyz[1]) * 0.5
        cand_hz = float(cand_obj.bbox_xyz[2]) * 0.5
        dx = abs(float(target_obj.pos_xyz[0]) - float(cand_obj.pos_xyz[0]))
        dy = abs(float(target_obj.pos_xyz[1]) - float(cand_obj.pos_xyz[1]))
        if dx > (target_hx + cand_hx) or dy > (target_hy + cand_hy):
            continue

        cand_z_min = float(cand_obj.pos_xyz[2]) - cand_hz
        cand_z_max = float(cand_obj.pos_xyz[2]) + cand_hz
        if (
            cand_z_max > (target_z_max + _BLOCKED_OVERHANG_MIN_Z)
            and (cand_z_min - target_z_max) <= _BLOCKED_OVERHANG_MAX_GAP_Z
        ):
            return cand

    return None


def extract_residual_obs(
    state: SceneState,
    scene_graph: dict[str, Any] | None = None,
    *,
    last_verifier_signal: str = "ok",
    step_index: int = 0,
    max_steps: int = 8,
) -> np.ndarray:
    """Extract the deterministic 35-D float32 residual observation vector.

    Shared by Phase 3A training (``ResidualSkillEnv``) and Phase 3B inference.
    Strictly excludes hidden oracle fields (scenario name, friction coefficients,
    or future perturbation trigger flags).

    Layout (35 floats, strictly finite and clipped to ``[-10.0, 10.0]``):
      - ``[0:3]``   ``ee_xyz``
      - ``[3]``     ``gripper_width``
      - ``[4]``     ``is_holding_target`` (1.0 if holding target else 0.0)
      - ``[5]``     ``ee_force_scaled`` (``clip(ee_force_norm / 120.0, 0.0, 2.0)``)
      - ``[6:9]``   ``target_pos_xyz`` (zeros if missing)
      - ``[9:12]``  ``target_to_ee_xyz`` (``target_pos - ee_xyz``, zeros if missing)
      - ``[12:15]`` ``dest_pos_xyz``
      - ``[15:18]`` ``target_to_dest_xyz`` (``dest_pos - target_pos``, zeros if missing)
      - ``[18]``    ``is_target_blocked`` (1.0 if ``blocked_top_by(...)`` in scene graph)
      - ``[19:22]`` ``blocker_rel_xyz`` (``blocker_pos - target_pos`` or ``obstacle`` if present)
      - ``[22]``    ``step_frac`` (``min(max(step_index, 0) / max(1, max_steps), 1.0)``)
      - ``[23:35]`` ``last_verifier_signal`` 12-D one-hot in ``VERIFIER_SIGNALS`` order
    """
    if not isinstance(state, SceneState):
        raise ValueError(f"state must be a SceneState, got {type(state).__name__}")
    if scene_graph is not None and not isinstance(scene_graph, Mapping):
        raise ValueError(
            f"scene_graph must be a dict or None, got {type(scene_graph).__name__}"
        )
    step_idx = _validate_non_bool_int(step_index, field_name="step_index")
    max_s = _validate_non_bool_int(max_steps, field_name="max_steps")
    if scene_graph is None:
        from robot_mem.planner.scene_graph import build_scene_graph

        sg = build_scene_graph(state)
    else:
        sg = scene_graph

    obs = np.zeros(RESIDUAL_OBS_DIM, dtype=np.float64)

    ee_xyz = np.asarray(state.robot.ee_xyz, dtype=np.float64)
    obs[0:3] = ee_xyz
    obs[3] = float(state.robot.gripper_width)
    obs[4] = 1.0 if state.robot.holding == state.goal.target_object else 0.0
    obs[5] = float(np.clip(float(state.robot.ee_force_norm) / _FORCE_NORM_SCALE, 0.0, 2.0))

    dest_pos = np.asarray(state.goal.destination_xyz, dtype=np.float64)
    obs[12:15] = dest_pos

    target_obj = state.objects.get(state.goal.target_object)
    blocker_name = _find_blocking_object(state, sg, movable_only=False)
    obs[18] = 1.0 if blocker_name is not None else 0.0

    if target_obj is not None:
        target_pos = np.asarray(target_obj.pos_xyz, dtype=np.float64)
        obs[6:9] = target_pos
        obs[9:12] = target_pos - ee_xyz
        obs[15:18] = dest_pos - target_pos

        rel_blocker = (
            state.objects.get(blocker_name)
            if blocker_name is not None
            else state.objects.get("obstacle")
        )
        if rel_blocker is None and "obstacle" in state.objects:
            rel_blocker = state.objects["obstacle"]
        if rel_blocker is not None:
            blocker_pos = np.asarray(rel_blocker.pos_xyz, dtype=np.float64)
            obs[19:22] = blocker_pos - target_pos

    denom = max(1, max_s)
    clamped_step = min(max(step_idx, 0), denom)
    try:
        obs[22] = float(clamped_step / denom)
    except OverflowError:
        obs[22] = float((clamped_step * 1_000_000_000) // denom) / 1_000_000_000.0

    if isinstance(last_verifier_signal, str):
        sig_idx = _VERIFIER_SIGNAL_INDEX.get(last_verifier_signal)
        if sig_idx is not None:
            obs[23 + sig_idx] = 1.0

    if not np.all(np.isfinite(obs)):
        raise ValueError("Extracted residual observation contains non-finite values")

    np.clip(obs, _OBS_CLIP_LOW, _OBS_CLIP_HIGH, out=obs)
    return obs.astype(np.float32, copy=False)


def action_to_param_deltas(
    action: np.ndarray | Sequence[float],
    *,
    skill_name: str | None = None,
) -> dict[str, float]:
    """Map a normalized 6-D residual action in ``[-1, 1]`` to scaled skill parameter deltas.

    Action index -> physical parameter mapping (scales from ``RESIDUAL_ACTION_SCALES``):
      - ``action[0]`` -> ``z_offset`` (``±0.025`` m)
      - ``action[1]`` -> ``speed_scale`` (``±0.35``)
      - ``action[2]`` -> ``approach_pitch_deg`` (``±20.0`` deg)
      - ``action[3]`` -> ``dx`` (``±0.10`` m)
      - ``action[4]`` -> ``dy`` (``±0.10`` m)
      - ``action[5]`` -> ``release_height`` (``±0.03`` m)

    Per-skill filtering table when ``skill_name`` is supplied:
      - ``"grasp"``      -> ``("z_offset", "speed_scale", "approach_pitch_deg")``
      - ``"place"``      -> ``("speed_scale", "release_height")``
      - ``"push_aside"`` -> ``("dx", "dy", "speed_scale")``
      - ``"move_to"``    -> ``("speed_scale",)``

    Raises ``ValueError`` fail-closed on booleans, wrong shape, ``NaN``/``Inf``,
    overflow integers, or unknown ``skill_name``.
    """
    clipped = _validate_box_action(action)
    full_deltas: dict[str, float] = {
        param_key: float(clipped[idx] * RESIDUAL_ACTION_SCALES[action_name])
        for idx, (action_name, param_key) in enumerate(_ACTION_PARAM_SPECS)
    }

    if skill_name is None:
        return full_deltas

    if not isinstance(skill_name, str) or skill_name not in _SKILL_RESIDUAL_KEYS:
        raise ValueError(
            f"Unknown skill_name {skill_name!r}; expected one of {sorted(_SKILL_RESIDUAL_KEYS)}"
        )

    allowed_keys = _SKILL_RESIDUAL_KEYS[skill_name]
    return {key: full_deltas[key] for key in allowed_keys}


def apply_residual_to_skill_call(
    base_call: SkillCall | dict[str, Any],
    residual: np.ndarray | Mapping[str, float],
    *,
    safety_gate: SafetyGate | None = None,
    scene_state: SceneState | None = None,
) -> SkillCall:
    """Apply bounded continuous parameter residuals onto a System-2 ``SkillCall``.

    Accepts either a 6-D normalized Box action or a ``param_delta`` mapping containing
    a subset of ``{"z_offset", "speed_scale", "place_speed_scale", "approach_pitch_deg",
    "dx", "dy", "release_height"}``. Strictly rejects forbidden raw-control keys
    (including NFKC / invisible Unicode ``Cf`` obfuscations), booleans, ``NaN``/``Inf``,
    unknown residual keys, and invalid base calls.

    Clamps all modified fields strictly within ``PARAM_BOUNDS`` and ``SPEED_BOUNDS``,
    enforces the ``PushAsideCall`` non-zero push guard (``hypot(dx, dy) >= 1e-3``),
    re-validates via ``TypeAdapter(SkillCall)``, and optionally validates against
    ``SafetyGate.validate(..., env_initialized=True)``.
    """
    if isinstance(base_call, BaseModel):
        raw_base = _extract_model_fields(base_call)
    elif isinstance(base_call, Mapping):
        raw_base = dict(base_call)
    else:
        raise ValueError(
            f"base_call must be a SkillCall or dict, got {type(base_call).__name__}"
        )

    _scan_forbidden_keys(raw_base, path="base_call")

    skill_raw = raw_base.get("skill")
    if not isinstance(skill_raw, str) or skill_raw not in ALLOWED_SKILLS:
        raise ValueError(
            f"Invalid base_call skill {skill_raw!r}; expected one of {sorted(ALLOWED_SKILLS)}"
        )

    try:
        parsed_base: SkillCall = _SKILL_CALL_ADAPTER.validate_python(raw_base)
    except ValidationError as exc:
        raise ValueError(f"Invalid base_call schema: {exc}") from exc

    if isinstance(residual, Mapping):
        _scan_forbidden_keys(residual, path="residual")
        deltas: dict[str, float] = {}
        for k, v in residual.items():
            key = _assert_valid_utf8_str(k, field_name="residual key")
            if key not in _ALLOWED_RESIDUAL_MAPPING_KEYS:
                raise ValueError(
                    f"Unknown residual parameter key {key!r}; allowed: "
                    f"{sorted(_ALLOWED_RESIDUAL_MAPPING_KEYS)}"
                )
            deltas[key] = _validate_finite_real(v, field_name=f"residual[{key!r}]")
    else:
        deltas = action_to_param_deltas(residual, skill_name=parsed_base.skill)

    updated: dict[str, Any]
    if isinstance(parsed_base, GraspCall):
        new_z = _clamp_finite(
            parsed_base.z_offset + deltas.get("z_offset", 0.0),
            PARAM_BOUNDS["z_offset"][0],
            PARAM_BOUNDS["z_offset"][1],
            field_name="z_offset",
        )
        new_pitch = _clamp_finite(
            parsed_base.approach_pitch_deg + deltas.get("approach_pitch_deg", 0.0),
            PARAM_BOUNDS["approach_pitch_deg"][0],
            PARAM_BOUNDS["approach_pitch_deg"][1],
            field_name="approach_pitch_deg",
        )
        new_speed = _clamp_finite(
            parsed_base.speed_scale + deltas.get("speed_scale", 0.0),
            SPEED_BOUNDS["grasp"][0],
            SPEED_BOUNDS["grasp"][1],
            field_name="speed_scale",
        )
        new_approach = "angled" if new_pitch > 0.0 else "top_down"
        updated = {
            "skill": "grasp",
            "target": parsed_base.target,
            "approach": new_approach,
            "z_offset": new_z,
            "approach_pitch_deg": new_pitch,
            "speed_scale": new_speed,
        }
    elif isinstance(parsed_base, PlaceCall):
        new_release_h = _clamp_finite(
            parsed_base.release_height + deltas.get("release_height", 0.0),
            PARAM_BOUNDS["release_height"][0],
            PARAM_BOUNDS["release_height"][1],
            field_name="release_height",
        )
        speed_delta = (
            deltas["place_speed_scale"]
            if "place_speed_scale" in deltas
            else deltas.get("speed_scale", 0.0)
        )
        new_speed = _clamp_finite(
            parsed_base.speed_scale + speed_delta,
            SPEED_BOUNDS["place"][0],
            SPEED_BOUNDS["place"][1],
            field_name="speed_scale",
        )
        updated = {
            "skill": "place",
            "destination": parsed_base.destination,
            "target_xyz": parsed_base.target_xyz,
            "release_height": new_release_h,
            "speed_scale": new_speed,
        }
    elif isinstance(parsed_base, PushAsideCall):
        new_dx = _clamp_finite(
            parsed_base.dx + deltas.get("dx", 0.0),
            PARAM_BOUNDS["dx"][0],
            PARAM_BOUNDS["dx"][1],
            field_name="dx",
        )
        new_dy = _clamp_finite(
            parsed_base.dy + deltas.get("dy", 0.0),
            PARAM_BOUNDS["dy"][0],
            PARAM_BOUNDS["dy"][1],
            field_name="dy",
        )
        if math.hypot(new_dx, new_dy) < _ZERO_PUSH_GUARD_NORM:
            new_dx = _clamp_finite(
                parsed_base.dx,
                PARAM_BOUNDS["dx"][0],
                PARAM_BOUNDS["dx"][1],
                field_name="dx",
            )
            new_dy = _clamp_finite(
                parsed_base.dy,
                PARAM_BOUNDS["dy"][0],
                PARAM_BOUNDS["dy"][1],
                field_name="dy",
            )
            if math.hypot(new_dx, new_dy) < _ZERO_PUSH_GUARD_NORM:
                raise ValueError(
                    f"PushAsideCall vector norm must be >= {_ZERO_PUSH_GUARD_NORM}, "
                    f"got ({new_dx}, {new_dy})"
                )
        new_speed = _clamp_finite(
            parsed_base.speed_scale + deltas.get("speed_scale", 0.0),
            SPEED_BOUNDS["push_aside"][0],
            SPEED_BOUNDS["push_aside"][1],
            field_name="speed_scale",
        )
        updated = {
            "skill": "push_aside",
            "target": parsed_base.target,
            "dx": new_dx,
            "dy": new_dy,
            "speed_scale": new_speed,
        }
    elif isinstance(parsed_base, MoveToCall):
        new_speed = _clamp_finite(
            parsed_base.speed_scale + deltas.get("speed_scale", 0.0),
            SPEED_BOUNDS["move_to"][0],
            SPEED_BOUNDS["move_to"][1],
            field_name="speed_scale",
        )
        updated = {
            "skill": "move_to",
            "target_xyz": parsed_base.target_xyz,
            "speed_scale": new_speed,
        }
    else:  # pragma: no cover - defensive exhaustiveness
        raise ValueError(f"Unsupported SkillCall type: {type(parsed_base).__name__}")

    try:
        validated_call: SkillCall = _SKILL_CALL_ADAPTER.validate_python(updated)
    except ValidationError as exc:
        raise ValueError(f"Residual skill call failed schema validation: {exc}") from exc

    if safety_gate is not None:
        if scene_state is None:
            raise ValueError("scene_state must be supplied when safety_gate is provided")
        decision = safety_gate.validate(validated_call, scene_state, env_initialized=True)
        if not decision.allowed or decision.skill is None:
            err = decision.error
            code = err.code if err is not None else "SCHEMA_INVALID"
            msg = err.message if err is not None else "Rejected by SafetyGate."
            raise ValueError(f"SafetyGate rejected residual skill call ({code}): {msg}")
        return decision.skill

    return validated_call


def nominal_skill_for_state(
    state: SceneState,
    scene_graph: dict[str, Any] | None = None,
) -> SkillCall:
    """Deterministic stateless nominal System-2 skill selector for tabletop pick-and-place.

    Rules:
      1. If holding the target (or any held object), ``PlaceCall`` at ``goal.destination``.
      2. If target has a movable ``blocked_top_by(<obj>)`` blocker, ``PushAsideCall``
         laterally by ``±0.10`` m toward workspace center (``x = 0.0``).
      3. If target exists and is movable, ``GraspCall(target, z_offset=0.0, speed_scale=0.5)``.
      4. Safe fallback: ``MoveToCall(target_xyz=(0.0, 0.0, 1.0), speed_scale=0.5)``.
    """
    if not isinstance(state, SceneState):
        raise ValueError(f"state must be a SceneState, got {type(state).__name__}")
    if scene_graph is not None and not isinstance(scene_graph, Mapping):
        raise ValueError(
            f"scene_graph must be a dict or None, got {type(scene_graph).__name__}"
        )

    if scene_graph is None:
        from robot_mem.planner.scene_graph import build_scene_graph

        sg = build_scene_graph(state)
    else:
        sg = scene_graph
    target_name = state.goal.target_object
    destination = state.goal.destination

    if state.robot.holding is not None:
        return PlaceCall(
            destination=destination,
            release_height=0.04,
            speed_scale=0.5,
        )

    blocker_name = _find_blocking_object(state, sg, movable_only=True)
    if blocker_name is not None:
        blocker_x = float(state.objects[blocker_name].pos_xyz[0])
        dx = 0.10 if blocker_x <= 0.0 else -0.10
        return PushAsideCall(
            target=blocker_name,
            dx=dx,
            dy=0.0,
            speed_scale=0.4,
        )

    target_obj = state.objects.get(target_name)
    if target_obj is not None and target_obj.movable:
        return GraspCall(
            target=target_name,
            approach="top_down",
            z_offset=0.0,
            approach_pitch_deg=0.0,
            speed_scale=0.5,
        )

    return MoveToCall(target_xyz=(0.0, 0.0, 1.0), speed_scale=0.5)


def _target_to_dest_dist(state: SceneState) -> float:
    target_obj = state.objects.get(state.goal.target_object)
    if target_obj is None:
        return 0.0
    dx = float(target_obj.pos_xyz[0]) - float(state.goal.destination_xyz[0])
    dy = float(target_obj.pos_xyz[1]) - float(state.goal.destination_xyz[1])
    dz = float(target_obj.pos_xyz[2]) - float(state.goal.destination_xyz[2])
    return math.sqrt(dx * dx + dy * dy + dz * dz)


class ResidualSkillEnv(gymnasium.Env[np.ndarray, np.ndarray]):
    """Gymnasium 1.4 bounded residual skill environment (ResiP pattern).

    Each ``step(action)`` selects the nominal System-2 ``SkillCall``, applies the
    6-D bounded continuous parameter residual via ``apply_residual_to_skill_call``,
    and executes strictly through ``SimAdapter.execute_skill`` (``SafetyGate``).
    """

    metadata = {"render_modes": ["rgb_array"], "render_fps": 20}

    def __init__(
        self,
        *,
        scenario: ScenarioName | None = "clean",
        scenarios: Sequence[ScenarioName] | None = None,
        perturbation: PerturbationConfig | None = None,
        max_steps: int = 8,
        safety_gate: SafetyGate | None = None,
        camera_height: int = 120,
        camera_width: int = 160,
        render_mode: str | None = None,
    ) -> None:
        super().__init__()

        self.max_steps = _validate_non_bool_int(max_steps, field_name="max_steps")
        if self.max_steps < 1:
            raise ValueError(f"max_steps must be >= 1, got {self.max_steps}")

        self._camera_height = _validate_non_bool_int(camera_height, field_name="camera_height")
        self._camera_width = _validate_non_bool_int(camera_width, field_name="camera_width")
        if not (1 <= self._camera_height <= _MAX_CAMERA_DIM) or not (
            1 <= self._camera_width <= _MAX_CAMERA_DIM
        ):
            raise ValueError(
                f"camera_height and camera_width must be in [1, {_MAX_CAMERA_DIM}]"
            )

        if render_mode not in (None, "rgb_array"):
            raise ValueError(
                f"Unsupported render_mode {render_mode!r}; expected None or 'rgb_array'"
            )
        self.render_mode = render_mode

        if safety_gate is not None and not isinstance(safety_gate, SafetyGate):
            raise ValueError(f"safety_gate must be a SafetyGate, got {type(safety_gate).__name__}")
        self._safety_gate = safety_gate

        if perturbation is not None and not isinstance(perturbation, PerturbationConfig):
            raise ValueError(
                f"perturbation must be a PerturbationConfig, got {type(perturbation).__name__}"
            )
        self._fixed_perturbation: PerturbationConfig | None = perturbation

        if scenarios is not None:
            if (
                not isinstance(scenarios, Sequence)
                or isinstance(scenarios, (str, bytes, bytearray, memoryview))
                or len(scenarios) == 0
            ):
                raise ValueError("scenarios must be a non-empty sequence of ScenarioName strings")
            validated_scenarios: list[ScenarioName] = []
            for sc in scenarios:
                cfg = PerturbationConfig(scenario=sc)
                validated_scenarios.append(cfg.scenario)
            if perturbation is not None and (
                len(validated_scenarios) > 1 or validated_scenarios[0] != perturbation.scenario
            ):
                raise ValueError(
                    "Cannot combine multi-scenario 'scenarios' with a conflicting 'perturbation'"
                )
            if scenario not in (None, "clean") and scenario not in validated_scenarios:
                raise ValueError(
                    f"Conflicting scenario={scenario!r} not in scenarios={validated_scenarios!r}"
                )
            self._scenarios: tuple[ScenarioName, ...] = tuple(validated_scenarios)
        elif perturbation is not None:
            if scenario not in (None, "clean", perturbation.scenario):
                raise ValueError(
                    f"Conflicting scenario={scenario!r} and perturbation.scenario="
                    f"{perturbation.scenario!r}"
                )
            self._scenarios = (perturbation.scenario,)
        else:
            resolved_scenario: ScenarioName = "clean" if scenario is None else scenario
            cfg = PerturbationConfig(scenario=resolved_scenario)
            self._scenarios = (cfg.scenario,)

        self.env_spec = ResidualEnvSpec()
        self.action_space = gymnasium.spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(RESIDUAL_ACTION_DIM,),
            dtype=np.float32,
        )
        self.observation_space = gymnasium.spaces.Box(
            low=_OBS_CLIP_LOW,
            high=_OBS_CLIP_HIGH,
            shape=(RESIDUAL_OBS_DIM,),
            dtype=np.float32,
        )

        self._adapter: SimAdapter | None = None
        self._active_scenario: ScenarioName | None = None
        self._active_seed: int = 0
        self._state: SceneState | None = None
        self._scene_graph: dict[str, Any] | None = None
        self._last_verifier_signal: str = "ok"
        self._step_count: int = 0

    def _ensure_adapter(self, active_scenario: ScenarioName) -> SimAdapter:
        """Reuse SimAdapter when scenario matches; close prior adapter before switching."""
        if self._adapter is not None and self._active_scenario == active_scenario:
            return self._adapter

        if self._adapter is not None:
            try:
                self._adapter.close()
            finally:
                self._adapter = None
                self._active_scenario = None

        perturbation = (
            self._fixed_perturbation
            if self._fixed_perturbation is not None
            and self._fixed_perturbation.scenario == active_scenario
            else PerturbationConfig(scenario=active_scenario)
        )
        adapter = SimAdapter(
            perturbation=perturbation,
            safety_gate=self._safety_gate,
            camera_height=self._camera_height,
            camera_width=self._camera_width,
        )
        self._adapter = adapter
        self._active_scenario = active_scenario
        return adapter

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        if seed is not None:
            seed_int = _validate_non_bool_int(seed, field_name="seed")
            if seed_int < 0:
                raise ValueError(f"seed must be non-negative, got {seed_int}")
        else:
            seed_int = None
        if options is not None and not isinstance(options, Mapping):
            raise ValueError(f"options must be a dict or None, got {type(options).__name__}")

        super().reset(seed=seed_int)

        if len(self._scenarios) == 1:
            active_scenario = self._scenarios[0]
        else:
            sc_idx = int(self.np_random.integers(0, len(self._scenarios)))
            active_scenario = self._scenarios[sc_idx]

        active_seed = (
            seed_int
            if seed_int is not None
            else int(self.np_random.integers(0, 2**31 - 1))
        )

        adapter = self._ensure_adapter(active_scenario)
        state = adapter.reset(seed=active_seed)
        from robot_mem.planner.scene_graph import build_scene_graph

        scene_graph = build_scene_graph(state)

        self._active_seed = active_seed
        self._state = state
        self._scene_graph = scene_graph
        self._last_verifier_signal = "ok"
        self._step_count = 0

        obs = extract_residual_obs(
            state,
            scene_graph,
            last_verifier_signal=self._last_verifier_signal,
            step_index=self._step_count,
            max_steps=self.max_steps,
        )
        info: dict[str, Any] = {
            "scenario": active_scenario,
            "seed": active_seed,
            "schema_version": RESIDUAL_ENV_SCHEMA_VERSION,
        }
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._adapter is None or self._state is None:
            raise RuntimeError("ResidualSkillEnv is not initialized; call reset() first")

        # Validate action fail-closed before touching simulation
        clipped_action = _validate_box_action(action)

        prev_state = self._state
        prev_sg = self._scene_graph
        target_name = prev_state.goal.target_object
        was_holding_target = prev_state.robot.holding == target_name
        prev_dist = _target_to_dest_dist(prev_state)

        base_call = nominal_skill_for_state(prev_state, prev_sg)
        param_deltas = action_to_param_deltas(clipped_action, skill_name=base_call.skill)
        skill_call = apply_residual_to_skill_call(base_call, clipped_action)

        # Execute strictly through SimAdapter -> SafetyGate -> System-1 skill
        result = self._adapter.execute_skill(skill_call)

        self._step_count += 1
        self._state = result.state_after
        from robot_mem.planner.scene_graph import build_scene_graph

        self._scene_graph = build_scene_graph(self._state)
        self._last_verifier_signal = str(result.verifier_signal)

        is_holding_target = self._state.robot.holding == target_name
        new_dist = _target_to_dest_dist(self._state)
        safety_violation = bool(
            result.status == "REJECTED_BY_SAFETY" or result.safety_error is not None
        )

        # Deterministic reward shaping
        reward = -0.15
        reward += float(np.clip(prev_dist - new_dist, -0.5, 0.5)) * 2.0
        if (not was_holding_target) and is_holding_target:
            reward += 2.0
        if result.task_success:
            reward += 10.0
        if safety_violation:
            reward -= 2.0
        elif not result.ok:
            reward -= 0.5

        terminated = bool(result.task_success)
        truncated = bool((not terminated) and (self._step_count >= self.max_steps))

        obs = extract_residual_obs(
            self._state,
            self._scene_graph,
            last_verifier_signal=self._last_verifier_signal,
            step_index=self._step_count,
            max_steps=self.max_steps,
        )
        info: dict[str, Any] = {
            "verifier_signal": self._last_verifier_signal,
            "safety_violation": safety_violation,
            "task_success": bool(result.task_success),
            "skill_name": str(skill_call.skill),
            "param_deltas": dict(param_deltas),
        }
        return obs, float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode != "rgb_array":
            return None
        if self._adapter is None or self._state is None:
            raise RuntimeError("ResidualSkillEnv is not initialized; call reset() before render()")
        return self._adapter.render_rgb()

    def close(self) -> None:
        if self._adapter is not None:
            try:
                self._adapter.close()
            finally:
                self._adapter = None
        self._active_scenario = None
        self._state = None
        self._scene_graph = None


__all__ = [
    "RESIDUAL_ACTION_DIM",
    "RESIDUAL_ACTION_NAMES",
    "RESIDUAL_ACTION_SCALES",
    "RESIDUAL_ENV_SCHEMA_VERSION",
    "RESIDUAL_OBS_DIM",
    "ResidualEnvSpec",
    "ResidualSkillEnv",
    "action_to_param_deltas",
    "apply_residual_to_skill_call",
    "extract_residual_obs",
    "nominal_skill_for_state",
]
