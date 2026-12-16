"""Deterministic fail-closed SafetyGate for System-2 -> System-1 skill calls.

Every skill command passes through ``SafetyGate.validate`` before touching
``env.step()``, and every control step passes through ``clamp_action`` and
``check_force``.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
from pydantic import BaseModel, TypeAdapter, ValidationError

from robot_mem.contracts import (
    GraspCall,
    MoveToCall,
    PlaceCall,
    PushAsideCall,
    SafetyError,
    SceneState,
    SkillCall,
)

ALLOWED_SKILLS: frozenset[str] = frozenset({"move_to", "grasp", "place", "push_aside"})

FORBIDDEN_RAW_KEYS: frozenset[str] = frozenset(
    {
        "ctrl",
        "torque",
        "torques",
        "joint_pos",
        "joint_vel",
        "joint_torques",
        "qpos",
        "qvel",
        "action",
        "motor",
        "actuator",
    }
)

DEFAULT_WORKSPACE_BOUNDS: dict[str, list[float]] = {
    "x": [-0.30, 0.30],
    "y": [-0.35, 0.35],
    "z": [0.80, 1.30],
}

SPEED_BOUNDS: dict[str, list[float]] = {
    "move_to": [0.1, 1.0],
    "grasp": [0.1, 1.0],
    "place": [0.1, 1.0],
    "push_aside": [0.1, 0.8],
}

PARAM_BOUNDS: dict[str, list[float]] = {
    "z_offset": [-0.03, 0.05],
    "approach_pitch_deg": [0.0, 45.0],
    "release_height": [0.01, 0.15],
    "dx": [-0.20, 0.20],
    "dy": [-0.20, 0.20],
}

_MAX_SCAN_DEPTH = 16
_MAX_SCAN_NODES = 512
_SKILL_CALL_ADAPTER: TypeAdapter[SkillCall] = TypeAdapter(SkillCall)


@dataclass(frozen=True)
class GateDecision:
    """Result of pre-execution SafetyGate validation."""

    allowed: bool
    skill: SkillCall | None
    raw_call: dict[str, Any] | None
    error: SafetyError | None = None


def _sanitize_value(
    value: Any,
    *,
    depth: int = 0,
    seen: set[int] | None = None,
    budget: list[int] | None = None,
) -> Any:
    """Convert arbitrary/adversarial input into a bounded JSON-safe snapshot."""
    if seen is None:
        seen = set()
    if budget is None:
        budget = [_MAX_SCAN_NODES]

    if budget[0] <= 0 or depth > _MAX_SCAN_DEPTH:
        return "<truncated>"
    budget[0] -= 1

    if value is None or isinstance(value, (bool, int, str)):
        return value
    if isinstance(value, float):
        if math.isnan(value):
            return "<NaN>"
        if math.isinf(value):
            return "<Inf>" if value > 0 else "<-Inf>"
        return value
    if isinstance(value, Mapping):
        obj_id = id(value)
        if obj_id in seen:
            return "<cycle>"
        seen.add(obj_id)
        out: dict[str, Any] = {}
        try:
            for k, v in value.items():
                if budget[0] <= 0:
                    out["<truncated>"] = True
                    break
                key_str = k if isinstance(k, str) else f"<non-str:{type(k).__name__}>"
                out[key_str] = _sanitize_value(v, depth=depth + 1, seen=seen, budget=budget)
        finally:
            seen.discard(obj_id)
        return out
    if isinstance(value, (list, tuple)):
        obj_id = id(value)
        if obj_id in seen:
            return "<cycle>"
        seen.add(obj_id)
        try:
            items = []
            for item in value:
                if budget[0] <= 0:
                    items.append("<truncated>")
                    break
                items.append(_sanitize_value(item, depth=depth + 1, seen=seen, budget=budget))
            return items
        finally:
            seen.discard(obj_id)
    return f"<{type(value).__name__}>"


def _extract_raw_mapping(call: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Extract raw dictionary from a SkillCall or Mapping without trusting model_construct."""
    if isinstance(call, BaseModel):
        data: dict[str, Any] = {}
        for k, v in vars(call).items():
            if not k.startswith("_"):
                data[k] = v
        extra = getattr(call, "__pydantic_extra__", None)
        if isinstance(extra, Mapping):
            for k, v in extra.items():
                data[k] = v
        return data, None
    if isinstance(call, Mapping):
        raw: dict[str, Any] = {}
        for k, v in call.items():
            if not isinstance(k, str):
                return None, f"Dictionary keys must be strings, got {type(k).__name__}"
            raw[k] = v
        return raw, None
    return None, f"Skill call must be a SkillCall or dict, got {type(call).__name__}"


def _scan_structure_and_forbidden_keys(
    obj: Any,
    *,
    path: str = "",
    depth: int = 0,
    seen: set[int] | None = None,
    budget: list[int] | None = None,
) -> tuple[str | None, str | None]:
    """Recursively scan payload for forbidden raw-control keys and structural hazards.

    Returns ``(forbidden_field_path, schema_error_message)``.
    """
    if seen is None:
        seen = set()
    if budget is None:
        budget = [_MAX_SCAN_NODES]

    if depth > _MAX_SCAN_DEPTH:
        return None, f"Input nesting exceeds maximum depth {_MAX_SCAN_DEPTH}"
    if budget[0] <= 0:
        return None, f"Input exceeds maximum node budget {_MAX_SCAN_NODES}"
    budget[0] -= 1

    if isinstance(obj, Mapping):
        obj_id = id(obj)
        if obj_id in seen:
            return None, "Cyclic reference detected in skill payload"
        seen.add(obj_id)
        try:
            for k, v in obj.items():
                if not isinstance(k, str):
                    return None, f"Non-string key {type(k).__name__} in skill payload"
                child_path = f"{path}.{k}" if path else k
                if k.strip().lower() in FORBIDDEN_RAW_KEYS:
                    return child_path, None
                forbidden, err = _scan_structure_and_forbidden_keys(
                    v, path=child_path, depth=depth + 1, seen=seen, budget=budget
                )
                if forbidden is not None or err is not None:
                    return forbidden, err
        finally:
            seen.discard(obj_id)
    elif isinstance(obj, (list, tuple)):
        obj_id = id(obj)
        if obj_id in seen:
            return None, "Cyclic reference detected in skill payload"
        seen.add(obj_id)
        try:
            for idx, item in enumerate(obj):
                child_path = f"{path}[{idx}]"
                forbidden, err = _scan_structure_and_forbidden_keys(
                    item, path=child_path, depth=depth + 1, seen=seen, budget=budget
                )
                if forbidden is not None or err is not None:
                    return forbidden, err
        finally:
            seen.discard(obj_id)
    return None, None


class SafetyGate:
    """Fail-closed safety validator and runtime clamp between System-2 and System-1."""

    def __init__(
        self,
        workspace_bounds: dict[str, list[float]] | None = None,
        max_force_norm: float = 120.0,
    ) -> None:
        bounds = workspace_bounds or DEFAULT_WORKSPACE_BOUNDS
        self.workspace_bounds: dict[str, list[float]] = {
            axis: [float(bounds[axis][0]), float(bounds[axis][1])]
            for axis in ("x", "y", "z")
        }
        if not math.isfinite(max_force_norm) or max_force_norm <= 0.0:
            raise ValueError("max_force_norm must be a positive finite float")
        self.max_force_norm = float(max_force_norm)

    def _copy_workspace_bounds(self) -> dict[str, list[float]]:
        return {axis: list(lims) for axis, lims in self.workspace_bounds.items()}

    def _point_in_workspace(self, xyz: tuple[float, float, float]) -> str | None:
        for idx, axis in enumerate(("x", "y", "z")):
            lo, hi = self.workspace_bounds[axis]
            if not math.isfinite(xyz[idx]) or xyz[idx] < lo or xyz[idx] > hi:
                return axis
        return None

    def validate(
        self,
        call: SkillCall | dict[str, Any],
        scene_state: SceneState | None,
        *,
        env_initialized: bool,
    ) -> GateDecision:
        """Run all pre-execution checks in strict fail-closed order."""
        sanitized_raw = _sanitize_value(call) if isinstance(call, Mapping) else None
        if isinstance(call, BaseModel):
            raw_for_log, _ = _extract_raw_mapping(call)
            sanitized_raw = _sanitize_value(raw_for_log) if raw_for_log is not None else None

        # (1) Environment must be initialized (reset called and not closed)
        if not env_initialized or scene_state is None:
            return GateDecision(
                allowed=False,
                skill=None,
                raw_call=sanitized_raw if isinstance(sanitized_raw, dict) else None,
                error=SafetyError(
                    code="PRECONDITION_FAILED",
                    message="Simulation environment is not initialized; call reset() first.",
                ),
            )

        # (2) Extract mapping and recursively scan for forbidden raw-control keys
        raw_dict, extract_err = _extract_raw_mapping(call)
        if raw_dict is None:
            return GateDecision(
                allowed=False,
                skill=None,
                raw_call=sanitized_raw if isinstance(sanitized_raw, dict) else None,
                error=SafetyError(
                    code="SCHEMA_INVALID",
                    message=extract_err or "Invalid skill call type.",
                ),
            )

        safe_raw_dict = _sanitize_value(raw_dict)
        if not isinstance(safe_raw_dict, dict):
            safe_raw_dict = None

        forbidden_field, struct_err = _scan_structure_and_forbidden_keys(raw_dict)
        if forbidden_field is not None:
            return GateDecision(
                allowed=False,
                skill=None,
                raw_call=safe_raw_dict,
                error=SafetyError(
                    code="RAW_CONTROL_FORBIDDEN",
                    message=f"Raw motor/joint control key '{forbidden_field}' is strictly forbidden.",
                    field=forbidden_field,
                ),
            )
        if struct_err is not None:
            return GateDecision(
                allowed=False,
                skill=None,
                raw_call=safe_raw_dict,
                error=SafetyError(
                    code="SCHEMA_INVALID",
                    message=struct_err,
                ),
            )

        # (3) Allowlisted skill & strict Pydantic validation (rejects extra fields, bools, NaN/Inf)
        if "skill" not in raw_dict:
            return GateDecision(
                allowed=False,
                skill=None,
                raw_call=safe_raw_dict,
                error=SafetyError(
                    code="SCHEMA_INVALID",
                    message="Missing required field 'skill'.",
                    field="skill",
                ),
            )
        skill_name = raw_dict["skill"]
        if not isinstance(skill_name, str) or skill_name not in ALLOWED_SKILLS:
            return GateDecision(
                allowed=False,
                skill=None,
                raw_call=safe_raw_dict,
                error=SafetyError(
                    code="UNKNOWN_SKILL",
                    message=f"Skill {skill_name!r} is not in allowlist {sorted(ALLOWED_SKILLS)}.",
                    field="skill",
                ),
            )

        try:
            parsed: SkillCall = _SKILL_CALL_ADAPTER.validate_python(raw_dict)
        except ValidationError as exc:
            first = exc.errors()[0] if exc.errors() else {}
            loc = first.get("loc", ())
            field_path = ".".join(str(p) for p in loc) if loc else None
            msg = str(first.get("msg", "Skill schema validation failed."))
            return GateDecision(
                allowed=False,
                skill=None,
                raw_call=safe_raw_dict,
                error=SafetyError(
                    code="SCHEMA_INVALID",
                    message=f"Schema validation failed: {msg}",
                    field=field_path,
                ),
            )

        # (4) Speed scale bounds
        speed_lo, speed_hi = SPEED_BOUNDS[parsed.skill]
        if parsed.speed_scale < speed_lo or parsed.speed_scale > speed_hi:
            return GateDecision(
                allowed=False,
                skill=parsed,
                raw_call=safe_raw_dict,
                error=SafetyError(
                    code="VELOCITY_LIMIT_EXCEEDED",
                    message=(
                        f"speed_scale={parsed.speed_scale} outside allowed range "
                        f"[{speed_lo}, {speed_hi}] for skill '{parsed.skill}'."
                    ),
                    field="speed_scale",
                    bounds={"speed_scale": [speed_lo, speed_hi]},
                ),
            )

        # (5) Skill-specific parameter bounds
        param_err = self._check_param_bounds(parsed)
        if param_err is not None:
            return GateDecision(
                allowed=False,
                skill=parsed,
                raw_call=safe_raw_dict,
                error=param_err,
            )

        # (6) Target / destination object existence
        obj_err = self._check_object_exists(parsed, scene_state)
        if obj_err is not None:
            return GateDecision(
                allowed=False,
                skill=parsed,
                raw_call=safe_raw_dict,
                error=obj_err,
            )

        # (7) Physical preconditions
        pre_err = self._check_preconditions(parsed, scene_state)
        if pre_err is not None:
            return GateDecision(
                allowed=False,
                skill=parsed,
                raw_call=safe_raw_dict,
                error=pre_err,
            )

        # (8) Workspace AABB check on resolved target coordinates
        ws_err = self._check_workspace(parsed, scene_state)
        if ws_err is not None:
            return GateDecision(
                allowed=False,
                skill=parsed,
                raw_call=safe_raw_dict,
                error=ws_err,
            )

        return GateDecision(
            allowed=True,
            skill=parsed,
            raw_call=safe_raw_dict,
            error=None,
        )

    def _check_param_bounds(self, call: SkillCall) -> SafetyError | None:
        checks: list[tuple[str, float]] = []
        if isinstance(call, GraspCall):
            checks.append(("z_offset", call.z_offset))
            checks.append(("approach_pitch_deg", call.approach_pitch_deg))
        elif isinstance(call, PlaceCall):
            checks.append(("release_height", call.release_height))
        elif isinstance(call, PushAsideCall):
            checks.append(("dx", call.dx))
            checks.append(("dy", call.dy))

        for field_name, val in checks:
            lo, hi = PARAM_BOUNDS[field_name]
            if val < lo or val > hi:
                return SafetyError(
                    code="PARAM_OUT_OF_BOUNDS",
                    message=f"Parameter '{field_name}'={val} outside allowed range [{lo}, {hi}].",
                    field=field_name,
                    bounds={field_name: [lo, hi]},
                )
        return None

    def _check_object_exists(
        self, call: SkillCall, scene_state: SceneState
    ) -> SafetyError | None:
        if isinstance(call, (GraspCall, PushAsideCall)):
            if call.target not in scene_state.objects:
                return SafetyError(
                    code="OBJECT_NOT_FOUND",
                    message=f"Target object {call.target!r} does not exist in scene.",
                    field="target",
                )
        elif isinstance(call, PlaceCall):
            if call.destination not in scene_state.objects:
                return SafetyError(
                    code="OBJECT_NOT_FOUND",
                    message=f"Destination {call.destination!r} does not exist in scene.",
                    field="destination",
                )
        return None

    def _check_preconditions(
        self, call: SkillCall, scene_state: SceneState
    ) -> SafetyError | None:
        holding = scene_state.robot.holding
        if isinstance(call, GraspCall) and holding is not None:
            return SafetyError(
                code="PRECONDITION_FAILED",
                message=f"Cannot grasp {call.target!r} while already holding {holding!r}.",
                field="target",
            )
        if isinstance(call, PlaceCall) and holding is None:
            return SafetyError(
                code="PRECONDITION_FAILED",
                message="Cannot place when gripper is not holding any object.",
                field="destination",
            )
        if isinstance(call, PushAsideCall) and holding == call.target:
            return SafetyError(
                code="PRECONDITION_FAILED",
                message=f"Cannot push {call.target!r} while holding it in gripper.",
                field="target",
            )
        return None

    def _check_workspace(
        self, call: SkillCall, scene_state: SceneState
    ) -> SafetyError | None:
        points: list[tuple[str, tuple[float, float, float]]] = []
        if isinstance(call, MoveToCall):
            points.append(("target_xyz", call.target_xyz))
        elif isinstance(call, GraspCall):
            obj = scene_state.objects[call.target]
            ox, oy, oz = obj.pos_xyz
            points.append(("target", (ox, oy, oz + call.z_offset)))
        elif isinstance(call, PlaceCall):
            if call.target_xyz is not None:
                tx, ty, tz = call.target_xyz
                points.append(("target_xyz", (tx, ty, tz)))
                points.append(("target_xyz", (tx, ty, tz + call.release_height)))
            else:
                dest = scene_state.objects[call.destination]
                dx, dy, dz = dest.pos_xyz
                dest_top_z = dz + dest.bbox_xyz[2] * 0.5
                points.append(("destination", (dx, dy, dest_top_z)))
                points.append(("destination", (dx, dy, dest_top_z + call.release_height)))
        elif isinstance(call, PushAsideCall):
            obj = scene_state.objects[call.target]
            ox, oy, oz = obj.pos_xyz
            points.append(("target", (ox, oy, oz)))
            points.append(("dx", (ox + call.dx, oy + call.dy, oz)))
            push_norm = math.hypot(call.dx, call.dy)
            if push_norm >= 1e-6:
                ux = call.dx / push_norm
                uy = call.dy / push_norm
                standoff = 0.065
                points.append(("target", (ox - ux * standoff, oy - uy * standoff, oz)))

        for field_name, pt in points:
            bad_axis = self._point_in_workspace(pt)
            if bad_axis is not None:
                return SafetyError(
                    code="OUT_OF_WORKSPACE",
                    message=(
                        f"Resolved target point {pt} violates workspace bound on axis "
                        f"'{bad_axis}' {self.workspace_bounds[bad_axis]}."
                    ),
                    field=field_name,
                    bounds=self._copy_workspace_bounds(),
                )
        return None

    def clamp_action(self, action: np.ndarray, speed_scale: float) -> np.ndarray:
        """Clamp a 7-DoF OSC_POSE action vector [dx, dy, dz, rx, ry, rz, grip]."""
        arr = np.asarray(action, dtype=np.float64).copy()
        if arr.shape != (7,) or not np.all(np.isfinite(arr)):
            raise ValueError("OSC action must be a finite 7-element vector")
        if not math.isfinite(speed_scale) or speed_scale <= 0.0:
            raise ValueError("speed_scale must be a positive finite float")
        limit = min(float(speed_scale), 1.0)
        arr[:6] = np.clip(arr[:6], -limit, limit)
        arr[6] = float(np.clip(arr[6], -1.0, 1.0))
        return arr

    def check_force(self, ee_force_norm: float) -> SafetyError | None:
        """Fail-closed check on end-effector force magnitude."""
        if not math.isfinite(ee_force_norm) or ee_force_norm > self.max_force_norm:
            return SafetyError(
                code="FORCE_LIMIT_EXCEEDED",
                message=(
                    f"End-effector force norm {ee_force_norm:.2f} N exceeds limit "
                    f"{self.max_force_norm:.2f} N."
                ),
                field="ee_force_norm",
                bounds={"ee_force_norm": [0.0, self.max_force_norm]},
            )
        return None
