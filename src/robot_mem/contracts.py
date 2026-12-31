"""Shared M1 <-> M2 Pydantic v2 data contracts and RobotEnvAdapter protocol.

All request and state models use ``extra="forbid"`` and reject non-finite
floats (``NaN`` / ``Inf``) as well as booleans disguised as numbers.
"""

from __future__ import annotations

import math
import numbers
from pathlib import Path
from typing import Annotated, Any, Literal, Protocol, Union, runtime_checkable

import numpy as np
from pydantic import (
    AfterValidator,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    field_validator,
    model_validator,
)

_STRICT_MODEL_CONFIG = ConfigDict(extra="forbid", allow_inf_nan=False)
_FROZEN_STRICT_MODEL_CONFIG = ConfigDict(extra="forbid", allow_inf_nan=False, frozen=True)
MAX_NUDGE_DELTA_M = 0.25


def _validate_finite_float(value: Any) -> float:
    """Ensure numeric values are real numbers (never bool) and finite."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Real):
        raise ValueError(f"Expected a finite real number, got {type(value).__name__}")
    try:
        out = float(value)
    except (OverflowError, TypeError, ValueError) as exc:
        raise ValueError(f"Numeric value cannot be represented as a finite float: {exc}") from exc
    if not math.isfinite(out):
        raise ValueError("Non-finite float (NaN or Inf) is not allowed")
    return out


def _validate_non_bool_int(value: Any) -> int:
    """Ensure integer fields do not silently coerce booleans."""
    if isinstance(value, (bool, np.bool_)) or not isinstance(value, numbers.Integral):
        raise ValueError(f"Expected an integer, got {type(value).__name__}")
    return int(value)


def _validate_non_empty_str(value: Any) -> str:
    """Ensure identifier strings are valid UTF-8 strings (no non-strings or lone surrogates)."""
    if not isinstance(value, str):
        raise ValueError(f"Expected a string, got {type(value).__name__}")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError("String contains invalid UTF-8 lone surrogate characters") from exc
    return value


def _validate_unit_quat(
    quat: tuple[float, float, float, float],
) -> tuple[float, float, float, float]:
    """Ensure quaternions are non-degenerate unit quaternions (within 1e-2)."""
    norm = math.sqrt(sum(c * c for c in quat))
    if not math.isfinite(norm) or abs(norm - 1.0) > 1e-2:
        raise ValueError(f"Quaternion must have unit norm (within 1e-2), got norm={norm:.6f}")
    return quat


FiniteFloat = Annotated[float, BeforeValidator(_validate_finite_float)]
StrictInt = Annotated[int, BeforeValidator(_validate_non_bool_int)]
StrictStr = Annotated[str, BeforeValidator(_validate_non_empty_str)]
Vec3 = tuple[FiniteFloat, FiniteFloat, FiniteFloat]
QuatXYZW = Annotated[
    tuple[FiniteFloat, FiniteFloat, FiniteFloat, FiniteFloat],
    AfterValidator(_validate_unit_quat),
]

SafetyErrorCode = Literal[
    "UNKNOWN_SKILL",
    "SCHEMA_INVALID",
    "RAW_CONTROL_FORBIDDEN",
    "OUT_OF_WORKSPACE",
    "PARAM_OUT_OF_BOUNDS",
    "OBJECT_NOT_FOUND",
    "PRECONDITION_FAILED",
    "VELOCITY_LIMIT_EXCEEDED",
    "FORCE_LIMIT_EXCEEDED",
]

SkillStatus = Literal[
    "SUCCESS",
    "REJECTED_BY_SAFETY",
    "EXECUTION_FAILED",
    "TIMEOUT",
]

ScenarioName = Literal[
    "clean",
    "blocking_obstacle",
    "mid_reach_nudge",
    "slippery_grasp",
    "swapped_layout",
    "multi_object_clutter",
]

ALLOWED_TARGET_OBJECTS: tuple[str, ...] = ("red_cube", "blue_cube", "green_cube")
ALLOWED_DESTINATIONS: tuple[str, ...] = ("bin", "sort_zone")
ALLOWED_CAMERAS: tuple[str, ...] = ("agentview", "frontview", "robot0_eye_in_hand")

VERIFIER_SIGNALS: tuple[str, ...] = (
    "ok",
    "blocked_by_obstacle",
    "gripper_closed_empty_after_lift",
    "object_slipped_during_lift",
    "target_shifted",
    "placement_missed_bin",
    "object_dropped",
    "target_not_reached",
    "collision_force_exceeded",
    "safety_rejected",
    "timeout",
    "runtime_exception",
)

VerifierSignal = Literal[
    "ok",
    "blocked_by_obstacle",
    "gripper_closed_empty_after_lift",
    "object_slipped_during_lift",
    "target_shifted",
    "placement_missed_bin",
    "object_dropped",
    "target_not_reached",
    "collision_force_exceeded",
    "safety_rejected",
    "timeout",
    "runtime_exception",
]


class PerturbationConfig(BaseModel):
    """Immutable configuration for deterministic Phase 2 simulation perturbations."""

    model_config = _FROZEN_STRICT_MODEL_CONFIG

    scenario: ScenarioName = "clean"
    obstacle_offset_xy: tuple[FiniteFloat, FiniteFloat] = (0.0, 0.042)
    nudge_dxyz: Vec3 = (0.07, 0.0, 0.0)
    nudge_trigger_step: StrictInt = 8
    slippery_friction: tuple[FiniteFloat, FiniteFloat, FiniteFloat] = (0.03, 0.001, 0.0001)
    swapped_bin_pos: Vec3 = (0.0, -0.18, 0.804)

    @model_validator(mode="after")
    def _validate_perturbation_bounds(self) -> PerturbationConfig:
        if self.nudge_trigger_step < 1:
            raise ValueError(
                f"nudge_trigger_step must be >= 1, got {self.nudge_trigger_step}"
            )
        nudge_mag = math.sqrt(sum(c * c for c in self.nudge_dxyz))
        if nudge_mag > MAX_NUDGE_DELTA_M:
            raise ValueError(
                f"nudge_dxyz magnitude {nudge_mag:.4f} m exceeds MAX_NUDGE_DELTA_M="
                f"{MAX_NUDGE_DELTA_M:.4f} m"
            )
        if self.scenario == "mid_reach_nudge" and nudge_mag < 1e-3:
            raise ValueError(
                "mid_reach_nudge requires a non-zero nudge_dxyz (magnitude >= 1e-3 m)"
            )
        if any(f <= 0.0 for f in self.slippery_friction):
            raise ValueError(
                f"slippery_friction entries must be strictly positive, got {self.slippery_friction}"
            )
        return self


class ObjectState(BaseModel):
    """Geometric and contact truth for one object in the tabletop scene."""

    model_config = _STRICT_MODEL_CONFIG

    name: StrictStr
    pos_xyz: Vec3
    quat_xyzw: QuatXYZW
    bbox_xyz: Vec3
    in_gripper: bool
    contact_with: list[StrictStr]
    movable: bool = True


class RobotState(BaseModel):
    """End-effector pose, gripper opening, held object, and EE force norm."""

    model_config = _STRICT_MODEL_CONFIG

    ee_xyz: Vec3
    ee_quat_xyzw: QuatXYZW
    gripper_width: FiniteFloat
    holding: StrictStr | None
    ee_force_norm: FiniteFloat


class GoalSpec(BaseModel):
    """Task goal specification and deterministic completion status."""

    model_config = _STRICT_MODEL_CONFIG

    instruction: StrictStr
    target_object: StrictStr
    destination: StrictStr
    destination_xyz: Vec3
    success: bool


class SceneState(BaseModel):
    """JSON-serializable geometric and contact snapshot of the scene.

    ``sim_steps`` counts exact post-reset episode ``env.step()`` calls since
    ``reset()`` returned (always ``0`` immediately after ``reset()``; internal
    reset settling ticks are tracked separately on the adapter/environment).
    """

    model_config = _STRICT_MODEL_CONFIG

    scene_id: StrictStr
    seed: StrictInt
    step: StrictInt
    sim_steps: StrictInt
    objects: dict[StrictStr, ObjectState]
    robot: RobotState
    goal: GoalSpec

    @model_validator(mode="after")
    def _validate_cross_field_consistency(self) -> SceneState:
        if self.step < 0:
            raise ValueError(f"step must be non-negative, got {self.step}")
        if self.sim_steps < 0:
            raise ValueError(f"sim_steps must be non-negative, got {self.sim_steps}")

        for key, obj in self.objects.items():
            if key != obj.name:
                raise ValueError(
                    f"objects key {key!r} does not match ObjectState.name {obj.name!r}"
                )

        holding = self.robot.holding
        in_gripper_names = [name for name, obj in self.objects.items() if obj.in_gripper]
        if len(in_gripper_names) > 1:
            raise ValueError(
                f"At most one object may have in_gripper == True, got {in_gripper_names}"
            )
        if in_gripper_names:
            if holding != in_gripper_names[0]:
                raise ValueError(
                    f"objects[{in_gripper_names[0]!r}].in_gripper == True requires "
                    f"robot.holding == {in_gripper_names[0]!r}, got {holding!r}"
                )
        elif holding is not None:
            if holding not in self.objects:
                raise ValueError(
                    f"robot.holding {holding!r} does not exist in SceneState.objects"
                )
            raise ValueError(
                f"robot.holding {holding!r} requires objects[{holding!r}].in_gripper == True"
            )

        if self.scene_id != "uninitialized":
            if self.goal.target_object not in self.objects:
                raise ValueError(
                    f"goal.target_object {self.goal.target_object!r} not found in SceneState.objects"
                )
            if self.goal.destination not in self.objects:
                raise ValueError(
                    f"goal.destination {self.goal.destination!r} not found in SceneState.objects"
                )
        return self


class MoveToCall(BaseModel):
    """Move end-effector to a Cartesian target position."""

    model_config = _STRICT_MODEL_CONFIG

    skill: Literal["move_to"] = "move_to"
    target_xyz: Vec3
    speed_scale: FiniteFloat = 0.5


class GraspCall(BaseModel):
    """Approach, descend, close gripper on, and lift a named target object."""

    model_config = _STRICT_MODEL_CONFIG

    skill: Literal["grasp"] = "grasp"
    target: StrictStr
    approach: Literal["top_down", "angled"] = "top_down"
    z_offset: FiniteFloat = 0.0
    approach_pitch_deg: FiniteFloat = 0.0
    speed_scale: FiniteFloat = 0.5


class PlaceCall(BaseModel):
    """Transport held object over a destination and release it cleanly."""

    model_config = _STRICT_MODEL_CONFIG

    skill: Literal["place"] = "place"
    destination: StrictStr
    target_xyz: Vec3 | None = None
    release_height: FiniteFloat = 0.04
    speed_scale: FiniteFloat = 0.5


class PushAsideCall(BaseModel):
    """Push a named tabletop object laterally by (dx, dy)."""

    model_config = _STRICT_MODEL_CONFIG

    skill: Literal["push_aside"] = "push_aside"
    target: StrictStr
    dx: FiniteFloat
    dy: FiniteFloat
    speed_scale: FiniteFloat = 0.4


SkillCall = Annotated[
    Union[MoveToCall, GraspCall, PlaceCall, PushAsideCall],
    Field(discriminator="skill"),
]


class SafetyError(BaseModel):
    """Structured fail-closed rejection or runtime safety abort."""

    model_config = _STRICT_MODEL_CONFIG

    code: SafetyErrorCode
    message: StrictStr
    field: StrictStr | None = None
    bounds: dict[StrictStr, list[FiniteFloat]] | None = None


class SkillResult(BaseModel):
    """Outcome of a single high-level skill request through SafetyGate."""

    model_config = _STRICT_MODEL_CONFIG

    ok: bool
    skill: SkillCall | None
    raw_call: dict[str, Any] | None = None
    status: SkillStatus
    safety_error: SafetyError | None = None
    verifier_signal: StrictStr
    steps_taken: StrictInt
    duration_ms: FiniteFloat
    state_after: SceneState
    task_success: bool
    keyframe_path: StrictStr | None = None

    @field_validator("keyframe_path")
    @classmethod
    def _validate_keyframe_path(cls, value: str | None) -> str | None:
        if value is None:
            return None
        if "\x00" in value:
            raise ValueError("keyframe_path must not contain null bytes")
        if ".." in Path(value).parts:
            raise ValueError("keyframe_path must not contain parent-directory traversal ('..')")
        return value


@runtime_checkable
class RobotEnvAdapter(Protocol):
    """System-1 simulator adapter protocol consumed by System-2 planner."""

    def reset(self, seed: int = 0) -> SceneState:
        """Reset simulation deterministically with ``seed`` and return state."""
        ...

    def get_scene_state(self) -> SceneState:
        """Return current geometric and contact truth."""
        ...

    def execute_skill(self, call: SkillCall | dict[str, Any]) -> SkillResult:
        """Validate ``call`` through SafetyGate and execute one skill."""
        ...

    def render_rgb(self, camera: str = "agentview") -> np.ndarray:
        """Render an upright (H, W, 3) uint8 RGB image from ``camera``."""
        ...

    def close(self) -> None:
        """Release MuJoCo and offscreen OpenGL resources cleanly."""
        ...


RESIDUAL_ENV_SCHEMA_VERSION: str = "residual_skill_env_v1"
RESIDUAL_OBS_DIM: int = 35
RESIDUAL_ACTION_DIM: int = 6
RESIDUAL_ACTION_NAMES: tuple[str, ...] = (
    "z_offset_delta",
    "speed_scale_delta",
    "approach_pitch_deg_delta",
    "push_dx_delta",
    "push_dy_delta",
    "release_height_delta",
)
RESIDUAL_ACTION_SCALES: dict[str, float] = {
    "z_offset_delta": 0.025,
    "speed_scale_delta": 0.35,
    "approach_pitch_deg_delta": 20.0,
    "push_dx_delta": 0.10,
    "push_dy_delta": 0.10,
    "release_height_delta": 0.03,
}


class ResidualEnvSpec(BaseModel):
    """Immutable specification of the M4 ResidualSkillEnv observation/action contract."""

    model_config = _FROZEN_STRICT_MODEL_CONFIG

    schema_version: StrictStr = RESIDUAL_ENV_SCHEMA_VERSION
    obs_dim: StrictInt = RESIDUAL_OBS_DIM
    action_dim: StrictInt = RESIDUAL_ACTION_DIM
    action_names: tuple[StrictStr, ...] = RESIDUAL_ACTION_NAMES
    obs_clip_low: FiniteFloat = -10.0
    obs_clip_high: FiniteFloat = 10.0

    @model_validator(mode="after")
    def _validate_residual_spec(self) -> ResidualEnvSpec:
        if not self.schema_version.strip():
            raise ValueError("schema_version must be a non-empty string")
        if self.obs_dim < 1:
            raise ValueError(f"obs_dim must be >= 1, got {self.obs_dim}")
        if self.action_dim < 1:
            raise ValueError(f"action_dim must be >= 1, got {self.action_dim}")
        if len(self.action_names) != self.action_dim:
            raise ValueError(
                f"len(action_names)={len(self.action_names)} must match action_dim={self.action_dim}"
            )
        if self.obs_clip_low >= self.obs_clip_high:
            raise ValueError(
                f"obs_clip_low ({self.obs_clip_low}) must be strictly less than "
                f"obs_clip_high ({self.obs_clip_high})"
            )
        return self
