"""Deterministic OutcomeVerifier classifying skill execution failures for System-2."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Protocol

from robot_mem.contracts import (
    GraspCall,
    PlaceCall,
    SafetyError,
    SceneState,
    SkillCall,
    SkillStatus,
    VerifierSignal,
)
from robot_mem.sim.env import BIN_CONTAINMENT_TOL_XY

TARGET_SHIFT_THRESHOLD_M = 0.03
NUDGE_MIN_DISPLACEMENT_M = 1e-4


@dataclass
class ExecutionMetrics:
    """Telemetry collected during a single System-1 skill execution."""

    pre_descent_target_pos: tuple[float, float, float] | None = None
    post_descent_target_pos: tuple[float, float, float] | None = None
    grasped_before_lift: bool = False
    obstacle_contact_during_skill: bool = False
    nudge_triggered_during_skill: bool = False
    target_displacement_m: float = 0.0
    final_bin_xy_error: float | None = None


@dataclass(frozen=True)
class VerifierDecision:
    """Canonical failure/success classification emitted by OutcomeVerifier."""

    signal: VerifierSignal
    reason: str


class _OutcomeLike(Protocol):
    ok: bool
    status: SkillStatus
    verifier_signal: str
    safety_error: SafetyError | None


class OutcomeVerifier:
    """Deterministic priority-ordered classifier mapping skill telemetry to VerifierSignal."""

    def classify(
        self,
        call: SkillCall | None,
        state_before: SceneState | None,
        state_after: SceneState,
        raw_outcome: _OutcomeLike,
        *,
        metrics: ExecutionMetrics | None = None,
    ) -> VerifierDecision:
        """Classify a skill execution outcome into one canonical ``VerifierSignal``."""
        del state_before, state_after  # Available for future stateful verifiers
        m = metrics if metrics is not None else ExecutionMetrics()

        # 1. Hard safety / runtime / timeout conditions always take top priority
        if raw_outcome.status == "REJECTED_BY_SAFETY" or raw_outcome.verifier_signal == "safety_rejected":
            return VerifierDecision(signal="safety_rejected", reason="Rejected by SafetyGate.")

        if (
            raw_outcome.safety_error is not None
            and raw_outcome.safety_error.code == "FORCE_LIMIT_EXCEEDED"
        ) or raw_outcome.verifier_signal == "collision_force_exceeded":
            return VerifierDecision(
                signal="collision_force_exceeded",
                reason="End-effector force exceeded SafetyGate limit.",
            )

        if raw_outcome.safety_error is not None:
            return VerifierDecision(
                signal="safety_rejected",
                reason=f"Aborted by SafetyGate ({raw_outcome.safety_error.code}).",
            )

        if raw_outcome.verifier_signal == "runtime_exception":
            return VerifierDecision(
                signal="runtime_exception",
                reason="Unexpected runtime exception caught fail-closed.",
            )

        if raw_outcome.status == "TIMEOUT" or raw_outcome.verifier_signal == "timeout":
            return VerifierDecision(
                signal="timeout",
                reason="Skill exhausted its bounded step budget before completion.",
            )

        # 2. Successful execution
        if raw_outcome.ok:
            return VerifierDecision(signal="ok", reason="Skill succeeded and passed post-checks.")

        # 3. Grasp-specific failure attribution (strict priority order)
        if isinstance(call, GraspCall):
            if m.target_displacement_m >= TARGET_SHIFT_THRESHOLD_M or (
                m.nudge_triggered_during_skill and m.target_displacement_m > NUDGE_MIN_DISPLACEMENT_M
            ):
                return VerifierDecision(
                    signal="target_shifted",
                    reason=(
                        f"Target {call.target!r} displaced by {m.target_displacement_m:.4f} m "
                        "during grasp descent."
                    ),
                )
            if m.obstacle_contact_during_skill:
                return VerifierDecision(
                    signal="blocked_by_obstacle",
                    reason=f"Gripper contacted blocking obstacle while grasping {call.target!r}.",
                )
            if m.grasped_before_lift:
                return VerifierDecision(
                    signal="object_slipped_during_lift",
                    reason=f"Target {call.target!r} was grasped before lift but slipped out during lift.",
                )
            return VerifierDecision(
                signal="gripper_closed_empty_after_lift",
                reason=f"Gripper closed empty or failed to lift {call.target!r}.",
            )

        # 4. Place-specific failure attribution
        if isinstance(call, PlaceCall):
            if raw_outcome.verifier_signal == "object_dropped":
                return VerifierDecision(
                    signal="object_dropped",
                    reason="Held object was dropped during transport before release.",
                )
            if m.final_bin_xy_error is not None and m.final_bin_xy_error > BIN_CONTAINMENT_TOL_XY:
                return VerifierDecision(
                    signal="placement_missed_bin",
                    reason=(
                        f"Released object missed bin tolerance "
                        f"(max_xy_err={m.final_bin_xy_error:.4f} m > {BIN_CONTAINMENT_TOL_XY:.3f} m)."
                    ),
                )
            return VerifierDecision(
                signal="target_not_reached",
                reason="Placement failed to reach target release condition.",
            )

        # 5. Move / push fallback
        return VerifierDecision(
            signal="target_not_reached",
            reason="Skill failed to reach its target condition.",
        )
