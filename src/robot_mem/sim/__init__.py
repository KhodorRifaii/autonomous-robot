"""Simulation subpackage (Module 1 + Phase 2A perturbations & OutcomeVerifier).

Ensures macOS Darwin CGL <-> Linux EGL parity before any ``robosuite`` or
``mujoco`` import occurs.
"""

from __future__ import annotations

import os
import platform


def configure_mujoco_gl() -> str | None:
    """Enforce macOS/Linux MuJoCo GL backend parity before importing robosuite.

    On macOS (``Darwin``), unsets ``MUJOCO_GL`` when set to ``egl`` so native
    CGL offscreen rendering works cleanly. On Linux (e.g. Kaggle T4), leaves
    ``MUJOCO_GL`` untouched.
    """
    current = os.environ.get("MUJOCO_GL")
    if platform.system() == "Darwin" and current is not None and current.strip().lower() == "egl":
        os.environ.pop("MUJOCO_GL", None)
        return None
    return current


configure_mujoco_gl()

from robot_mem.contracts import (  # noqa: E402
    RESIDUAL_ACTION_DIM,
    RESIDUAL_ACTION_NAMES,
    RESIDUAL_ACTION_SCALES,
    RESIDUAL_ENV_SCHEMA_VERSION,
    RESIDUAL_OBS_DIM,
    PerturbationConfig,
    ResidualEnvSpec,
)
from robot_mem.sim.adapter import SimAdapter  # noqa: E402
from robot_mem.sim.env import TabletopPickPlaceEnv  # noqa: E402
from robot_mem.sim.recorder import RolloutRecorder  # noqa: E402
from robot_mem.sim.residual_env import (  # noqa: E402
    ResidualSkillEnv,
    action_to_param_deltas,
    apply_residual_to_skill_call,
    extract_residual_obs,
    nominal_skill_for_state,
)
from robot_mem.sim.safety import SafetyGate  # noqa: E402
from robot_mem.sim.verifier import (  # noqa: E402
    ExecutionMetrics,
    OutcomeVerifier,
    VerifierDecision,
)

__all__ = [
    "ExecutionMetrics",
    "OutcomeVerifier",
    "PerturbationConfig",
    "RESIDUAL_ACTION_DIM",
    "RESIDUAL_ACTION_NAMES",
    "RESIDUAL_ACTION_SCALES",
    "RESIDUAL_ENV_SCHEMA_VERSION",
    "RESIDUAL_OBS_DIM",
    "ResidualEnvSpec",
    "ResidualSkillEnv",
    "RolloutRecorder",
    "SafetyGate",
    "SimAdapter",
    "TabletopPickPlaceEnv",
    "VerifierDecision",
    "action_to_param_deltas",
    "apply_residual_to_skill_call",
    "configure_mujoco_gl",
    "extract_residual_obs",
    "nominal_skill_for_state",
]
