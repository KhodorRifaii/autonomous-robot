"""Module 4 residual RL policy training and safe checkpoint loading."""

from __future__ import annotations

from robot_mem.learning.residual_policy import (
    DEFAULT_RESIDUAL_SCENARIOS,
    PolicyBundleResult,
    PolicyManifest,
    ResidualPolicyAdapter,
    train_residual_policy,
)

__all__ = [
    "DEFAULT_RESIDUAL_SCENARIOS",
    "PolicyBundleResult",
    "PolicyManifest",
    "ResidualPolicyAdapter",
    "train_residual_policy",
]
