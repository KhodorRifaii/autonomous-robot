"""Module 5 controlled 4-arm ablation and publication plotting package."""

from __future__ import annotations

from robot_mem.eval.ablation import (
    ARM_DEFINITIONS,
    ARM_NAMES,
    ARM_ORDER,
    PHASE3_DEFAULT_SCENARIOS,
    compute_arm_metrics,
    format_phase3_table,
    run_phase3_ablation,
    sanitize_csv_cell,
)
from robot_mem.eval.plots import PNG_MAGIC, generate_ablation_plots

__all__ = [
    "ARM_DEFINITIONS",
    "ARM_NAMES",
    "ARM_ORDER",
    "PHASE3_DEFAULT_SCENARIOS",
    "PNG_MAGIC",
    "compute_arm_metrics",
    "format_phase3_table",
    "generate_ablation_plots",
    "run_phase3_ablation",
    "sanitize_csv_cell",
]
