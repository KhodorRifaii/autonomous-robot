"""Headless publication-quality matplotlib plots for the Phase 3 4-arm ablation.

Forces the non-interactive ``Agg`` backend before importing ``pyplot`` so plot
generation works cleanly on headless Linux (Kaggle T4) and macOS CI.
"""

from __future__ import annotations

import math
import numbers
import os
import shutil
import stat
import tempfile
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

from robot_mem.learning.residual_policy import (  # noqa: E402
    _check_ancestor_chain,
    _check_writable_regular_file,
    _validate_dir_path,
)

PNG_MAGIC = b"\x89PNG\r\n\x1a\n"

# Colorblind-safe Okabe-Ito palette for the 4 ablation arms
_ARM_STYLES: tuple[tuple[str, str, str], ...] = (
    ("arm0", "Arm 0: No Memory / No REFLECT", "#0072B2"),
    ("arm1", "Arm 1: REFLECT Only", "#E69F00"),
    ("arm2", "Arm 2: Memory + REFLECT", "#009E73"),
    ("arm3", "Arm 3: Memory + Residual RL", "#CC79A7"),
)


def _atomic_save_png(fig: Any, target_path: Path) -> Path:
    """Save ``fig`` as a PNG atomically with ``0o600`` mode and PNG magic-byte verification."""
    parent = target_path.parent
    _check_ancestor_chain(parent)
    _check_writable_regular_file(target_path, label=target_path.name)

    staging_dir = Path(tempfile.mkdtemp(prefix=".plot_stage_", dir=str(parent)))
    try:
        os.chmod(staging_dir, 0o700)
        staged = staging_dir / target_path.name
        fig.savefig(str(staged), format="png", dpi=200, bbox_inches="tight", facecolor="white")
        os.chmod(staged, 0o600)

        st = os.lstat(staged)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1 or st.st_size < len(PNG_MAGIC):
            raise ValueError(f"Staged PNG artifact is invalid or empty: {staged}")
        with staged.open("rb") as fh:
            header = fh.read(len(PNG_MAGIC))
        if header != PNG_MAGIC:
            raise ValueError(f"Staged PNG artifact failed PNG header verification: {staged}")

        _check_ancestor_chain(parent)
        _check_writable_regular_file(target_path, label=target_path.name)
        os.replace(str(staged), str(target_path))
        return target_path
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


def _format_scenario_label(scenario: str, *, non_discriminating: bool) -> str:
    """Wrap scenario names onto at most 3 lines (including ``(non-disc)`` when set)."""
    words = [w for w in scenario.split("_") if w]
    if not words:
        return "(non-disc)" if non_discriminating else scenario
    max_name_lines = 2 if non_discriminating else 3
    lines = list(words)
    while len(lines) > max_name_lines:
        best_idx = min(
            range(len(lines) - 1),
            key=lambda i: len(lines[i]) + len(lines[i + 1]),
        )
        lines[best_idx : best_idx + 2] = [f"{lines[best_idx]} {lines[best_idx + 1]}"]
    if non_discriminating:
        lines.append("(non-disc)")
    return "\n".join(lines)


def _extract_groups(
    summary: Mapping[str, Any],
) -> tuple[list[str], list[Mapping[str, Any]]]:
    """Extract ordered (label, arms_dict) groups for per-scenario + OVERALL."""
    per_scenario = summary.get("per_scenario")
    overall = summary.get("overall")
    if not isinstance(per_scenario, Mapping) or not per_scenario:
        raise ValueError("summary['per_scenario'] must be a non-empty mapping")
    if not isinstance(overall, Mapping):
        raise ValueError("summary['overall'] must be a mapping")

    labels: list[str] = []
    groups: list[Mapping[str, Any]] = []
    scenario_order = summary.get("scenarios")
    keys = (
        [s for s in scenario_order if s in per_scenario]
        if isinstance(scenario_order, list) and scenario_order
        else list(per_scenario.keys())
    )
    for sc in keys:
        entry = per_scenario[sc]
        if not isinstance(entry, Mapping):
            raise ValueError(f"summary['per_scenario'][{sc!r}] must be a mapping")
        labels.append(
            _format_scenario_label(
                sc,
                non_discriminating=bool(entry.get("non_discriminating")),
            )
        )
        groups.append(entry)

    labels.append("OVERALL")
    groups.append(overall)
    return labels, groups


def _plot_grouped_metric(
    *,
    labels: list[str],
    groups: list[Mapping[str, Any]],
    metric_key: str,
    scale: float,
    y_label: str,
    title: str,
    subtitle: str,
    value_fmt: str,
    y_max_fixed: float | None,
    y_ticks: list[float] | None,
    target_path: Path,
) -> Path:
    n_groups = len(labels)
    n_arms = len(_ARM_STYLES)
    x = np.arange(n_groups, dtype=np.float64)
    width = 0.80 / n_arms

    fig_w = max(8.5, 1.9 * n_groups + 2.0)
    fig, ax = plt.subplots(figsize=(fig_w, 5.2))
    try:
        max_val = 0.0
        for arm_idx, (arm_key, arm_label, color) in enumerate(_ARM_STYLES):
            vals: list[float] = []
            for grp in groups:
                arm_data = grp.get(arm_key)
                if not isinstance(arm_data, Mapping) or metric_key not in arm_data:
                    raise ValueError(f"Missing {arm_key}.{metric_key} in ablation summary")
                raw_val = arm_data[metric_key]
                if isinstance(raw_val, (bool, np.bool_)) or not isinstance(raw_val, numbers.Real):
                    raise ValueError(
                        f"Metric {arm_key}.{metric_key} must be a finite number, got {type(raw_val).__name__}"
                    )
                v = float(raw_val) * scale
                if not math.isfinite(v):
                    raise ValueError(f"Metric {arm_key}.{metric_key} must be finite, got {v!r}")
                vals.append(v)
                if v > max_val:
                    max_val = v

            offsets = x + (arm_idx - (n_arms - 1) / 2.0) * width
            bars = ax.bar(
                offsets,
                vals,
                width=width * 0.92,
                label=arm_label,
                color=color,
                edgecolor="#1F2937",
                linewidth=0.6,
                zorder=3,
            )
            for bar, v in zip(bars, vals):
                ax.annotate(
                    value_fmt.format(v),
                    xy=(bar.get_x() + bar.get_width() / 2.0, bar.get_height()),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha="center",
                    va="bottom",
                    fontsize=8,
                    color="#111827",
                )

        ax.set_xticks(x)
        ax.set_xticklabels(labels, fontsize=9)
        ax.set_ylabel(y_label, fontsize=10, fontweight="bold")
        if y_max_fixed is not None:
            ax.set_ylim(0.0, y_max_fixed)
        else:
            ax.set_ylim(0.0, max(1.0, max_val * 1.25))
        if y_ticks is not None:
            ax.set_yticks(y_ticks)

        ax.grid(axis="y", linestyle="--", alpha=0.28, zorder=0)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.26),
            ncol=2,
            frameon=False,
            fontsize=8.5,
        )
        fig.suptitle(title, fontsize=12, fontweight="bold", y=0.98)
        ax.set_title(subtitle, fontsize=8.5, color="#4B5563", pad=8)
        fig.tight_layout(rect=(0.0, 0.08, 1.0, 0.93))
        return _atomic_save_png(fig, target_path)
    finally:
        plt.close(fig)


def generate_ablation_plots(
    summary: Mapping[str, Any],
    plot_dir: str | Path,
    *,
    root_dir: str | Path | None = None,
) -> dict[str, str]:
    """Generate publication-quality 4-arm ablation PNG figures atomically with ``0o600`` mode."""
    resolved_dir = _validate_dir_path(
        plot_dir,
        create=True,
        root_dir=root_dir,
        label="plot_dir",
    )
    labels, groups = _extract_groups(summary)
    scope = str(summary.get("benchmark_scope", "Phase 3 4-arm controlled ablation"))

    success_path = _plot_grouped_metric(
        labels=labels,
        groups=groups,
        metric_key="success_rate",
        scale=100.0,
        y_label="Task Success Rate (%)",
        title="Phase 3 Controlled 4-Arm Ablation: Success Rate by Scenario",
        subtitle=scope,
        value_fmt="{:.0f}%",
        y_max_fixed=116.0,
        y_ticks=[0.0, 20.0, 40.0, 60.0, 80.0, 100.0],
        target_path=resolved_dir / "ablation_success_rate.png",
    )
    steps_path = _plot_grouped_metric(
        labels=labels,
        groups=groups,
        metric_key="avg_steps",
        scale=1.0,
        y_label="Average Skill Steps per Episode",
        title="Phase 3 Controlled 4-Arm Ablation: Efficiency (Steps) by Scenario",
        subtitle=scope,
        value_fmt="{:.1f}",
        y_max_fixed=None,
        y_ticks=None,
        target_path=resolved_dir / "ablation_steps_by_scenario.png",
    )
    return {
        "success_rate_png": str(success_path),
        "steps_by_scenario_png": str(steps_path),
    }
