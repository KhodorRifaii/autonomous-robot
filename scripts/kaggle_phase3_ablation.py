#!/usr/bin/env python3
"""Reproducible Kaggle T4 x2 script for Phase 3 M4 residual RL + M5 4-arm ablation.

Sets ``MUJOCO_GL=egl`` on Linux BEFORE importing ``robot_mem.sim`` / ``mujoco``,
calls ``configure_mujoco_gl()`` for macOS CGL <-> Linux EGL parity, trains a
bounded residual RL policy over ``ResidualSkillEnv`` with disjoint training seeds,
runs the full 4-arm controlled ablation, renders headless ``Agg`` publication
plots, and prints every generated artifact path.
"""

from __future__ import annotations

import os
import sys

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

import argparse
import asyncio
from collections.abc import Sequence
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from robot_mem.sim import configure_mujoco_gl  # noqa: E402

configure_mujoco_gl()

from robot_mem.contracts import ScenarioName  # noqa: E402
from robot_mem.eval.ablation import (  # noqa: E402
    PHASE3_DEFAULT_SCENARIOS,
    format_phase3_table,
    run_phase3_ablation,
)
from robot_mem.planner.providers import (  # noqa: E402
    SUPPORTED_PROVIDERS,
    ProviderError,
    check_provider_readiness,
)

_ALL_SCENARIOS: frozenset[str] = frozenset({"clean", *PHASE3_DEFAULT_SCENARIOS})


def _positive_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer, got {value!r}") from exc
    if parsed < 1:
        raise argparse.ArgumentTypeError(f"Value must be >= 1, got {parsed}")
    return parsed


def _non_negative_int(value: str) -> int:
    try:
        parsed = int(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer, got {value!r}") from exc
    if parsed < 0:
        raise argparse.ArgumentTypeError(f"Value must be >= 0, got {parsed}")
    return parsed


def _default_output_dir() -> str:
    kaggle_working = Path("/kaggle/working")
    if sys.platform.startswith("linux") and kaggle_working.is_dir():
        return str(kaggle_working / "phase3_ablation")
    return str(_REPO_ROOT / "phase3_ablation_out")


def _parse_scenarios(raw: str | None) -> list[ScenarioName]:
    if not raw:
        return list(PHASE3_DEFAULT_SCENARIOS)
    items = [s.strip() for s in raw.split(",") if s.strip()]
    if not items:
        raise ValueError("--scenarios must list at least one scenario")
    out: list[ScenarioName] = []
    for item in items:
        if item not in _ALL_SCENARIOS:
            raise ValueError(
                f"Unknown scenario {item!r}. Choose from: {', '.join(sorted(_ALL_SCENARIOS))}"
            )
        if item not in out:
            out.append(item)  # type: ignore[arg-type]
    return out


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="kaggle_phase3_ablation.py",
        description=(
            "Train M4 bounded residual RL policy on Kaggle T4 (or local CPU) and run "
            "the full M5 4-arm controlled ablation + headless publication plots."
        ),
    )
    parser.add_argument(
        "--output-dir",
        default=_default_output_dir(),
        help="Dedicated output directory for policy bundle, traces, JSON, CSV, and PNGs.",
    )
    parser.add_argument(
        "--scenarios",
        default=None,
        help=(
            "Comma-separated scenarios "
            "(default: blocking_obstacle,slippery_grasp,mid_reach_nudge,swapped_layout)."
        ),
    )
    parser.add_argument(
        "--trials",
        type=_positive_int,
        default=5,
        help="Held-out evaluation trials per scenario (seeds 0..T-1; default: 5).",
    )
    parser.add_argument(
        "--max-steps",
        type=_positive_int,
        default=8,
        help="Maximum System-2 skill steps per episode (default: 8).",
    )
    parser.add_argument(
        "--rl-algo",
        choices=("ppo", "sac"),
        default="ppo",
        help="Stable-Baselines3 residual RL algorithm (default: ppo).",
    )
    parser.add_argument(
        "--train-timesteps",
        type=_positive_int,
        default=2048,
        help="Residual RL training timesteps budget (default: 2048 for Kaggle T4).",
    )
    parser.add_argument(
        "--train-seed-start",
        type=_non_negative_int,
        default=1000,
        help="Disjoint starting training seed (must be >= --trials; default: 1000).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="PyTorch device for SB3 training & inference (default: auto).",
    )
    parser.add_argument(
        "--provider",
        choices=SUPPORTED_PROVIDERS,
        default="mock",
        help="System-2 base planner provider (default: mock).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model ID override for --provider.",
    )
    parser.add_argument(
        "--send-image",
        action="store_true",
        help="Render agentview RGB frames for multimodal VLM providers.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    configure_mujoco_gl()
    parser = build_parser()
    args = parser.parse_args(argv)

    readiness_err = check_provider_readiness(args.provider)
    if readiness_err is not None:
        print(f"Error: {readiness_err}", file=sys.stderr)
        return 2

    try:
        scenarios = _parse_scenarios(args.scenarios)
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    if args.train_seed_start < args.trials:
        print(
            f"Error: --train-seed-start ({args.train_seed_start}) must be >= --trials ({args.trials}) "
            "to keep training and held-out evaluation seeds strictly disjoint.",
            file=sys.stderr,
        )
        return 2

    output_dir = Path(args.output_dir)

    try:
        summary = asyncio.run(
            run_phase3_ablation(
                output_dir=output_dir,
                scenarios=scenarios,
                trials=args.trials,
                max_steps=args.max_steps,
                provider_name=args.provider,
                model=args.model,
                send_image=args.send_image,
                rl_algorithm=args.rl_algo,
                train_timesteps=args.train_timesteps,
                rl_device=args.device,
                train_seed_start=args.train_seed_start,
                plot_dir=output_dir,
                allow_seed_overlap=False,
                generate_plots=True,
            )
        )
    except ProviderError as exc:
        print(f"Error: planner provider failed: {exc}", file=sys.stderr)
        return 1
    except (ValueError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    tb = summary.get("training_budget") or {}
    policy_dir_str = tb.get("policy_dir")
    print(format_phase3_table(summary))
    print("\n=== Phase 3 Kaggle Artifacts ===")
    print(f"policy_dir           : {policy_dir_str}")
    if policy_dir_str:
        print(f"policy_model_zip     : {Path(policy_dir_str) / 'model.zip'}")
        print(f"policy_manifest_json : {Path(policy_dir_str) / 'manifest.json'}")
    print(f"train_wall_time_s    : {tb.get('train_wall_time_s')}")
    print(f"summary_json         : {summary['summary_json']}")
    print(f"metrics_csv          : {summary['metrics_csv']}")
    plots = summary.get("plots") or {}
    print(f"plot_success_rate    : {plots.get('success_rate_png')}")
    print(f"plot_steps           : {plots.get('steps_by_scenario_png')}")
    return 1 if summary.get("any_error") else 0


if __name__ == "__main__":
    raise SystemExit(main())
