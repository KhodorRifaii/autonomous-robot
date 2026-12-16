"""End-to-end Phase 1 headless CLI runner for System-2 + SafetyGate + System-1."""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import platform
import stat
import sys
from collections.abc import Sequence
from pathlib import Path

from robot_mem.planner.providers import (
    SUPPORTED_PROVIDERS,
    ProviderError,
    check_provider_readiness,
    create_provider,
)
from robot_mem.planner.system2 import EpisodeTrace, System2Planner, run_episode

_MACOS_ALLOWED_SYSTEM_SYMLINKS: frozenset[Path] = frozenset(
    {Path("/tmp"), Path("/var"), Path("/etc")}
)


def prepare_output_dir(raw_output_dir: str | Path) -> Path:
    """Validate, create, and canonicalize ``--output-dir`` while rejecting unsafe symlinks."""
    if isinstance(raw_output_dir, bool) or not isinstance(raw_output_dir, (str, Path)):
        raise ValueError("output_dir must be a string or Path")
    raw = str(raw_output_dir).strip()
    if not raw or "\x00" in raw:
        raise ValueError("output_dir must be a non-empty path without null bytes")

    path = Path(raw)
    if ".." in path.parts:
        raise ValueError("output_dir must not contain parent-directory traversal ('..')")

    abs_unnormalized = path if path.is_absolute() else (Path.cwd() / path)
    is_darwin = platform.system() == "Darwin"

    # Walk every existing prefix from root to target and reject user-controlled symlinks.
    current = Path(abs_unnormalized.anchor) if abs_unnormalized.anchor else Path("/")
    for part in abs_unnormalized.parts[1:] if abs_unnormalized.anchor else abs_unnormalized.parts:
        current = current / part
        if current.is_symlink():
            if is_darwin and current in _MACOS_ALLOWED_SYSTEM_SYMLINKS:
                continue
            raise ValueError(f"Refusing symlinked output directory component: {current}")
        if current.exists() and not current.is_dir():
            raise ValueError(f"Output directory path component is not a directory: {current}")

    abs_unnormalized.mkdir(parents=True, exist_ok=True)
    if abs_unnormalized.is_symlink():
        raise ValueError(f"Refusing symlinked output directory: {abs_unnormalized}")

    resolved_root = abs_unnormalized.resolve()
    if not resolved_root.is_dir():
        raise ValueError(f"Resolved output_dir is not a directory: {resolved_root}")
    if resolved_root in {Path("/tmp"), Path("/private/tmp")}:
        raise ValueError(
            "Refusing bare /tmp as output_dir; specify a dedicated subdirectory such as /tmp/robot_phase1"
        )
    return resolved_root


def _validate_child_output_path(output_root: Path, filename: str) -> Path:
    if (
        not filename
        or "\x00" in filename
        or "/" in filename
        or "\\" in filename
        or filename.startswith("-")
        or filename in (".", "..")
    ):
        raise ValueError(f"Unsafe output filename: {filename!r}")
    candidate = output_root / filename
    if candidate.is_symlink():
        raise ValueError(f"Refusing to overwrite symlinked output file: {candidate}")
    if candidate.exists():
        if candidate.is_dir():
            raise ValueError(f"Output file path is an existing directory: {candidate}")
        st = os.lstat(candidate)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
            raise ValueError(
                f"Refusing non-regular or hard-linked output file (nlink={st.st_nlink}): {candidate}"
            )
    resolved = candidate.resolve()
    try:
        resolved.relative_to(output_root)
    except ValueError as exc:
        raise ValueError(f"Output path '{resolved}' escapes output_root '{output_root}'") from exc
    if resolved == output_root:
        raise ValueError("Output file path cannot equal output_root")
    return resolved


def _init_empty_jsonl(jsonl_path: Path) -> None:
    if jsonl_path.is_symlink():
        raise ValueError(f"Refusing to overwrite symlinked JSONL file: {jsonl_path}")
    flags = os.O_WRONLY | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(jsonl_path), flags, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
            raise ValueError(
                f"Refusing non-regular or hard-linked JSONL file (nlink={st.st_nlink}): {jsonl_path}"
            )
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        os.ftruncate(fd, 0)
    finally:
        os.close(fd)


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


def _positive_float(value: str) -> float:
    try:
        parsed = float(value)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected float, got {value!r}") from exc
    if not math.isfinite(parsed) or parsed <= 0.0:
        raise argparse.ArgumentTypeError(f"Value must be a positive finite float, got {value!r}")
    return parsed


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="python -m robot_mem.cli",
        description="Run headless Phase 1 pick-and-place episodes with System2Planner + SafetyGate.",
    )
    parser.add_argument(
        "--provider",
        choices=SUPPORTED_PROVIDERS,
        default="mock",
        help="System-2 planner provider backend (default: mock).",
    )
    parser.add_argument(
        "--model",
        default=None,
        help="Optional model ID override for the primary provider.",
    )
    parser.add_argument(
        "--fallback-provider",
        choices=SUPPORTED_PROVIDERS,
        default=None,
        help="Optional secondary fallback provider if primary fails.",
    )
    parser.add_argument(
        "--fallback-model",
        default=None,
        help="Optional model ID override for --fallback-provider.",
    )
    parser.add_argument(
        "--seeds",
        type=_positive_int,
        default=10,
        help="Number of sequential seeds 0..N-1 to execute (default: 10).",
    )
    parser.add_argument(
        "--max-steps",
        type=_positive_int,
        default=12,
        help="Maximum System-2 skill steps per episode (default: 12).",
    )
    parser.add_argument(
        "--output-dir",
        default="/tmp/robot_phase1",
        help="Directory for JSONL traces and MP4 rollout (default: /tmp/robot_phase1).",
    )
    parser.add_argument(
        "--record-seed",
        type=int,
        default=0,
        help="Seed in 0..N-1 to record as MP4 (-1 to disable recording; default: 0).",
    )
    parser.add_argument(
        "--send-image",
        action="store_true",
        help="Render agentview RGB camera frames and pass them to multimodal VLM providers.",
    )
    parser.add_argument(
        "--timeout",
        type=_positive_float,
        default=15.0,
        help="Per-request timeout in seconds for LLM/VLM API calls (default: 15.0).",
    )
    parser.add_argument(
        "--max-retries",
        type=_non_negative_int,
        default=2,
        help="Bounded transient retries per API request (default: 2).",
    )
    return parser


def _format_summary_table(
    traces: list[EpisodeTrace],
    *,
    requested_provider: str,
    jsonl_path: Path,
    mp4_path: Path | None,
) -> str:
    n = len(traces)
    successes = sum(1 for t in traces if t.task_success)
    rate_pct = (100.0 * successes / n) if n > 0 else 0.0
    total_safety_violations = sum(t.safety_violations for t in traces)
    avg_steps = (sum(t.steps_executed for t in traces) / n) if n > 0 else 0.0

    all_latencies = [
        float(step.provider_meta.get("latency_ms", 0.0) or 0.0)
        for t in traces
        for step in t.steps
        if step.provider_meta
    ]
    avg_latency_ms = (sum(all_latencies) / len(all_latencies)) if all_latencies else 0.0

    providers_seen: list[str] = []
    for t in traces:
        for tag in t.providers_used:
            if tag not in providers_seen:
                providers_seen.append(tag)
    provider_used = ", ".join(providers_seen) if providers_seen else requested_provider

    rows = [
        ("success_rate", f"{successes}/{n} ({rate_pct:.1f}%)"),
        ("safety_violations", str(total_safety_violations)),
        ("avg_steps", f"{avg_steps:.2f}"),
        ("avg_planner_latency_ms", f"{avg_latency_ms:.2f}"),
        ("provider_used", provider_used),
        ("mp4_path", str(mp4_path) if mp4_path is not None else "none"),
        ("jsonl_path", str(jsonl_path)),
    ]
    key_w = max(len(k) for k, _ in rows)
    val_w = max(len(v) for _, v in rows)
    sep = f"+-{'-' * key_w}-+-{'-' * val_w}-+"
    lines = [
        sep,
        f"| {'Metric'.ljust(key_w)} | {'Value'.ljust(val_w)} |",
        sep,
    ]
    for k, v in rows:
        lines.append(f"| {k.ljust(key_w)} | {v.ljust(val_w)} |")
    lines.append(sep)
    return "\n".join(lines)


async def _run_batch(args: argparse.Namespace, output_root: Path) -> tuple[list[EpisodeTrace], Path, Path | None]:
    # Lazy import SimAdapter after CLI validation & credential preflight succeed.
    from robot_mem.sim import SimAdapter

    provider = create_provider(
        args.provider,
        model=args.model,
        fallback_provider=args.fallback_provider,
        fallback_model=args.fallback_model,
        timeout_s=args.timeout,
        max_retries=args.max_retries,
    )
    planner = System2Planner(provider=provider)

    jsonl_path = _validate_child_output_path(output_root, "episodes.jsonl")
    _init_empty_jsonl(jsonl_path)

    recorded_mp4_path: Path | None = None
    traces: list[EpisodeTrace] = []

    for seed in range(args.seeds):
        mp4_for_seed: Path | None = None
        if args.record_seed == seed:
            mp4_for_seed = _validate_child_output_path(output_root, f"seed_{seed}.mp4")
            recorded_mp4_path = mp4_for_seed

        adapter = SimAdapter(viewer=False, camera_height=240, camera_width=320)
        trace = await run_episode(
            adapter,
            planner,
            seed=seed,
            max_steps=args.max_steps,
            record_mp4_path=mp4_for_seed,
            record_root_dir=output_root,
            jsonl_path=jsonl_path,
            jsonl_root_dir=output_root,
            send_image=args.send_image,
            close_adapter=True,
        )
        traces.append(trace)

    return traces, jsonl_path, recorded_mp4_path


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.record_seed >= args.seeds or args.record_seed < -1:
        print(
            f"Error: --record-seed must be -1 (disabled) or in [0, {args.seeds - 1}], "
            f"got {args.record_seed}.",
            file=sys.stderr,
        )
        return 2

    readiness_err = check_provider_readiness(args.provider)
    if readiness_err is not None:
        print(f"Error: {readiness_err}", file=sys.stderr)
        return 2
    if args.fallback_provider is not None:
        fb_err = check_provider_readiness(args.fallback_provider)
        if fb_err is not None:
            print(f"Error (fallback provider): {fb_err}", file=sys.stderr)
            return 2

    try:
        output_root = prepare_output_dir(args.output_dir)
    except ValueError as exc:
        print(f"Error: invalid --output-dir: {exc}", file=sys.stderr)
        return 2

    try:
        traces, jsonl_path, mp4_path = asyncio.run(_run_batch(args, output_root))
    except ProviderError as exc:
        print(f"Error: planner provider failed: {exc}", file=sys.stderr)
        return 1
    except ValueError as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 2

    print(
        _format_summary_table(
            traces,
            requested_provider=args.provider,
            jsonl_path=jsonl_path,
            mp4_path=mp4_path,
        )
    )
    if any(t.error is not None for t in traces):
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
