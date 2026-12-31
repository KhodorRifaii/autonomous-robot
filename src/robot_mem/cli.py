"""End-to-end Phase 1 & Phase 2 headless CLI runner and side-by-side MP4 composer."""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import shutil
import stat
import sys
import tempfile
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import imageio
import numpy as np
from PIL import Image, ImageDraw

from robot_mem.contracts import ScenarioName
from robot_mem.planner.providers import (
    SUPPORTED_PROVIDERS,
    ProviderError,
    check_provider_readiness,
    create_provider,
)
from robot_mem.planner.system2 import EpisodeTrace, System2Planner, run_episode
from robot_mem.memory import (
    EpisodicMemoryStore,
    FailureDiagnostician,
    MemoryRetriever,
    validate_db_path,
)

_MACOS_ALLOWED_SYSTEM_SYMLINKS: frozenset[Path] = frozenset(
    {Path("/tmp"), Path("/var"), Path("/etc")}
)
_BARE_TMP_DIRS: frozenset[Path] = frozenset({Path("/tmp"), Path("/private/tmp")})

PHASE2_DEFAULT_SCENARIOS: tuple[ScenarioName, ...] = (
    "blocking_obstacle",
    "mid_reach_nudge",
    "slippery_grasp",
    "swapped_layout",
)
_ALL_SCENARIOS: frozenset[str] = frozenset(
    {"clean", "multi_object_clutter", *PHASE2_DEFAULT_SCENARIOS}
)


def _check_parent_chain_no_unsafe_symlinks(parent: Path) -> None:
    """Reject symlinked parent components except macOS /tmp, /var, /etc as non-final ancestors."""
    abs_parent = parent if parent.is_absolute() else (Path.cwd() / parent)
    is_darwin = platform.system() == "Darwin"
    current = Path(abs_parent.anchor) if abs_parent.anchor else Path("/")
    parts = abs_parent.parts[1:] if abs_parent.anchor else abs_parent.parts
    for part in parts:
        current = current / part
        if current.is_symlink():
            if is_darwin and current in _MACOS_ALLOWED_SYSTEM_SYMLINKS and current != abs_parent:
                continue
            raise ValueError(f"Refusing symlinked parent directory component: {current}")
        if current.exists() and not current.is_dir():
            raise ValueError(f"Parent path component is not a directory: {current}")


def _check_target_not_symlink_or_hardlink(target: Path) -> None:
    if target.is_symlink():
        raise ValueError(f"Refusing symlinked output file: {target}")
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Refusing symlinked output file: {target}")
    if stat.S_ISDIR(st.st_mode):
        raise ValueError(f"Output file path is an existing directory: {target}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Refusing non-regular output file: {target}")
    if st.st_nlink > 1:
        raise ValueError(f"Refusing hard-linked output file (nlink={st.st_nlink}): {target}")


def _check_input_regular_unlinked_file(target: Path) -> None:
    if target.is_symlink():
        raise ValueError(f"Refusing symlinked input MP4 file: {target}")
    try:
        st = os.lstat(target)
    except FileNotFoundError as exc:
        raise FileNotFoundError(f"Input MP4 not found: {target}") from exc
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Refusing symlinked input MP4 file: {target}")
    if stat.S_ISDIR(st.st_mode):
        raise ValueError(f"Input MP4 path is a directory: {target}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Refusing non-regular input MP4 file: {target}")
    if st.st_nlink > 1:
        raise ValueError(f"Refusing hard-linked input MP4 file (nlink={st.st_nlink}): {target}")


def _validate_root_dir(raw_dir: str | Path, *, create: bool) -> Path:
    """Validate and canonicalize a root directory while rejecting unsafe symlinks."""
    if isinstance(raw_dir, bool) or not isinstance(raw_dir, (str, Path)):
        raise ValueError("output_dir must be a string or Path")
    raw = str(raw_dir).strip()
    if not raw or "\x00" in raw:
        raise ValueError("output_dir must be a non-empty path without null bytes")

    path = Path(raw)
    if ".." in path.parts:
        raise ValueError("output_dir must not contain parent-directory traversal ('..')")
    if raw.startswith("-") or not path.name or path.name.startswith("-"):
        raise ValueError("output_dir must not start with '-' or have a leaf name starting with '-'")

    abs_unnormalized = path if path.is_absolute() else (Path.cwd() / path)
    is_darwin = platform.system() == "Darwin"

    # Walk every existing prefix from root to target and reject user-controlled symlinks.
    current = Path(abs_unnormalized.anchor) if abs_unnormalized.anchor else Path("/")
    for part in abs_unnormalized.parts[1:] if abs_unnormalized.anchor else abs_unnormalized.parts:
        current = current / part
        if current.is_symlink():
            if is_darwin and current in _MACOS_ALLOWED_SYSTEM_SYMLINKS and current != abs_unnormalized:
                continue
            raise ValueError(f"Refusing symlinked output directory component: {current}")
        if current.exists() and not current.is_dir():
            raise ValueError(f"Output directory path component is not a directory: {current}")

    if create:
        abs_unnormalized.mkdir(parents=True, exist_ok=True)
    if abs_unnormalized.is_symlink():
        raise ValueError(f"Refusing symlinked output directory: {abs_unnormalized}")

    resolved_root = abs_unnormalized.resolve()
    if create and not resolved_root.is_dir():
        raise ValueError(f"Resolved output_dir is not a directory: {resolved_root}")
    if not create and resolved_root.exists() and not resolved_root.is_dir():
        raise ValueError(f"Resolved root_dir is not a directory: {resolved_root}")
    if resolved_root in _BARE_TMP_DIRS:
        raise ValueError(
            "Refusing bare /tmp as output_dir; specify a dedicated subdirectory such as /tmp/robot_phase1"
        )
    return resolved_root


def prepare_output_dir(raw_output_dir: str | Path) -> Path:
    """Validate, create, and canonicalize ``--output-dir`` while rejecting unsafe symlinks."""
    return _validate_root_dir(raw_output_dir, create=True)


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
    _check_target_not_symlink_or_hardlink(candidate)
    resolved = candidate.resolve()
    try:
        resolved.relative_to(output_root)
    except ValueError as exc:
        raise ValueError(f"Output path '{resolved}' escapes output_root '{output_root}'") from exc
    if resolved == output_root:
        raise ValueError("Output file path cannot equal output_root")
    return resolved


def _init_empty_file_0600(file_path: Path) -> None:
    _check_target_not_symlink_or_hardlink(file_path)
    flags = os.O_WRONLY | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(file_path), flags, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
            raise ValueError(
                f"Refusing non-regular or hard-linked output file (nlink={st.st_nlink}): {file_path}"
            )
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        os.ftruncate(fd, 0)
    finally:
        os.close(fd)


def _write_json_file_0600(file_path: Path, data: dict[str, Any]) -> None:
    _check_target_not_symlink_or_hardlink(file_path)
    payload = json.dumps(data, indent=2, allow_nan=False) + "\n"
    flags = os.O_WRONLY | os.O_CREAT
    if hasattr(os, "O_NOFOLLOW"):
        flags |= os.O_NOFOLLOW
    fd = os.open(str(file_path), flags, 0o600)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
            raise ValueError(
                f"Refusing non-regular or hard-linked JSON file (nlink={st.st_nlink}): {file_path}"
            )
        if hasattr(os, "fchmod"):
            os.fchmod(fd, 0o600)
        os.ftruncate(fd, 0)
        fh = os.fdopen(fd, "w", encoding="utf-8")
    except BaseException:
        os.close(fd)
        raise
    with fh:
        fh.write(payload)
        fh.flush()


def _validate_mp4_output_path(output_mp4: str | Path, root_dir: str | Path | None) -> Path:
    if isinstance(output_mp4, bool) or not isinstance(output_mp4, (str, Path)):
        raise ValueError("output_mp4 must be a string or pathlib.Path")
    raw = str(output_mp4).strip()
    if not raw or "\x00" in raw:
        raise ValueError("output_mp4 must be a non-empty path without null bytes")
    path = Path(raw)
    if ".." in path.parts:
        raise ValueError("output_mp4 must not contain parent-directory traversal ('..')")
    if not path.name or path.name.startswith("-"):
        raise ValueError("output_mp4 filename must not be empty or start with '-'")
    if path.suffix.lower() != ".mp4":
        raise ValueError(f"output_mp4 must end with '.mp4', got {path.suffix!r}")

    if root_dir is not None:
        resolved_root = prepare_output_dir(root_dir)
        cand_unres = path if path.is_absolute() else (resolved_root / path)
        _check_parent_chain_no_unsafe_symlinks(cand_unres.parent)
        _check_target_not_symlink_or_hardlink(cand_unres)
        cand = cand_unres.resolve()
        try:
            cand.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError(
                f"output_mp4 '{cand}' escapes allowed root_dir '{resolved_root}'"
            ) from exc
        if cand == resolved_root or cand.parent in _BARE_TMP_DIRS:
            raise ValueError("output_mp4 must point to a file inside a dedicated subdirectory")
        _check_target_not_symlink_or_hardlink(cand)
        return cand

    abs_unres = path if path.is_absolute() else (Path.cwd() / path)
    if abs_unres.parent in _BARE_TMP_DIRS:
        raise ValueError("Refusing bare /tmp as MP4 output directory; use a dedicated subdirectory")
    _check_parent_chain_no_unsafe_symlinks(abs_unres.parent)
    if abs_unres.parent.resolve() in _BARE_TMP_DIRS:
        raise ValueError("Refusing bare /tmp as MP4 output directory; use a dedicated subdirectory")
    _check_target_not_symlink_or_hardlink(abs_unres)
    return abs_unres.resolve()


def _validate_mp4_input_path(input_mp4: str | Path, root_dir: str | Path | None) -> Path:
    if isinstance(input_mp4, bool) or not isinstance(input_mp4, (str, Path)):
        raise ValueError("input_mp4 must be a string or pathlib.Path")
    raw = str(input_mp4).strip()
    if not raw or "\x00" in raw:
        raise ValueError("input_mp4 must be a non-empty path without null bytes")
    path = Path(raw)
    if ".." in path.parts:
        raise ValueError("input_mp4 must not contain parent-directory traversal ('..')")
    if not path.name or path.name.startswith("-"):
        raise ValueError("input_mp4 filename must not be empty or start with '-'")
    if path.suffix.lower() != ".mp4":
        raise ValueError(f"input_mp4 must end with '.mp4', got {path.suffix!r}")

    if root_dir is not None:
        resolved_root = _validate_root_dir(root_dir, create=False)
        cand_unres = path if path.is_absolute() else (resolved_root / path)
        if cand_unres.parent in _BARE_TMP_DIRS:
            raise ValueError("Refusing bare /tmp as MP4 input directory; use a dedicated subdirectory")
        _check_parent_chain_no_unsafe_symlinks(cand_unres.parent)
        _check_input_regular_unlinked_file(cand_unres)
        cand = cand_unres.resolve()
        try:
            cand.relative_to(resolved_root)
        except ValueError as exc:
            raise ValueError(
                f"input_mp4 '{cand}' escapes allowed root_dir '{resolved_root}'"
            ) from exc
        if cand == resolved_root or cand.parent in _BARE_TMP_DIRS:
            raise ValueError("input_mp4 must point to a file inside a dedicated subdirectory")
        _check_input_regular_unlinked_file(cand)
        return cand

    abs_unres = path if path.is_absolute() else (Path.cwd() / path)
    if abs_unres.parent in _BARE_TMP_DIRS:
        raise ValueError("Refusing bare /tmp as MP4 input directory; use a dedicated subdirectory")
    _check_parent_chain_no_unsafe_symlinks(abs_unres.parent)
    if abs_unres.parent.resolve() in _BARE_TMP_DIRS:
        raise ValueError("Refusing bare /tmp as MP4 input directory; use a dedicated subdirectory")
    _check_input_regular_unlinked_file(abs_unres)
    cand = abs_unres.resolve()
    _check_input_regular_unlinked_file(cand)
    return cand


def _read_mp4_frames(
    mp4_path: str | Path, *, max_frames: int, root_dir: str | Path | None = None
) -> list[np.ndarray]:
    validated = _validate_mp4_input_path(mp4_path, root_dir)
    reader = imageio.get_reader(str(validated))
    frames: list[np.ndarray] = []
    try:
        for frame in reader:
            arr = np.asarray(frame)
            if arr.ndim == 2:
                arr = np.stack([arr, arr, arr], axis=-1)
            elif arr.ndim == 3 and arr.shape[2] == 4:
                arr = arr[:, :, :3]
            if arr.ndim != 3 or arr.shape[2] != 3:
                raise ValueError(f"Unexpected video frame shape {arr.shape} in {validated}")
            frames.append(np.ascontiguousarray(arr, dtype=np.uint8))
            if len(frames) >= max_frames:
                break
    finally:
        reader.close()
    if not frames:
        raise ValueError(f"Input MP4 contains 0 frames: {validated}")
    return frames


def compose_side_by_side_mp4(
    left_mp4: str | Path,
    right_mp4: str | Path,
    output_mp4: str | Path,
    *,
    left_label: str = "Trial 1: Failure -> Recovery",
    right_label: str = "Trial 2: Memory First-Try",
    root_dir: str | Path | None = None,
    fps: int = 20,
    max_frames: int = 600,
) -> Path:
    """Compose two rollout MP4s side-by-side with labeled dark header & atomic commit."""
    if isinstance(fps, bool) or not isinstance(fps, int) or fps <= 0:
        raise ValueError("fps must be a positive integer")
    if isinstance(max_frames, bool) or not isinstance(max_frames, int) or max_frames < 1:
        raise ValueError("max_frames must be an integer >= 1")

    resolved_left = _validate_mp4_input_path(left_mp4, root_dir)
    resolved_right = _validate_mp4_input_path(right_mp4, root_dir)
    resolved_out = _validate_mp4_output_path(output_mp4, root_dir)
    left_frames = _read_mp4_frames(resolved_left, max_frames=max_frames, root_dir=root_dir)
    right_frames = _read_mp4_frames(resolved_right, max_frames=max_frames, root_dir=root_dir)

    h1, w1 = left_frames[0].shape[:2]
    h2, w2 = right_frames[0].shape[:2]
    panel_h = max(h1, h2)
    if panel_h % 2 != 0:
        panel_h += 1
    panel_w = max(w1, w2)
    if panel_w % 2 != 0:
        panel_w += 1

    header_h = 28
    divider_w = 4
    total_w = panel_w * 2 + divider_w
    total_h = header_h + panel_h

    # Pre-render static 28px dark header bar once
    header_img = Image.new("RGB", (total_w, header_h), color=(24, 26, 32))
    draw = ImageDraw.Draw(header_img)
    draw.rectangle([(panel_w, 0), (panel_w + divider_w - 1, header_h - 1)], fill=(59, 130, 246))
    safe_left = left_label.encode("utf-8", errors="replace").decode("utf-8")[:46]
    safe_right = right_label.encode("utf-8", errors="replace").decode("utf-8")[:46]
    draw.text((8, 8), safe_left, fill=(248, 250, 252))
    draw.text((panel_w + divider_w + 8, 8), safe_right, fill=(134, 239, 172))
    header_arr = np.asarray(header_img, dtype=np.uint8)
    divider_col = np.full((panel_h, divider_w, 3), (59, 130, 246), dtype=np.uint8)

    def _fit_panel(frame: np.ndarray) -> np.ndarray:
        if frame.shape[0] == panel_h and frame.shape[1] == panel_w:
            return frame
        resized = Image.fromarray(frame, mode="RGB").resize(
            (panel_w, panel_h), resample=Image.Resampling.BILINEAR
        )
        return np.asarray(resized, dtype=np.uint8)

    total_frames = min(max(len(left_frames), len(right_frames)), max_frames)

    _check_parent_chain_no_unsafe_symlinks(resolved_out.parent)
    resolved_out.parent.mkdir(parents=True, exist_ok=True)
    _check_parent_chain_no_unsafe_symlinks(resolved_out.parent)
    _check_target_not_symlink_or_hardlink(resolved_out)

    staging_dir = Path(tempfile.mkdtemp(prefix=".sbs_stage_", dir=str(resolved_out.parent)))
    tmp_path: Path | None = None
    writer: Any | None = None
    try:
        os.chmod(staging_dir, 0o700)
        fd, raw_tmp = tempfile.mkstemp(prefix="side_by_side_", suffix=".mp4", dir=str(staging_dir))
        try:
            os.fchmod(fd, 0o600)
        finally:
            os.close(fd)
        tmp_path = Path(raw_tmp)

        writer = imageio.get_writer(
            str(tmp_path),
            fps=fps,
            codec="libx264",
            format="FFMPEG",
            macro_block_size=1,
        )
        for idx in range(total_frames):
            lf = _fit_panel(left_frames[min(idx, len(left_frames) - 1)])
            rf = _fit_panel(right_frames[min(idx, len(right_frames) - 1)])
            body = np.concatenate([lf, divider_col, rf], axis=1)
            canvas = np.concatenate([header_arr, body], axis=0)
            assert canvas.shape == (total_h, total_w, 3)
            writer.append_data(np.ascontiguousarray(canvas, dtype=np.uint8))
        writer.close()
        writer = None

        _check_parent_chain_no_unsafe_symlinks(resolved_out.parent)
        _check_target_not_symlink_or_hardlink(resolved_out)
        st = os.lstat(tmp_path)
        if not stat.S_ISREG(st.st_mode) or st.st_nlink > 1:
            raise ValueError(f"Staged side-by-side MP4 is invalid: {tmp_path}")
        os.chmod(tmp_path, 0o600)
        os.replace(str(tmp_path), str(resolved_out))
        tmp_path = None
        return resolved_out
    finally:
        if writer is not None:
            try:
                writer.close()
            except Exception:
                pass
        if tmp_path is not None:
            try:
                tmp_path.unlink(missing_ok=True)
            except OSError:
                pass
        shutil.rmtree(staging_dir, ignore_errors=True)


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


def _parse_scenarios_arg(raw_scenarios: str | None) -> list[ScenarioName]:
    if not raw_scenarios:
        return list(PHASE2_DEFAULT_SCENARIOS)
    items = [s.strip() for s in raw_scenarios.split(",") if s.strip()]
    if not items:
        raise ValueError("--scenarios must name at least one valid scenario")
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
        prog="python -m robot_mem.cli",
        description="Run headless Phase 1, Phase 2 (3-arm), or Phase 3 (4-arm + residual RL) pick-and-place episodes.",
    )
    parser.add_argument(
        "--mode",
        choices=("phase1", "phase2", "phase3"),
        default="phase1",
        help="Execution mode: phase1 (unperturbed seeds), phase2 (3-arm benchmark), or phase3 (4-arm ablation + residual RL).",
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
        help="Phase 1: number of sequential seeds 0..N-1 to execute (default: 10).",
    )
    parser.add_argument(
        "--trials",
        type=_positive_int,
        default=3,
        help="Phase 2: number of matched sequential trials (seeds 0..T-1) per scenario (default: 3).",
    )
    parser.add_argument(
        "--scenarios",
        default=None,
        help=(
            "Phase 2: comma-separated perturbation scenarios "
            "(default: blocking_obstacle,mid_reach_nudge,slippery_grasp,swapped_layout)."
        ),
    )
    parser.add_argument(
        "--max-steps",
        type=_positive_int,
        default=None,
        help="Maximum System-2 skill steps per episode (default: 12 for phase1, 8 for phase2).",
    )
    parser.add_argument(
        "--output-dir",
        default="/tmp/robot_phase1",
        help="Directory for JSONL traces, memory DBs, and MP4 rollouts (default: /tmp/robot_phase1).",
    )
    parser.add_argument(
        "--record-seed",
        type=int,
        default=0,
        help="Phase 1: seed in 0..N-1 to record as MP4 (-1 to disable recording; default: 0).",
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
    parser.add_argument(
        "--train-timesteps",
        type=_positive_int,
        default=256,
        help="Phase 3: SB3 residual RL training timesteps when --policy-path is omitted (default: 256).",
    )
    parser.add_argument(
        "--train-seed-start",
        type=_non_negative_int,
        default=1000,
        help="Phase 3: starting disjoint seed for residual RL training (default: 1000).",
    )
    parser.add_argument(
        "--rl-algo",
        choices=("ppo", "sac"),
        default="ppo",
        help="Phase 3: SB3 residual RL algorithm (default: ppo).",
    )
    parser.add_argument(
        "--policy-path",
        default=None,
        help="Phase 3: optional existing local residual policy bundle directory to load instead of training.",
    )
    parser.add_argument(
        "--plot-dir",
        default=None,
        help="Phase 3: optional directory for ablation PNG plots (default: --output-dir).",
    )
    parser.add_argument(
        "--rl-device",
        default="cpu",
        help="Phase 3: PyTorch device for residual RL training/inference (default: cpu).",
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


def _compute_arm_metrics(traces: Sequence[EpisodeTrace]) -> dict[str, Any]:
    n = len(traces)
    succ = sum(1 for t in traces if t.task_success)
    trial2_plus = [t for t in traces if t.seed >= 1]
    ft2_succ = sum(1 for t in trial2_plus if t.first_try_success)
    failed = [t for t in traces if t.had_failure]
    recovered = sum(1 for t in failed if t.recovered_after_failure)
    safety_v = sum(t.safety_violations for t in traces)
    avg_steps = (sum(t.steps_executed for t in traces) / n) if n > 0 else 0.0
    return {
        "episodes": n,
        "successes": succ,
        "success_rate": round(succ / n, 4) if n > 0 else 0.0,
        "trial2_plus_count": len(trial2_plus),
        "first_try_success_trial2_plus": ft2_succ,
        "trial2plus_first_try_rate": (
            round(ft2_succ / len(trial2_plus), 4) if trial2_plus else None
        ),
        "episodes_with_failure": len(failed),
        "recovered_after_failure": recovered,
        "recovery_rate": round(recovered / len(failed), 4) if failed else None,
        "avg_steps": round(avg_steps, 2),
        "safety_violations": safety_v,
    }


def _format_arm_row(scenario_label: str, arm_label: str, m: dict[str, Any]) -> list[str]:
    t2_rate = m["trial2plus_first_try_rate"]
    t2_str = (
        f"{m['first_try_success_trial2_plus']}/{m['trial2_plus_count']} ({t2_rate * 100:.0f}%)"
        if t2_rate is not None and m["trial2_plus_count"] > 0
        else "N/A"
    )
    rec_rate = m["recovery_rate"]
    rec_str = (
        f"{m['recovered_after_failure']}/{m['episodes_with_failure']} ({rec_rate * 100:.0f}%)"
        if rec_rate is not None and m["episodes_with_failure"] > 0
        else "N/A"
    )
    return [
        scenario_label,
        arm_label,
        f"{m['successes']}/{m['episodes']} ({m['success_rate'] * 100:.1f}%)",
        t2_str,
        rec_str,
        f"{m['avg_steps']:.2f}",
        str(m["safety_violations"]),
    ]


def _format_phase2_table(
    per_scenario: dict[str, dict[str, Any]],
    overall_arms: dict[str, dict[str, Any]],
    *,
    non_discriminating_scenarios: Sequence[str],
    benchmark_scope: str,
    sbs_mp4_path: Path | None,
    summary_json_path: Path,
) -> str:
    headers = [
        "Scenario",
        "Arm",
        "Success",
        "T2+ 1stTry",
        "Recovery",
        "AvgSteps",
        "SafetyViol",
    ]
    arm_labels = (
        ("arm0", "Arm0 (no_mem_no_reflect)"),
        ("arm1", "Arm1 (reflect_only)"),
        ("arm2", "Arm2 (mem+reflect)"),
    )
    rows: list[list[str]] = []
    for scenario, arms in per_scenario.items():
        tag = f"{scenario} [NON-DISCRIMINATING]" if arms.get("non_discriminating") else scenario
        for arm_idx, (arm_key, arm_label) in enumerate(arm_labels):
            rows.append(_format_arm_row(tag if arm_idx == 0 else "", arm_label, arms[arm_key]))

    for arm_idx, (arm_key, arm_label) in enumerate(arm_labels):
        rows.append(_format_arm_row("OVERALL" if arm_idx == 0 else "", arm_label, overall_arms[arm_key]))

    widths = [max(len(h), *(len(r[i]) for r in rows)) for i, h in enumerate(headers)]
    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    lines = [
        f"Scope            : {benchmark_scope}",
        sep,
        "| " + " | ".join(h.ljust(widths[i]) for i, h in enumerate(headers)) + " |",
        sep,
    ]
    for idx, r in enumerate(rows):
        if idx > 0 and idx % 3 == 0:
            lines.append(sep)
        lines.append("| " + " | ".join(r[i].ljust(widths[i]) for i in range(len(headers))) + " |")
    lines.append(sep)
    lines.append(
        "non_discriminating_scenarios : "
        + (", ".join(non_discriminating_scenarios) if non_discriminating_scenarios else "none")
    )
    lines.append(f"side_by_side_mp4 : {sbs_mp4_path if sbs_mp4_path is not None else 'none'}")
    lines.append(f"summary_json     : {summary_json_path}")
    return "\n".join(lines)


async def _run_batch(
    args: argparse.Namespace, output_root: Path
) -> tuple[list[EpisodeTrace], Path, Path | None]:
    # Lazy import SimAdapter after CLI validation & credential preflight succeed.
    from robot_mem.sim import SimAdapter

    max_steps = args.max_steps if args.max_steps is not None else 12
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
    _init_empty_file_0600(jsonl_path)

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
            max_steps=max_steps,
            record_mp4_path=mp4_for_seed,
            record_root_dir=output_root,
            jsonl_path=jsonl_path,
            jsonl_root_dir=output_root,
            send_image=args.send_image,
            close_adapter=True,
        )
        traces.append(trace)

    return traces, jsonl_path, recorded_mp4_path


async def _run_phase2_benchmark(
    args: argparse.Namespace,
    output_root: Path,
    scenarios: list[ScenarioName],
) -> tuple[dict[str, Any], str, bool]:
    from robot_mem.sim import SimAdapter

    max_steps = args.max_steps if args.max_steps is not None else 8
    trials = int(args.trials)

    # Fair 3-arm ablation: identical base planner across Arm 0, Arm 1, and Arm 2.
    base_provider = create_provider(
        args.provider,
        model=args.model,
        fallback_provider=args.fallback_provider,
        fallback_model=args.fallback_model,
        timeout_s=args.timeout,
        max_retries=args.max_retries,
        naive_baseline=True,
    )
    planner = System2Planner(provider=base_provider)

    arm0_jsonl = _validate_child_output_path(output_root, "arm0_episodes.jsonl")
    arm1_jsonl = _validate_child_output_path(output_root, "arm1_episodes.jsonl")
    arm2_jsonl = _validate_child_output_path(output_root, "arm2_episodes.jsonl")
    _init_empty_file_0600(arm0_jsonl)
    _init_empty_file_0600(arm1_jsonl)
    _init_empty_file_0600(arm2_jsonl)

    # Pick showcase scenario for Trial 1 vs Trial 2 side-by-side MP4
    if "blocking_obstacle" in scenarios:
        showcase_scenario: ScenarioName = "blocking_obstacle"
    elif "slippery_grasp" in scenarios:
        showcase_scenario = "slippery_grasp"
    else:
        showcase_scenario = scenarios[0]

    trial1_mp4: Path | None = None
    trial2_mp4: Path | None = None

    all_arm0: list[EpisodeTrace] = []
    all_arm1: list[EpisodeTrace] = []
    all_arm2: list[EpisodeTrace] = []
    per_scenario_metrics: dict[str, dict[str, Any]] = {}
    non_discriminating_scenarios: list[str] = []
    any_error = False

    for scenario in scenarios:
        arm0_traces: list[EpisodeTrace] = []
        arm1_traces: list[EpisodeTrace] = []
        arm2_traces: list[EpisodeTrace] = []

        # Arm 0: no_memory_no_reflect (base planner only, no REFLECT, no SQLite memory)
        for seed in range(trials):
            adapter0 = SimAdapter(
                viewer=False,
                scenario=scenario,
                camera_height=240,
                camera_width=320,
            )
            t0 = await run_episode(
                adapter0,
                planner,
                seed=seed,
                max_steps=max_steps,
                jsonl_path=arm0_jsonl,
                jsonl_root_dir=output_root,
                send_image=args.send_image,
                close_adapter=True,
                scenario=scenario,
                memory_store=None,
                retriever=None,
                diagnostician=None,
            )
            arm0_traces.append(t0)
            all_arm0.append(t0)
            if t0.error is not None:
                any_error = True

        # Arm 1: reflect_only (same base planner + in-episode REFLECT, NO SQLite read/write)
        arm1_diagnostician = FailureDiagnostician()
        for seed in range(trials):
            adapter1 = SimAdapter(
                viewer=False,
                scenario=scenario,
                camera_height=240,
                camera_width=320,
            )
            t1 = await run_episode(
                adapter1,
                planner,
                seed=seed,
                max_steps=max_steps,
                jsonl_path=arm1_jsonl,
                jsonl_root_dir=output_root,
                send_image=args.send_image,
                close_adapter=True,
                scenario=scenario,
                memory_store=None,
                retriever=None,
                diagnostician=arm1_diagnostician,
            )
            arm1_traces.append(t1)
            all_arm1.append(t1)
            if t1.error is not None:
                any_error = True

        # Arm 2: memory_plus_reflect (fresh memory.db per scenario + 3-stage retriever + REFLECT)
        db_candidate = _validate_child_output_path(output_root, f"memory_{scenario}.db")
        safe_db = validate_db_path(db_candidate)
        if safe_db.exists():
            safe_db.unlink()

        with EpisodicMemoryStore(safe_db) as store:
            retriever = MemoryRetriever(store)
            diagnostician = FailureDiagnostician()

            for seed in range(trials):
                mp4_path: Path | None = None
                if trials >= 2 and scenario == showcase_scenario and seed == 0:
                    mp4_path = _validate_child_output_path(
                        output_root, f"{scenario}_trial1.mp4"
                    )
                    trial1_mp4 = mp4_path
                elif trials >= 2 and scenario == showcase_scenario and seed == 1:
                    mp4_path = _validate_child_output_path(
                        output_root, f"{scenario}_trial2.mp4"
                    )
                    trial2_mp4 = mp4_path

                adapter2 = SimAdapter(
                    viewer=False,
                    scenario=scenario,
                    camera_height=240,
                    camera_width=320,
                )
                t2 = await run_episode(
                    adapter2,
                    planner,
                    seed=seed,
                    max_steps=max_steps,
                    record_mp4_path=mp4_path,
                    record_root_dir=output_root,
                    jsonl_path=arm2_jsonl,
                    jsonl_root_dir=output_root,
                    send_image=args.send_image,
                    close_adapter=True,
                    scenario=scenario,
                    memory_store=store,
                    retriever=retriever,
                    diagnostician=diagnostician,
                )
                arm2_traces.append(t2)
                all_arm2.append(t2)
                if t2.error is not None:
                    any_error = True

        arm0_m = _compute_arm_metrics(arm0_traces)
        arm1_m = _compute_arm_metrics(arm1_traces)
        arm2_m = _compute_arm_metrics(arm2_traces)
        is_non_disc = arm0_m["success_rate"] >= 1.0
        if is_non_disc:
            non_discriminating_scenarios.append(scenario)

        per_scenario_metrics[scenario] = {
            "arm0": arm0_m,
            "arm1": arm1_m,
            "arm2": arm2_m,
            "non_discriminating": is_non_disc,
        }

    overall_arms = {
        "arm0": _compute_arm_metrics(all_arm0),
        "arm1": _compute_arm_metrics(all_arm1),
        "arm2": _compute_arm_metrics(all_arm2),
    }

    sbs_mp4_path: Path | None = None
    if (
        trials >= 2
        and trial1_mp4 is not None
        and trial1_mp4.exists()
        and trial2_mp4 is not None
        and trial2_mp4.exists()
    ):
        sbs_target = _validate_child_output_path(output_root, "comparison_side_by_side.mp4")
        sbs_mp4_path = compose_side_by_side_mp4(
            trial1_mp4,
            trial2_mp4,
            sbs_target,
            left_label=f"{showcase_scenario} | Trial 1: Failure -> Recovery",
            right_label=f"{showcase_scenario} | Trial 2: Memory First-Try",
            root_dir=output_root,
            fps=20,
            max_frames=600,
        )

    benchmark_scope = (
        "mock plumbing & ablation smoke test (not real-VLM evidence)"
        if args.provider == "mock"
        else f"real-provider evaluation ({args.provider})"
    )

    summary_json_path = _validate_child_output_path(output_root, "phase2_summary.json")
    summary_payload: dict[str, Any] = {
        "mode": "phase2",
        "benchmark_scope": benchmark_scope,
        "provider": args.provider,
        "trials_per_scenario": trials,
        "max_steps": max_steps,
        "scenarios": list(scenarios),
        "non_discriminating_scenarios": non_discriminating_scenarios,
        "showcase_scenario": showcase_scenario,
        "arm_definitions": {
            "arm0": "no_memory_no_reflect: base planner only (stateless, no REFLECT, no SQLite memory)",
            "arm1": "reflect_only: same base planner + in-episode REFLECT diagnosis/recovery (no SQLite memory read/write)",
            "arm2": "memory_plus_reflect: same base planner + REFLECT + SQLite episodic memory",
        },
        "per_scenario": per_scenario_metrics,
        "overall": overall_arms,
        "arm0_jsonl": str(arm0_jsonl),
        "arm1_jsonl": str(arm1_jsonl),
        "arm2_jsonl": str(arm2_jsonl),
        "side_by_side_mp4": str(sbs_mp4_path) if sbs_mp4_path is not None else None,
    }
    _write_json_file_0600(summary_json_path, summary_payload)

    table = _format_phase2_table(
        per_scenario_metrics,
        overall_arms,
        non_discriminating_scenarios=non_discriminating_scenarios,
        benchmark_scope=benchmark_scope,
        sbs_mp4_path=sbs_mp4_path,
        summary_json_path=summary_json_path,
    )
    return summary_payload, table, any_error


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    if args.mode == "phase1":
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

    if args.mode == "phase2":
        try:
            scenarios = _parse_scenarios_arg(args.scenarios)
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        try:
            _, table, any_error = asyncio.run(
                _run_phase2_benchmark(args, output_root, scenarios)
            )
        except ProviderError as exc:
            print(f"Error: planner provider failed: {exc}", file=sys.stderr)
            return 1
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2
        print(table)
        return 1 if any_error else 0

    if args.mode == "phase3":
        from robot_mem.eval.ablation import (
            PHASE3_DEFAULT_SCENARIOS,
            format_phase3_table,
            run_phase3_ablation,
        )

        try:
            scenarios = (
                _parse_scenarios_arg(args.scenarios)
                if args.scenarios
                else list(PHASE3_DEFAULT_SCENARIOS)
            )
            plot_root = (
                prepare_output_dir(args.plot_dir)
                if args.plot_dir is not None
                else output_root
            )
        except ValueError as exc:
            print(f"Error: {exc}", file=sys.stderr)
            return 2

        max_steps = args.max_steps if args.max_steps is not None else 8
        try:
            summary = asyncio.run(
                run_phase3_ablation(
                    output_dir=output_root,
                    scenarios=scenarios,
                    trials=int(args.trials),
                    max_steps=max_steps,
                    provider_name=args.provider,
                    model=args.model,
                    fallback_provider=args.fallback_provider,
                    fallback_model=args.fallback_model,
                    timeout_s=args.timeout,
                    max_retries=args.max_retries,
                    send_image=args.send_image,
                    policy_path=args.policy_path,
                    rl_algorithm=args.rl_algo,
                    train_timesteps=int(args.train_timesteps),
                    train_seed_start=int(args.train_seed_start),
                    rl_device=args.rl_device,
                    plot_dir=plot_root,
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
        print(format_phase3_table(summary))
        return 1 if summary.get("any_error") else 0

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
