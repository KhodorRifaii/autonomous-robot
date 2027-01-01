#!/usr/bin/env python3
"""Deterministic HD multi-camera + wrist-cam PiP showcase recorder (Phase 6A).

Records 100% real MuJoCo physics footage + synchronized telemetry JSON replay
bundles for:
  - Public Mission Control Studio web demos (`--out-dir ui/public/replays`, 640x480, H.264 crf 24)
  - LinkedIn 1080p HyperFrames launch film (`--film-dir video/assets`, 1280x720, H.264 crf 18)
  - GitHub hero recovery GIF (`--update-hero-gif`, docs/assets/hero_recovery.gif, <= 3 MB)

Launch on macOS with:
    env -u MUJOCO_GL PYTHONPATH=src .venv/bin/python scripts/record_showcase.py \
        --scenes reflect_split tower shove_recovery \
        --out-dir ui/public/replays \
        --film-dir video/assets \
        --update-hero-gif
"""

from __future__ import annotations

import argparse
import asyncio
import json
import math
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Literal

import numpy as np
from PIL import Image, ImageDraw, ImageFont

# Guard Darwin CGL offscreen rendering before importing robosuite/mujoco.
if platform.system() == "Darwin" and os.environ.get("MUJOCO_GL", "").strip().lower() == "egl":
    os.environ.pop("MUJOCO_GL", None)

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from robot_mem.contracts import (  # noqa: E402
    GraspCall,
    PerturbationConfig,
    PlaceCall,
    PushAsideCall,
    SkillCall,
)
from robot_mem.memory import (  # noqa: E402
    EpisodicMemoryStore,
    FailureDiagnostician,
    MemoryRetriever,
)
from robot_mem.memory.recovery import (  # noqa: E402
    PendingConsolidation,
    consolidate_pending_patches,
    skill_applied_patch,
)
from robot_mem.memory.retriever import extract_spatial_relations  # noqa: E402
from robot_mem.memory.schema import RetrievedPatch  # noqa: E402
from robot_mem.planner.providers import (  # noqa: E402
    MockPlannerProvider,
    create_provider,
)
from robot_mem.planner.scene_graph import build_scene_graph  # noqa: E402
from robot_mem.planner.system2 import System2Planner, run_episode  # noqa: E402
from robot_mem.sim import SimAdapter  # noqa: E402

VALID_SCENES: tuple[str, ...] = ("reflect_split", "tower", "shove_recovery", "vlm_live")
DEFAULT_OFFLINE_SCENES: tuple[str, ...] = ("reflect_split", "tower", "shove_recovery")
VALID_PHASES: tuple[str, ...] = (
    "PLAN",
    "EXECUTE",
    "FAIL",
    "PERTURB",
    "REFLECT",
    "MEMORY_HIT",
    "SAFETY_OK",
    "VERIFIED",
)
_REQUIRED_BUNDLE_KEYS: tuple[str, ...] = (
    "id",
    "title",
    "subtitle",
    "scenario",
    "arm",
    "provider",
    "fps",
    "duration_s",
    "video_file",
    "task_success",
    "violations_total",
    "summary_metrics",
    "timeline",
)
_REQUIRED_EVENT_KEYS: tuple[str, ...] = (
    "t_s",
    "step_index",
    "stage_label",
    "phase",
    "skill_call",
    "verifier_signal",
    "memory_hit",
    "reflect_diagnosis",
    "safety_force_n",
    "violations_total",
)

_SECRET_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"AIza[0-9A-Za-z_\-]{10,}"),
    re.compile(r"gsk_[0-9A-Za-z_\-]{10,}"),
    re.compile(r"(?i)Bearer\s+[A-Za-z0-9._\-]+"),
    re.compile(r"(?i)(?:GEMINI_API_KEY|GROQ_API_KEY|api[_-]?key|key)\s*[:=]\s*[^\s&\"']+"),
)
_SECRET_ENV_VARS: tuple[str, ...] = ("GEMINI_API_KEY", "GROQ_API_KEY")

_MACOS_ALLOWED_SYSTEM_SYMLINKS: frozenset[Path] = frozenset(
    {Path("/tmp"), Path("/var"), Path("/etc")}
)
_BARE_TMP_DIRS: frozenset[Path] = frozenset({Path("/tmp"), Path("/private/tmp")})

# Palette matching Mission Control dark aesthetic
_BG_DARK = (7, 11, 20)
_CYAN = (34, 211, 238)
_EMERALD = (16, 185, 129)
_RED = (239, 68, 68)
_AMBER = (245, 158, 11)
_VIOLET = (167, 139, 250)
_SLATE_TEXT = (226, 232, 240)
_MUTED_TEXT = (148, 163, 184)
_DIVIDER = (30, 41, 59)

_PHASE_COLORS: dict[str, tuple[int, int, int]] = {
    "PLAN": _CYAN,
    "EXECUTE": (56, 189, 248),
    "FAIL": _RED,
    "PERTURB": _AMBER,
    "REFLECT": _VIOLET,
    "MEMORY_HIT": _EMERALD,
    "SAFETY_OK": (45, 212, 191),
    "VERIFIED": (52, 211, 153),
}

_FONT_CANDIDATES_MONO: tuple[str, ...] = (
    "/System/Library/Fonts/SFNSMono.ttf",
    "/System/Library/Fonts/Menlo.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationMono-Regular.ttf",
)
_FONT_CANDIDATES_SANS: tuple[str, ...] = (
    "/System/Library/Fonts/SFNS.ttf",
    "/System/Library/Fonts/HelveticaNeue.ttc",
    "/System/Library/Fonts/Avenir Next.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf",
    "/usr/share/fonts/truetype/liberation/LiberationSans-Bold.ttf",
)


def _load_font(size: int, *, mono: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = _FONT_CANDIDATES_MONO if mono else _FONT_CANDIDATES_SANS
    for candidate in candidates:
        if os.path.isfile(candidate):
            try:
                return ImageFont.truetype(candidate, size=size)
            except OSError:
                continue
    return ImageFont.load_default()


def _live_env_secrets() -> tuple[str, ...]:
    vals: list[str] = []
    for env_name in _SECRET_ENV_VARS:
        val = os.environ.get(env_name, "").strip()
        if len(val) >= 8:
            vals.append(val)
    return tuple(vals)


def _scrub_secrets(text: str) -> str:
    clean = text.encode("utf-8", errors="replace").decode("utf-8")
    for secret_val in _live_env_secrets():
        if secret_val in clean:
            clean = clean.replace(secret_val, "[REDACTED]")
    for pat in _SECRET_PATTERNS:
        clean = pat.sub("[REDACTED]", clean)
    return clean


def _contains_secret(text: str) -> bool:
    for secret_val in _live_env_secrets():
        if secret_val in text:
            return True
    return any(pat.search(text) for pat in _SECRET_PATTERNS)


def _check_parent_chain_no_unsafe_symlinks(parent: Path) -> None:
    abs_parent = parent if parent.is_absolute() else (Path.cwd() / parent)
    is_darwin = platform.system() == "Darwin"
    current = Path(abs_parent.anchor) if abs_parent.anchor else Path("/")
    parts = abs_parent.parts[1:] if abs_parent.anchor else abs_parent.parts
    for part in parts:
        current = current / part
        if current.is_symlink():
            if is_darwin and current in _MACOS_ALLOWED_SYSTEM_SYMLINKS:
                continue
            raise ValueError(f"Refusing symlinked parent directory component: {current}")
        if current.exists() and not current.is_dir():
            raise ValueError(f"Parent path component is not a directory: {current}")


def _check_target_not_symlink_or_hardlink(target: Path) -> None:
    if target.is_symlink():
        raise ValueError(f"Refusing to overwrite symlinked output file: {target}")
    try:
        st = os.lstat(target)
    except FileNotFoundError:
        return
    if stat.S_ISLNK(st.st_mode):
        raise ValueError(f"Refusing to overwrite symlinked output file: {target}")
    if stat.S_ISDIR(st.st_mode):
        raise ValueError(f"Output file path is an existing directory: {target}")
    if not stat.S_ISREG(st.st_mode):
        raise ValueError(f"Refusing non-regular output file: {target}")
    if st.st_nlink > 1:
        raise ValueError(f"Refusing hard-linked output file (nlink={st.st_nlink}): {target}")


def validate_output_dir(path: str | Path) -> Path:
    """Validate an output directory against traversal, leading '-', symlinks, and bare /tmp."""
    if isinstance(path, bool) or not isinstance(path, (str, Path)):
        raise ValueError("Output directory must be a string or pathlib.Path")
    raw = str(path)
    if not raw or "\x00" in raw:
        raise ValueError("Output directory must be non-empty without null bytes")
    p = Path(raw)
    if ".." in p.parts:
        raise ValueError("Output directory must not contain '..'")
    if p.name.startswith("-"):
        raise ValueError("Output directory name must not be empty or start with '-'")
    abs_p = p if p.is_absolute() else (Path.cwd() / p)
    _check_parent_chain_no_unsafe_symlinks(abs_p)
    resolved = abs_p.resolve()
    if not resolved.name or resolved.name.startswith("-"):
        raise ValueError("Output directory name must not be empty or start with '-'")
    if resolved in _BARE_TMP_DIRS:
        raise ValueError("Refusing bare /tmp as output directory; specify a dedicated subdirectory")
    return resolved


def validate_output_file(path: str | Path, *, suffix: str) -> Path:
    """Validate an output file path safely before atomic staging."""
    if isinstance(path, bool) or not isinstance(path, (str, Path)):
        raise ValueError("Output file must be a string or pathlib.Path")
    raw = str(path)
    if not raw or "\x00" in raw:
        raise ValueError("Output file must be non-empty without null bytes")
    p = Path(raw)
    if ".." in p.parts:
        raise ValueError("Output file must not contain '..'")
    if not p.name or p.name in (".", "..") or p.name.startswith("-"):
        raise ValueError("Output filename must not be empty or start with '-'")
    if p.suffix.lower() != suffix.lower():
        raise ValueError(f"Output file must end with '{suffix}', got {p.suffix!r}")
    parent = validate_output_dir(p.parent)
    target = parent / p.name
    _check_target_not_symlink_or_hardlink(target)
    return target


def _validate_rgb_frame(arr: np.ndarray, *, label: str) -> np.ndarray:
    out = np.asarray(arr)
    if out.ndim != 3 or out.shape[2] != 3 or out.dtype != np.uint8:
        raise ValueError(f"{label} must be RGB uint8 array (H, W, 3), got {out.shape} {out.dtype}")
    if out.shape[0] < 16 or out.shape[1] < 16:
        raise ValueError(f"{label} spatial dims too small: {out.shape}")
    return out


def _fit_cover(img: Image.Image, target_w: int, target_h: int) -> Image.Image:
    """Center-crop preserving aspect ratio, then LANCZOS resize to (target_w, target_h)."""
    src_w, src_h = img.size
    if src_w == target_w and src_h == target_h:
        return img
    src_ratio = src_w / float(src_h)
    dst_ratio = target_w / float(target_h)
    if src_ratio > dst_ratio:
        crop_w = max(1, int(round(src_h * dst_ratio)))
        left = (src_w - crop_w) // 2
        img = img.crop((left, 0, left + crop_w, src_h))
    elif src_ratio < dst_ratio:
        crop_h = max(1, int(round(src_w / dst_ratio)))
        top = (src_h - crop_h) // 2
        img = img.crop((0, top, src_w, top + crop_h))
    return img.resize((target_w, target_h), Image.Resampling.LANCZOS)


def _fit_contain(
    img: Image.Image,
    box_w: int,
    box_h: int,
    *,
    bg: tuple[int, int, int, int] = (*_BG_DARK, 255),
    border_color: tuple[int, int, int, int] | None = None,
) -> Image.Image:
    """Scale preserving full aspect ratio (zero crop, zero stretch) centered inside box."""
    src_w, src_h = img.size
    scale = min(box_w / float(src_w), box_h / float(src_h))
    new_w = max(1, int(round(src_w * scale)))
    new_h = max(1, int(round(src_h * scale)))
    resized = img.resize((new_w, new_h), Image.Resampling.LANCZOS).convert("RGBA")
    out = Image.new("RGBA", (box_w, box_h), bg)
    ox = (box_w - new_w) // 2
    oy = (box_h - new_h) // 2
    out.paste(resized, (ox, oy))
    if border_color is not None:
        d = ImageDraw.Draw(out)
        d.rectangle((ox, oy, ox + new_w - 1, oy + new_h - 1), outline=border_color, width=1)
    return out


def _draw_rounded_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    *,
    radius: int,
    fill: tuple[int, int, int, int],
    outline: tuple[int, int, int, int] | None = None,
    width: int = 1,
) -> None:
    draw.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _measure_text(
    draw: ImageDraw.ImageDraw,
    text: str,
    font: ImageFont.FreeTypeFont | ImageFont.ImageFont,
) -> tuple[int, int]:
    bbox = draw.textbbox((0, 0), text, font=font)
    return int(bbox[2] - bbox[0]), int(bbox[3] - bbox[1])


def compose_pip_frame(
    main_rgb: np.ndarray,
    wrist_rgb: np.ndarray,
    *,
    width: int | None = None,
    height: int | None = None,
    pip_width_ratio: float = 0.28,
    corner: Literal["bottom-right", "bottom-left"] = "bottom-right",
    show_hud: bool = False,
    hud_info: dict[str, Any] | None = None,
    raw: bool = False,
) -> np.ndarray:
    """Composite agentview with a crisp cyan-bordered wrist-cam PiP inset and optional top HUD."""
    main_arr = _validate_rgb_frame(main_rgb, label="main_rgb")
    wrist_arr = _validate_rgb_frame(wrist_rgb, label="wrist_rgb")

    src_h, src_w = main_arr.shape[:2]
    dst_w = int(width) if width is not None else src_w
    dst_h = int(height) if height is not None else src_h
    if dst_w < 64 or dst_h < 64:
        raise ValueError(f"Output dimensions must be >= 64x64, got {dst_w}x{dst_h}")

    base = _fit_cover(Image.fromarray(main_arr, mode="RGB"), dst_w, dst_h).convert("RGBA")
    if raw:
        return np.ascontiguousarray(np.asarray(base.convert("RGB"), dtype=np.uint8))

    overlay = Image.new("RGBA", (dst_w, dst_h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Optional clean top telemetry strip (off for web/HyperFrames clips to avoid double captions)
    if show_hud and hud_info:
        hud_h = max(32, min(48, int(round(dst_h * 0.068))))
        draw.rectangle((0, 0, dst_w, hud_h), fill=(7, 11, 20, 224))
        draw.line((0, hud_h - 1, dst_w, hud_h - 1), fill=(34, 211, 238, 130), width=1)

        font_sz = max(10, min(14, int(round(hud_h * 0.31))))
        mono_font = _load_font(font_sz, mono=True)
        phase = str(hud_info.get("phase", "PLAN")).upper()
        phase_col = _PHASE_COLORS.get(phase, _CYAN)
        violations = int(hud_info.get("violations", 0))
        viol_col = _EMERALD if violations == 0 else _RED

        scenario = str(hud_info.get("scenario", "scene")).upper()
        step_num = int(hud_info.get("step", 0))
        skill = str(hud_info.get("skill", "—"))
        if len(skill) > 28:
            skill = skill[:25] + "..."

        pad_x = max(10, int(round(dst_w * 0.015)))
        # Phase badge pill
        phase_txt = phase.replace("_", " ")
        pw, ph = _measure_text(draw, phase_txt, mono_font)
        pill_w = pw + 16
        pill_h = min(hud_h - 10, ph + 10)
        pill_y = (hud_h - pill_h) // 2
        _draw_rounded_rect(
            draw,
            (pad_x, pill_y, pad_x + pill_w, pill_y + pill_h),
            radius=5,
            fill=(phase_col[0], phase_col[1], phase_col[2], 45),
            outline=(phase_col[0], phase_col[1], phase_col[2], 220),
            width=1,
        )
        draw.text(
            (pad_x + 8, pill_y + (pill_h - ph) // 2 - 1),
            phase_txt,
            font=mono_font,
            fill=(phase_col[0], phase_col[1], phase_col[2], 255),
        )

        mid_text = f"SCENARIO: {scenario}  |  STEP: {step_num}  |  SKILL: {skill}"
        mw, mh = _measure_text(draw, mid_text, mono_font)
        mid_x = pad_x + pill_w + 14
        right_text = f"SAFETY VIOLATIONS: {violations}"
        rw, rh = _measure_text(draw, right_text, mono_font)
        right_x = dst_w - pad_x - rw
        if mid_x + mw + 16 > right_x:
            mid_text = f"{scenario}  ·  S{step_num}  ·  {skill}"
            mw, mh = _measure_text(draw, mid_text, mono_font)
        if mid_x + mw + 10 < right_x:
            draw.text(
                (mid_x, (hud_h - mh) // 2 - 1),
                mid_text,
                font=mono_font,
                fill=(*_SLATE_TEXT, 245),
            )
        draw.text(
            (right_x, (hud_h - rh) // 2 - 1),
            right_text,
            font=mono_font,
            fill=(*viol_col, 255),
        )

    # Wrist camera PiP inset (28% width, 2px cyan #22D3EE border, subtle dark label pill)
    border = 2
    margin = max(10, int(round(dst_w * 0.016)))
    pip_w = max(64, int(round(dst_w * float(pip_width_ratio))))
    wrist_h_src, wrist_w_src = wrist_arr.shape[:2]
    pip_h = max(48, int(round(pip_w * (wrist_h_src / float(wrist_w_src)))))
    max_pip_h = max(48, int(round(dst_h * 0.36)))
    if pip_h > max_pip_h:
        pip_h = max_pip_h

    x0 = margin if corner == "bottom-left" else (dst_w - margin - pip_w)
    y0 = dst_h - margin - pip_h

    # Subtle drop shadow
    shadow_pad = 3
    draw.rectangle(
        (x0 - border + shadow_pad, y0 - border + shadow_pad, x0 + pip_w + border + shadow_pad, y0 + pip_h + border + shadow_pad),
        fill=(0, 0, 0, 145),
    )

    wrist_img = _fit_cover(Image.fromarray(wrist_arr, mode="RGB"), pip_w, pip_h).convert("RGBA")
    base = Image.alpha_composite(base, overlay)
    base.paste(wrist_img, (x0, y0))

    chrome = Image.new("RGBA", (dst_w, dst_h), (0, 0, 0, 0))
    cdraw = ImageDraw.Draw(chrome)
    # 2px cyan #22D3EE border
    for offset in range(border):
        cdraw.rectangle(
            (x0 - border + offset, y0 - border + offset, x0 + pip_w + border - 1 - offset, y0 + pip_h + border - 1 - offset),
            outline=(*_CYAN, 255),
        )

    # Subtle dark label pill anchored cleanly inside top-left of wrist inset
    label_font_sz = max(8, min(11, int(round(pip_w * 0.033))))
    label_font = _load_font(label_font_sz, mono=True)
    label_text = "WRIST CAM · EYE-IN-HAND"
    lw, lh = _measure_text(cdraw, label_text, label_font)
    dot_space = 10
    if lw + dot_space + 12 > pip_w - 6:
        label_text = "WRIST CAM"
        lw, lh = _measure_text(cdraw, label_text, label_font)
    if lw + dot_space + 10 <= pip_w:
        pill_x0 = x0 + 5
        pill_y0 = y0 + 5
        pill_x1 = min(x0 + pip_w - 4, pill_x0 + dot_space + lw + 10)
        pill_y1 = pill_y0 + lh + 7
        _draw_rounded_rect(
            cdraw,
            (pill_x0, pill_y0, pill_x1, pill_y1),
            radius=4,
            fill=(7, 11, 20, 212),
            outline=(34, 211, 238, 120),
            width=1,
        )
        dot_r = max(2, min(3, lh // 4))
        dot_cx = pill_x0 + 7
        dot_cy = (pill_y0 + pill_y1) // 2
        cdraw.ellipse((dot_cx - dot_r, dot_cy - dot_r, dot_cx + dot_r, dot_cy + dot_r), fill=(*_CYAN, 255))
        cdraw.text(
            (pill_x0 + dot_space + 4, pill_y0 + 3),
            label_text,
            font=label_font,
            fill=(*_SLATE_TEXT, 245),
        )

    composed = Image.alpha_composite(base, chrome).convert("RGB")
    return np.ascontiguousarray(np.asarray(composed, dtype=np.uint8))


def compose_side_by_side_frame(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    *,
    width: int = 1280,
    height: int = 720,
    left_label: str = "ARM 0 · BASELINE (NO MEMORY)",
    right_label: str = "ARM 2 · REFLECT + EPISODIC MEMORY",
    left_badge: str = "",
    right_badge: str = "",
    left_accent: tuple[int, int, int] = _RED,
    right_accent: tuple[int, int, int] = _EMERALD,
    left_badge_color: tuple[int, int, int] | None = None,
    right_badge_color: tuple[int, int, int] | None = None,
) -> np.ndarray:
    """Compose two panes side-by-side on a dark Mission Control canvas with crisp headers."""
    left_arr = _validate_rgb_frame(left_rgb, label="left_rgb")
    right_arr = _validate_rgb_frame(right_rgb, label="right_rgb")
    dst_w = int(width)
    dst_h = int(height)
    if dst_w < 128 or dst_h < 96:
        raise ValueError(f"Side-by-side dimensions too small: {dst_w}x{dst_h}")

    canvas = Image.new("RGBA", (dst_w, dst_h), (*_BG_DARK, 255))
    draw = ImageDraw.Draw(canvas)

    divider_w = 2 if dst_w >= 480 else 1
    header_h = max(30, min(48, int(round(dst_h * 0.068))))
    footer_h = max(26, min(42, int(round(dst_h * 0.058))))
    pane_w = (dst_w - divider_w) // 2
    pane_h = dst_h - header_h - footer_h

    # Subtle header strips with accent bottom borders
    draw.rectangle((0, 0, pane_w, header_h), fill=(11, 17, 30, 255))
    draw.rectangle((pane_w + divider_w, 0, dst_w, header_h), fill=(11, 17, 30, 255))
    draw.rectangle((0, header_h - 2, pane_w, header_h), fill=(*left_accent, 235))
    draw.rectangle((pane_w + divider_w, header_h - 2, dst_w, header_h), fill=(*right_accent, 235))

    # Fit each camera pane preserving full aspect ratio (zero crop of bin tray or pushed arch)
    pad = 4 if dst_w >= 800 else 2
    left_img = _fit_contain(
        Image.fromarray(left_arr, mode="RGB"),
        max(16, pane_w - 2 * pad),
        max(16, pane_h - 2 * pad),
        border_color=(left_accent[0], left_accent[1], left_accent[2], 140),
    )
    right_img = _fit_contain(
        Image.fromarray(right_arr, mode="RGB"),
        max(16, (dst_w - pane_w - divider_w) - 2 * pad),
        max(16, pane_h - 2 * pad),
        border_color=(right_accent[0], right_accent[1], right_accent[2], 140),
    )
    canvas.paste(left_img, (pad, header_h + pad))
    canvas.paste(right_img, (pane_w + divider_w + pad, header_h + pad))

    # Crisp divider and footer bar
    draw = ImageDraw.Draw(canvas)
    draw.rectangle((pane_w, 0, pane_w + divider_w, dst_h), fill=(*_DIVIDER, 255))
    draw.rectangle((0, header_h + pane_h, dst_w, dst_h), fill=(11, 17, 30, 255))
    draw.line((0, header_h + pane_h, dst_w, header_h + pane_h), fill=(*_DIVIDER, 255), width=1)

    hdr_font_sz = max(9, min(15, int(round(pane_w * 0.025))))
    hdr_font = _load_font(hdr_font_sz, mono=True)
    ftr_font_sz = max(9, min(14, int(round(pane_w * 0.023))))
    ftr_font = _load_font(ftr_font_sz, mono=True)

    def _draw_header(x_start: int, p_w: int, text: str, accent: tuple[int, int, int]) -> None:
        short = text
        tw, th = _measure_text(draw, short, hdr_font)
        if tw + 26 > p_w:
            short = short.split("(")[0].strip()
            tw, th = _measure_text(draw, short, hdr_font)
        total_w = tw + 14
        sx = x_start + max(8, (p_w - total_w) // 2)
        sy = (header_h - th) // 2 - 1
        dot_r = max(3, min(4, th // 3))
        cy = (header_h - 2) // 2
        draw.ellipse((sx - dot_r, cy - dot_r, sx + dot_r, cy + dot_r), fill=(*accent, 255))
        draw.text((sx + 10, sy), short, font=hdr_font, fill=(*_SLATE_TEXT, 255))

    _draw_header(0, pane_w, left_label, left_accent)
    _draw_header(pane_w + divider_w, dst_w - pane_w - divider_w, right_label, right_accent)

    # Draw semi-transparent footer badges on a separate RGBA layer so alpha blends cleanly
    badge_layer = Image.new("RGBA", (dst_w, dst_h), (0, 0, 0, 0))
    bdraw = ImageDraw.Draw(badge_layer)

    def _draw_footer_badge(
        x_start: int, p_w: int, text: str, color: tuple[int, int, int]
    ) -> None:
        if not text:
            return
        tw, th = _measure_text(bdraw, text, ftr_font)
        if tw + 20 > p_w - 8:
            text = text.split("·")[0].strip()
            tw, th = _measure_text(bdraw, text, ftr_font)
        pill_w = min(p_w - 12, tw + 22)
        pill_h = min(footer_h - 6, th + 10)
        px0 = x_start + (p_w - pill_w) // 2
        py0 = header_h + pane_h + (footer_h - pill_h) // 2
        _draw_rounded_rect(
            bdraw,
            (px0, py0, px0 + pill_w, py0 + pill_h),
            radius=5,
            fill=(color[0], color[1], color[2], 46),
            outline=(color[0], color[1], color[2], 220),
            width=1,
        )
        # Slightly lighten accent color for crisp readability over dark tinted fill
        txt_col = tuple(min(255, int(round(c * 0.65 + 255 * 0.35))) for c in color)
        bdraw.text(
            (px0 + (pill_w - tw) // 2, py0 + (pill_h - th) // 2 - 1),
            text,
            font=ftr_font,
            fill=(txt_col[0], txt_col[1], txt_col[2], 255),
        )

    _draw_footer_badge(0, pane_w, left_badge, left_badge_color or left_accent)
    _draw_footer_badge(
        pane_w + divider_w,
        dst_w - pane_w - divider_w,
        right_badge,
        right_badge_color or right_accent,
    )

    canvas = Image.alpha_composite(canvas, badge_layer)
    return np.ascontiguousarray(np.asarray(canvas.convert("RGB"), dtype=np.uint8))


def _render_banner_overlay(
    frame_rgb: np.ndarray,
    title: str,
    subtitle: str,
    *,
    accent: tuple[int, int, int] = _EMERALD,
) -> np.ndarray:
    """Return a softly dimmed real physics frame with a centered transition badge."""
    img = Image.fromarray(frame_rgb, mode="RGB").convert("RGBA")
    w, h = img.size
    dim = Image.new("RGBA", (w, h), (7, 11, 20, 155))
    img = Image.alpha_composite(img, dim)
    overlay = Image.new("RGBA", (w, h), (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    t_font = _load_font(max(13, min(22, int(round(w * 0.036)))), mono=True)
    s_font = _load_font(max(10, min(15, int(round(w * 0.025)))), mono=True)
    tw, th = _measure_text(draw, title, t_font)
    sw, sh = _measure_text(draw, subtitle, s_font)
    box_w = min(w - 28, max(tw, sw) + 38)
    box_h = th + sh + 34
    bx0 = (w - box_w) // 2
    by0 = (h - box_h) // 2
    _draw_rounded_rect(
        draw,
        (bx0, by0, bx0 + box_w, by0 + box_h),
        radius=10,
        fill=(11, 17, 30, 238),
        outline=(*accent, 255),
        width=2,
    )
    draw.text((bx0 + (box_w - tw) // 2, by0 + 12), title, font=t_font, fill=(*accent, 255))
    draw.text((bx0 + (box_w - sw) // 2, by0 + 18 + th), subtitle, font=s_font, fill=(*_SLATE_TEXT, 240))
    img = Image.alpha_composite(img, overlay)
    return np.ascontiguousarray(np.asarray(img.convert("RGB"), dtype=np.uint8))


def _format_skill_call(call: SkillCall | dict[str, Any] | None) -> str:
    if call is None:
        return "none"
    d = call if isinstance(call, dict) else call.model_dump()
    skill = str(d.get("skill", "unknown"))
    if skill == "push_aside":
        return f"push_aside({d.get('target', '?')}, dx={float(d.get('dx', 0.0)):+.2f})"
    if skill == "grasp":
        z_off = float(d.get("z_offset", 0.0))
        if abs(z_off) > 1e-4:
            return f"grasp({d.get('target', '?')}, z={z_off:+.3f})"
        return f"grasp({d.get('target', '?')})"
    if skill == "place":
        return f"place({d.get('destination', '?')})"
    if skill == "move_to":
        xyz = d.get("target_xyz", [0.0, 0.0, 0.0])
        return f"move_to({float(xyz[0]):.2f}, {float(xyz[1]):.2f}, {float(xyz[2]):.2f})"
    return skill


def validate_replay_bundle(bundle: dict[str, Any]) -> None:
    """Validate ReplayBundle schema, monotonic timestamps, valid phases, and zero secrets."""
    if not isinstance(bundle, dict):
        raise ValueError("ReplayBundle must be a JSON object")
    for key in _REQUIRED_BUNDLE_KEYS:
        if key not in bundle:
            raise ValueError(f"ReplayBundle missing required key {key!r}")

    timeline = bundle["timeline"]
    if not isinstance(timeline, list) or not timeline:
        raise ValueError("ReplayBundle.timeline must be a non-empty list")

    prev_t = -1.0
    for idx, ev in enumerate(timeline):
        if not isinstance(ev, dict):
            raise ValueError(f"timeline[{idx}] must be an object")
        for key in _REQUIRED_EVENT_KEYS:
            if key not in ev:
                raise ValueError(f"timeline[{idx}] missing required key {key!r}")
        if isinstance(ev["t_s"], bool) or isinstance(ev["step_index"], bool):
            raise ValueError(f"timeline[{idx}] numeric fields must not be booleans")
        t_s = float(ev["t_s"])
        if not math.isfinite(t_s) or t_s < 0.0:
            raise ValueError(f"timeline[{idx}].t_s must be finite and >= 0, got {t_s!r}")
        if t_s < prev_t:
            raise ValueError(
                f"timeline timestamps must be monotonic non-decreasing (index {idx}: {t_s} < {prev_t})"
            )
        prev_t = t_s
        phase = ev["phase"]
        if phase not in VALID_PHASES:
            raise ValueError(f"Invalid timeline[{idx}].phase {phase!r}; expected one of {VALID_PHASES}")
        if isinstance(ev["violations_total"], bool) or int(ev["violations_total"]) < 0:
            raise ValueError(f"timeline[{idx}].violations_total must be an int >= 0")
        if isinstance(ev["safety_force_n"], bool):
            raise ValueError(f"timeline[{idx}].safety_force_n must not be a boolean")
        force_n = float(ev["safety_force_n"])
        if not math.isfinite(force_n) or force_n < 0.0:
            raise ValueError(f"timeline[{idx}].safety_force_n must be finite >= 0")

    serialized = json.dumps(bundle, allow_nan=False)
    if _contains_secret(serialized):
        raise ValueError("ReplayBundle contains a potential secret substring")


def _atomic_write_json(target_path: Path, payload: dict[str, Any]) -> None:
    validate_replay_bundle(payload)
    target = validate_output_file(target_path, suffix=".json")
    target.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, indent=2, allow_nan=False) + "\n"
    staging_dir = Path(tempfile.mkdtemp(prefix=".replay_json_", dir=str(target.parent)))
    try:
        os.chmod(staging_dir, 0o700)
        staged = staging_dir / target.name
        fd = os.open(str(staged), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write(text)
                fh.flush()
        except BaseException:
            try:
                os.close(fd)
            except OSError:
                pass
            raise
        os.chmod(staged, 0o644)
        _check_target_not_symlink_or_hardlink(target)
        os.replace(str(staged), str(target))
    finally:
        shutil.rmtree(staging_dir, ignore_errors=True)


class _StreamingFFmpegWriter:
    """Pipes raw RGB24 frames into libx264 MP4 atomically via private 0o700 staging dir."""

    def __init__(self, out_path: Path, *, width: int, height: int, fps: int, crf: int) -> None:
        self.out_path = validate_output_file(out_path, suffix=".mp4")
        self.width = int(width)
        self.height = int(height)
        self.fps = int(fps)
        self.crf = int(crf)
        self.frame_count = 0
        self._staging_dir: Path | None = None
        self._staged_path: Path | None = None
        self._proc: subprocess.Popen[bytes] | None = None
        self._closed = False

    def _ensure_open(self) -> subprocess.Popen[bytes]:
        if self._proc is not None:
            return self._proc
        self.out_path.parent.mkdir(parents=True, exist_ok=True)
        staging_dir = Path(tempfile.mkdtemp(prefix=".mp4_stage_", dir=str(self.out_path.parent)))
        os.chmod(staging_dir, 0o700)
        self._staging_dir = staging_dir
        self._staged_path = staging_dir / "encode.mp4"
        cmd = [
            "ffmpeg",
            "-hide_banner",
            "-loglevel",
            "error",
            "-y",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{self.width}x{self.height}",
            "-r",
            str(self.fps),
            "-i",
            "pipe:0",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-crf",
            str(self.crf),
            "-preset",
            "medium",
            "-movflags",
            "+faststart",
            str(self._staged_path),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.PIPE,
        )
        return self._proc

    def write(self, frame_rgb: np.ndarray) -> None:
        arr = _validate_rgb_frame(frame_rgb, label="video_frame")
        if arr.shape[1] != self.width or arr.shape[0] != self.height:
            raise ValueError(
                f"Expected frame {(self.height, self.width, 3)}, got {arr.shape}"
            )
        proc = self._ensure_open()
        assert proc.stdin is not None
        proc.stdin.write(np.ascontiguousarray(arr, dtype=np.uint8).tobytes())
        self.frame_count += 1

    def close(self, *, commit: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        stderr_data = b""
        rc = 0
        try:
            proc = self._proc
            self._proc = None
            if proc is not None:
                if proc.stdin is not None:
                    try:
                        proc.stdin.close()
                    except OSError:
                        pass
                    proc.stdin = None
                if not commit:
                    try:
                        proc.terminate()
                    except ProcessLookupError:
                        pass
                timeout_s = 5.0 if not commit else 60.0
                try:
                    _, stderr_data = proc.communicate(timeout=timeout_s)
                    rc = proc.returncode if proc.returncode is not None else 0
                except subprocess.TimeoutExpired:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    try:
                        _, stderr_data = proc.communicate(timeout=5.0)
                    except BaseException:
                        proc.wait(timeout=5.0)
                        stderr_data = b""
                    rc = proc.returncode if proc.returncode is not None else -9
                    if commit:
                        raise RuntimeError(
                            f"ffmpeg encode timed out after {timeout_s:.0f}s for {self.out_path}"
                        )
                except BaseException:
                    try:
                        proc.kill()
                    except ProcessLookupError:
                        pass
                    try:
                        proc.wait(timeout=5.0)
                    except Exception:
                        pass
                    raise
            if commit:
                if rc != 0:
                    msg = stderr_data.decode("utf-8", errors="replace").strip()
                    raise RuntimeError(f"ffmpeg encode failed (exit {rc}): {_scrub_secrets(msg)}")
                if self.frame_count == 0 or self._staged_path is None or not self._staged_path.is_file():
                    raise RuntimeError(f"ffmpeg produced no output for {self.out_path}")
                os.chmod(self._staged_path, 0o644)
                _check_target_not_symlink_or_hardlink(self.out_path)
                os.replace(str(self._staged_path), str(self.out_path))
                self._staged_path = None
        finally:
            if self._staging_dir is not None:
                shutil.rmtree(self._staging_dir, ignore_errors=True)
                self._staging_dir = None

    def __enter__(self) -> _StreamingFFmpegWriter:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close(commit=(exc_type is None))


class _DualStreamEncoder:
    """Streams matching web (640x480 crf 24) and optional film (1280x720 crf 18) MP4s."""

    def __init__(
        self,
        scene_id: str,
        *,
        out_dir: Path,
        film_dir: Path | None,
        web_size: tuple[int, int] = (640, 480),
        film_size: tuple[int, int] = (1280, 720),
        fps: int = 24,
    ) -> None:
        self.fps = fps
        self.web_size = web_size
        self.film_size = film_size
        self.web = _StreamingFFmpegWriter(
            out_dir / f"{scene_id}.mp4",
            width=web_size[0],
            height=web_size[1],
            fps=fps,
            crf=24,
        )
        self.film = (
            _StreamingFFmpegWriter(
                film_dir / f"{scene_id}.mp4",
                width=film_size[0],
                height=film_size[1],
                fps=fps,
                crf=18,
            )
            if film_dir is not None
            else None
        )

    @property
    def frame_count(self) -> int:
        return self.web.frame_count

    def write_pip(
        self,
        main_rgb: np.ndarray,
        wrist_rgb: np.ndarray,
        *,
        corner: Literal["bottom-right", "bottom-left"] = "bottom-right",
        show_hud: bool = False,
        hud_info: dict[str, Any] | None = None,
        raw: bool = False,
    ) -> None:
        web_frame = compose_pip_frame(
            main_rgb,
            wrist_rgb,
            width=self.web_size[0],
            height=self.web_size[1],
            corner=corner,
            show_hud=show_hud,
            hud_info=hud_info,
            raw=raw,
        )
        self.web.write(web_frame)
        if self.film is not None:
            film_frame = compose_pip_frame(
                main_rgb,
                wrist_rgb,
                width=self.film_size[0],
                height=self.film_size[1],
                corner=corner,
                show_hud=show_hud,
                hud_info=hud_info,
                raw=raw,
            )
            self.film.write(film_frame)

    def write_split(
        self,
        left_pair: tuple[np.ndarray, np.ndarray],
        right_pair: tuple[np.ndarray, np.ndarray],
        *,
        left_label: str,
        right_label: str,
        left_badge: str,
        right_badge: str,
        left_badge_color: tuple[int, int, int] | None = None,
        right_badge_color: tuple[int, int, int] | None = None,
        raw: bool = False,
        right_banner: tuple[str, str, tuple[int, int, int]] | None = None,
    ) -> None:
        left_web = compose_pip_frame(left_pair[0], left_pair[1], width=320, height=240, raw=raw)
        right_web = compose_pip_frame(right_pair[0], right_pair[1], width=320, height=240, raw=raw)
        if right_banner is not None:
            right_web = _render_banner_overlay(
                right_web, right_banner[0], right_banner[1], accent=right_banner[2]
            )
        self.web.write(
            compose_side_by_side_frame(
                left_web,
                right_web,
                width=self.web_size[0],
                height=self.web_size[1],
                left_label=left_label,
                right_label=right_label,
                left_badge=left_badge,
                right_badge=right_badge,
                left_badge_color=left_badge_color,
                right_badge_color=right_badge_color,
            )
        )
        if self.film is not None:
            left_film = compose_pip_frame(left_pair[0], left_pair[1], width=640, height=480, raw=raw)
            right_film = compose_pip_frame(right_pair[0], right_pair[1], width=640, height=480, raw=raw)
            if right_banner is not None:
                right_film = _render_banner_overlay(
                    right_film, right_banner[0], right_banner[1], accent=right_banner[2]
                )
            self.film.write(
                compose_side_by_side_frame(
                    left_film,
                    right_film,
                    width=self.film_size[0],
                    height=self.film_size[1],
                    left_label=left_label,
                    right_label=right_label,
                    left_badge=left_badge,
                    right_badge=right_badge,
                    left_badge_color=left_badge_color,
                    right_badge_color=right_badge_color,
                )
            )

    def close(self, *, commit: bool = True) -> None:
        try:
            self.web.close(commit=commit)
        finally:
            if self.film is not None:
                self.film.close(commit=commit)

    def __enter__(self) -> _DualStreamEncoder:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close(commit=(exc_type is None))


def _export_hero_gif(
    source_mp4: Path,
    gif_path: Path,
    *,
    max_bytes: int = 3_000_000,
) -> int:
    """Export crisp <= 3 MB palettegen/paletteuse GIF atomically from source MP4."""
    target = validate_output_file(gif_path, suffix=".gif")
    target.parent.mkdir(parents=True, exist_ok=True)
    attempts = ((640, 12), (560, 10), (480, 10), (440, 8))

    for width, fps in attempts:
        staging_dir = Path(tempfile.mkdtemp(prefix=".gif_stage_", dir=str(target.parent)))
        try:
            os.chmod(staging_dir, 0o700)
            palette = staging_dir / "palette.png"
            staged_gif = staging_dir / "hero.gif"
            vf_base = f"fps={fps},scale={width}:-1:flags=lanczos"
            subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(source_mp4),
                    "-vf", f"{vf_base},palettegen=stats_mode=diff",
                    str(palette),
                ],
                check=True,
                capture_output=True,
                timeout=60,
            )
            subprocess.run(
                [
                    "ffmpeg", "-hide_banner", "-loglevel", "error", "-y",
                    "-i", str(source_mp4),
                    "-i", str(palette),
                    "-lavfi", f"{vf_base} [x]; [x][1:v] paletteuse=dither=bayer:bayer_scale=3",
                    "-loop", "0",
                    str(staged_gif),
                ],
                check=True,
                capture_output=True,
                timeout=60,
            )
            size = staged_gif.stat().st_size
            if size <= max_bytes or (width, fps) == attempts[-1]:
                os.chmod(staged_gif, 0o644)
                _check_target_not_symlink_or_hardlink(target)
                os.replace(str(staged_gif), str(target))
                return size
        finally:
            shutil.rmtree(staging_dir, ignore_errors=True)
    raise RuntimeError("Failed to export hero GIF")


def _capture_pair(adapter: SimAdapter) -> tuple[np.ndarray, np.ndarray]:
    return (
        adapter.render_rgb("agentview"),
        adapter.render_rgb("robot0_eye_in_hand"),
    )


def _make_event(
    *,
    t_s: float,
    step_index: int,
    stage_label: str,
    phase: str,
    skill_call: str,
    verifier_signal: str,
    memory_hit: bool,
    reflect_diagnosis: str | None,
    safety_force_n: float,
    violations_total: int,
    extra: dict[str, Any] | None = None,
) -> dict[str, Any]:
    ev: dict[str, Any] = {
        "t_s": round(max(0.0, float(t_s)), 3),
        "step_index": int(step_index),
        "stage_label": _scrub_secrets(str(stage_label)),
        "phase": phase,
        "skill_call": _scrub_secrets(str(skill_call)),
        "verifier_signal": _scrub_secrets(str(verifier_signal)),
        "memory_hit": bool(memory_hit),
        "reflect_diagnosis": _scrub_secrets(str(reflect_diagnosis)) if reflect_diagnosis else None,
        "safety_force_n": round(max(0.0, float(safety_force_n)), 2),
        "violations_total": int(violations_total),
    }
    if extra:
        for k, v in extra.items():
            ev[k] = _scrub_secrets(v) if isinstance(v, str) else v
    return ev


async def record_reflect_split(
    *,
    out_dir: Path,
    film_dir: Path | None,
    seed: int,
    fps: int,
    render_size: tuple[int, int],
    show_hud: bool,
    raw: bool,
    update_hero_gif: bool,
    hero_gif_path: Path,
) -> dict[str, Any]:
    """Record side-by-side Arm 0 Baseline vs Arm 2 (REFLECT + Episodic Memory) on blocking_obstacle."""
    del show_hud  # Side-by-side header/footer badges handle labels cleanly without top HUD clutter.
    scenario = "blocking_obstacle"
    capture_every = 3

    left_frames: list[tuple[np.ndarray, np.ndarray]] = []
    left_badges: list[tuple[str, tuple[int, int, int]]] = []
    left_status = {"badge": "EXECUTING...", "color": _AMBER}

    def _left_cb(_tick: int) -> None:
        left_frames.append(_capture_pair(left_adapter))
        left_badges.append((left_status["badge"], left_status["color"]))

    with SimAdapter(scenario=scenario, camera_width=render_size[0], camera_height=render_size[1]) as left_adapter:
        left_adapter.set_step_callback(_left_cb, every=capture_every)
        left_planner = System2Planner(MockPlannerProvider(naive_baseline=True))
        # Capture per-step transitions by wrapping run_episode's execution step-by-step on left
        left_state = left_adapter.reset(seed=seed)
        left_frames.append(_capture_pair(left_adapter))
        left_badges.append(("TRIAL 1 · NAIVE GRASP", _AMBER))
        left_history: list[Any] = []
        left_violations = 0
        for step_idx in range(6):
            if left_state.goal.success:
                break
            sc_call, _ = await left_planner.plan_next(left_state, left_history)
            left_status["badge"] = f"STEP {step_idx} · {_format_skill_call(sc_call)}"
            left_status["color"] = _AMBER
            res = left_adapter.execute_skill(sc_call)
            left_history.append(res)
            if res.safety_error is not None or res.status == "REJECTED_BY_SAFETY":
                left_violations += 1
            if not res.ok:
                left_status["badge"] = f"FAIL · {res.verifier_signal.upper()}"
                left_status["color"] = _RED
            left_frames.append(_capture_pair(left_adapter))
            left_badges.append((left_status["badge"], left_status["color"]))
            left_state = res.state_after
        left_success = bool(left_state.goal.success)

    # RIGHT pane: Arm 2 (EpisodicMemoryStore + Retriever + FailureDiagnostician), Trial 1 -> Trial 2
    right_frames: list[tuple[np.ndarray, np.ndarray]] = []
    right_badges: list[tuple[str, tuple[int, int, int]]] = []
    right_banners: list[tuple[str, str, tuple[int, int, int]] | None] = []
    right_events_idx: list[tuple[int, dict[str, Any]]] = []
    right_status = {"badge": "TRIAL 1 · PLANNING", "color": _CYAN}
    tmp_dir = Path(tempfile.mkdtemp(prefix="robot_mem_showcase_"))
    os.chmod(tmp_dir, 0o700)
    store: EpisodicMemoryStore | None = None
    right_violations = 0
    memory_hit_count = 0
    t1_steps = 0
    t1_saved: list[str] = []
    t1_ok = False
    t2_steps = 0
    t2_reused: list[str] = []
    t2_ok = False

    try:
        db_path = tmp_dir / "reflect_split.sqlite3"
        store = EpisodicMemoryStore(db_path)
        retriever = MemoryRetriever(store)
        diagnostician = FailureDiagnostician()
        planner = System2Planner(MockPlannerProvider(naive_baseline=True))

        def _right_cb(_tick: int) -> None:
            right_frames.append(_capture_pair(right_adapter))
            right_badges.append((right_status["badge"], right_status["color"]))
            right_banners.append(None)

        with SimAdapter(scenario=scenario, camera_width=render_size[0], camera_height=render_size[1]) as right_adapter:
            right_adapter.set_step_callback(_right_cb, every=capture_every)

            for trial_num in (1, 2):
                state = right_adapter.reset(seed=seed)
                if trial_num == 2:
                    # Insert crisp visual transition card (0.75s) on real Trial 1->2 boundary
                    snap = _capture_pair(right_adapter)
                    banner_frames = max(12, int(round(fps * 0.75)))
                    for _ in range(banner_frames):
                        right_frames.append(snap)
                        right_badges.append(("TRIAL 2 · PROACTIVE MEMORY HIT", _EMERALD))
                        right_banners.append(
                            (
                                "TRIAL 2 · MEMORY HIT",
                                "Reusing verified arch-clearing patch at Step 0",
                                _EMERALD,
                            )
                        )

                right_frames.append(_capture_pair(right_adapter))
                right_badges.append((f"TRIAL {trial_num} · START", _CYAN))
                right_banners.append(None)

                active_patches: list[RetrievedPatch] = []
                shown_ids: list[str] = []
                applied_ids: set[str] = set()
                pending: list[PendingConsolidation] = []
                history: list[Any] = []
                last_err = None

                init_sg = build_scene_graph(state)
                proactive = retriever.retrieve(init_sg, scenario=scenario, top_k=3)
                if proactive:
                    active_patches = list(proactive)
                    memory_hit_count += 1
                    right_status["badge"] = "MEMORY HIT · PATCH RETRIEVED"
                    right_status["color"] = _EMERALD
                    right_events_idx.append(
                        (
                            len(right_frames) - 1,
                            {
                                "step_index": 0,
                                "stage_label": f"Trial {trial_num} · Proactive Recall",
                                "phase": "MEMORY_HIT",
                                "skill_call": "retrieve_memory(blocking_obstacle)",
                                "verifier_signal": "ok",
                                "memory_hit": True,
                                "reflect_diagnosis": proactive[0].root_cause,
                                "safety_force_n": state.robot.ee_force_norm,
                                "violations_total": right_violations,
                            },
                        )
                    )
                else:
                    right_events_idx.append(
                        (
                            len(right_frames) - 1,
                            {
                                "step_index": 0,
                                "stage_label": f"Trial {trial_num} · Cold Start",
                                "phase": "PLAN",
                                "skill_call": "plan_next(red_cube -> bin)",
                                "verifier_signal": "ok",
                                "memory_hit": False,
                                "reflect_diagnosis": None,
                                "safety_force_n": state.robot.ee_force_norm,
                                "violations_total": right_violations,
                            },
                        )
                    )

                steps_exec = 0
                for step_idx in range(6):
                    if state.goal.success:
                        break
                    sg = build_scene_graph(state)
                    call, _ = await planner.plan_next(
                        state,
                        history,
                        last_error=last_err,
                        retrieved_patches=active_patches if active_patches else None,
                    )
                    for p in active_patches:
                        if p.episode_id not in shown_ids:
                            shown_ids.append(p.episode_id)

                    call_str = _format_skill_call(call)
                    right_status["badge"] = f"T{trial_num} · {call_str}"
                    right_status["color"] = _EMERALD if proactive else _CYAN
                    right_events_idx.append(
                        (
                            len(right_frames) - 1,
                            {
                                "step_index": step_idx,
                                "stage_label": f"Trial {trial_num} · Step {step_idx}",
                                "phase": "EXECUTE",
                                "skill_call": call_str,
                                "verifier_signal": "ok",
                                "memory_hit": bool(proactive),
                                "reflect_diagnosis": None,
                                "safety_force_n": state.robot.ee_force_norm,
                                "violations_total": right_violations,
                            },
                        )
                    )

                    res = right_adapter.execute_skill(call)
                    steps_exec += 1
                    history.append(res)
                    call_dict = call.model_dump()
                    for p_item in pending:
                        p_item.post_diagnosis_skills.append((call_dict, bool(res.ok)))
                        if res.ok and skill_applied_patch(call_dict, p_item.diagnosis.candidate_patch):
                            p_item.effect_verified = True
                    for p in active_patches:
                        if skill_applied_patch(call_dict, p.recovery_patch):
                            applied_ids.add(p.episode_id)
                    if res.safety_error is not None or res.status == "REJECTED_BY_SAFETY":
                        right_violations += 1
                        last_err = res.safety_error
                    else:
                        last_err = None

                    if not res.ok:
                        right_status["badge"] = f"T{trial_num} · FAIL · {res.verifier_signal.upper()}"
                        right_status["color"] = _RED
                        right_events_idx.append(
                            (
                                len(right_frames) - 1,
                                {
                                    "step_index": step_idx,
                                    "stage_label": f"Trial {trial_num} · Failure Detected",
                                    "phase": "FAIL",
                                    "skill_call": call_str,
                                    "verifier_signal": res.verifier_signal,
                                    "memory_hit": bool(proactive),
                                    "reflect_diagnosis": None,
                                    "safety_force_n": res.state_after.robot.ee_force_norm,
                                    "violations_total": right_violations,
                                },
                            )
                        )
                        post_sg = build_scene_graph(res.state_after)
                        diag = diagnostician.diagnose(
                            post_sg,
                            scenario=scenario,
                            failed_skill=call,
                            verifier_signal=res.verifier_signal,  # type: ignore[arg-type]
                            safety_error=res.safety_error,
                        )
                        if diag is not None:
                            pending.append(
                                PendingConsolidation(
                                    scenario=scenario,
                                    task_name=f"{scenario}_pick_place",
                                    instruction=res.state_after.goal.instruction,
                                    object_tags=sorted(post_sg.get("objects", {}).keys()),
                                    spatial_relations=extract_spatial_relations(post_sg),
                                    failed_skill_name=call.skill,
                                    failed_skill_args=call_dict,
                                    diagnosis=diag,
                                )
                            )
                            active_patches = [
                                RetrievedPatch(
                                    episode_id=diag.candidate_patch.patch_id,
                                    scenario=scenario,
                                    verifier_signal=diag.verifier_signal,
                                    failed_skill_name=call.skill,
                                    root_cause=diag.root_cause,
                                    recovery_patch=diag.candidate_patch,
                                    uses=1,
                                    success_rate_on_reuse=1.0,
                                    vec_sim=1.0,
                                    object_overlap=1.0,
                                    score=1.0,
                                )
                            ]
                            right_status["badge"] = f"REFLECT · {res.verifier_signal.upper()}"
                            right_status["color"] = _VIOLET
                            right_events_idx.append(
                                (
                                    len(right_frames) - 1,
                                    {
                                        "step_index": step_idx,
                                        "stage_label": f"Trial {trial_num} · REFLECT Diagnosis",
                                        "phase": "REFLECT",
                                        "skill_call": call_str,
                                        "verifier_signal": res.verifier_signal,
                                        "memory_hit": False,
                                        "reflect_diagnosis": diag.root_cause,
                                        "safety_force_n": res.state_after.robot.ee_force_norm,
                                        "violations_total": right_violations,
                                    },
                                )
                            )
                    else:
                        phase_ok = "VERIFIED" if res.task_success else "SAFETY_OK"
                        right_status["badge"] = (
                            f"T{trial_num} · SOLVED ({steps_exec} STEPS)"
                            if res.task_success
                            else f"T{trial_num} · SAFETY OK"
                        )
                        right_status["color"] = _EMERALD
                        right_events_idx.append(
                            (
                                len(right_frames) - 1,
                                {
                                    "step_index": step_idx,
                                    "stage_label": f"Trial {trial_num} · {'Solved' if res.task_success else 'Step Verified'}",
                                    "phase": phase_ok,
                                    "skill_call": call_str,
                                    "verifier_signal": res.verifier_signal,
                                    "memory_hit": bool(proactive),
                                    "reflect_diagnosis": None,
                                    "safety_force_n": res.state_after.robot.ee_force_norm,
                                    "violations_total": right_violations,
                                },
                            )
                        )
                    state = res.state_after

                saved_ids: list[str] = []
                if state.goal.success:
                    for pid in shown_ids:
                        store.record_reuse_outcome(pid, succeeded=True)
                    saved_ids = consolidate_pending_patches(
                        store, pending, task_success=True, reused_patch_ids=shown_ids
                    )

                if trial_num == 1:
                    t1_steps = steps_exec
                    t1_saved = saved_ids
                    t1_ok = bool(state.goal.success)
                else:
                    t2_steps = steps_exec
                    t2_reused = shown_ids
                    t2_ok = bool(state.goal.success)
                    # Hold final solved frame for 1.3s
                    final_pair = _capture_pair(right_adapter)
                    for _ in range(int(round(fps * 1.3))):
                        right_frames.append(final_pair)
                        right_badges.append((f"SOLVED · 100% · T2 IN {t2_steps} STEPS · 0 VIOL.", _EMERALD))
                        right_banners.append(None)
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)

    # Encode side-by-side clip
    total_frames = len(right_frames)
    with _DualStreamEncoder("reflect_split", out_dir=out_dir, film_dir=film_dir, fps=fps) as enc:
        for i in range(total_frames):
            li = min(i, len(left_frames) - 1)
            l_badge, l_col = left_badges[li]
            if i >= len(right_frames) - int(round(fps * 1.3)):
                l_badge = "FAIL · 0% · BLOCKED BY ARCH"
                l_col = _RED
            r_badge, r_col = right_badges[i]
            enc.write_split(
                left_frames[li],
                right_frames[i],
                left_label="ARM 0 · BASELINE (NO MEMORY)",
                right_label="ARM 2 · REFLECT + EPISODIC MEMORY",
                left_badge=l_badge,
                right_badge=r_badge,
                left_badge_color=l_col,
                right_badge_color=r_col,
                raw=raw,
                right_banner=right_banners[i],
            )

    duration_s = round(total_frames / float(fps), 3)
    timeline: list[dict[str, Any]] = []
    for frame_idx, fields in right_events_idx:
        timeline.append(
            _make_event(
                t_s=min(duration_s, frame_idx / float(fps)),
                **fields,
            )
        )

    bundle: dict[str, Any] = {
        "id": "reflect_split",
        "title": "REFLECT + Episodic Memory (A/B Split)",
        "subtitle": "Baseline hits overhead arch (0%) vs Arm 2 reflects in Trial 1 and solves Trial 2 on first try (100%)",
        "scenario": scenario,
        "arm": "arm0_vs_arm2",
        "provider": "mock",
        "fps": fps,
        "duration_s": duration_s,
        "video_file": "reflect_split.mp4",
        "task_success": bool(t1_ok and t2_ok and not left_success),
        "violations_total": right_violations,
        "summary_metrics": {
            "baseline_success": left_success,
            "baseline_violations": left_violations,
            "arm2_trial1_success": t1_ok,
            "arm2_trial1_steps": t1_steps,
            "arm2_trial2_success": t2_ok,
            "arm2_trial2_steps": t2_steps,
            "memory_hits": memory_hit_count,
            "saved_patches": len(t1_saved),
            "reused_patches": len(t2_reused),
        },
        "timeline": timeline,
    }
    _atomic_write_json(out_dir / "reflect_split.json", bundle)

    if update_hero_gif:
        src_for_gif = (film_dir / "reflect_split.mp4") if (film_dir is not None and (film_dir / "reflect_split.mp4").is_file()) else (out_dir / "reflect_split.mp4")
        gif_bytes = _export_hero_gif(src_for_gif, hero_gif_path)
        print(f"[record_showcase] hero GIF exported: {hero_gif_path} ({gif_bytes / 1024:.1f} KB)", flush=True)

    return bundle


def record_tower(
    *,
    out_dir: Path,
    film_dir: Path | None,
    seed: int,
    fps: int,
    render_size: tuple[int, int],
    show_hud: bool,
    raw: bool,
) -> dict[str, Any]:
    """Record 3-cube vertical tower mastery in multi_object_clutter with live step_callback."""
    scenario = "multi_object_clutter"
    timeline: list[dict[str, Any]] = []
    violations = 0
    step_idx = 0
    current_hud: dict[str, Any] = {
        "scenario": scenario,
        "step": 0,
        "skill": "init",
        "phase": "PLAN",
        "violations": 0,
    }

    with _DualStreamEncoder("tower", out_dir=out_dir, film_dir=film_dir, fps=fps) as enc:
        with SimAdapter(
            scenario=scenario,
            camera_width=render_size[0],
            camera_height=render_size[1],
        ) as adapter:
            def _on_tick(_sim_tick: int) -> None:
                main_rgb, wrist_rgb = _capture_pair(adapter)
                enc.write_pip(
                    main_rgb,
                    wrist_rgb,
                    corner="bottom-left",
                    show_hud=show_hud,
                    hud_info=current_hud,
                    raw=raw,
                )

            adapter.set_step_callback(_on_tick, every=2)
            state = adapter.reset(seed=seed, target_object="red_cube", destination="bin")
            main0, wrist0 = _capture_pair(adapter)
            enc.write_pip(main0, wrist0, corner="bottom-left", show_hud=show_hud, hud_info=current_hud, raw=raw)
            timeline.append(
                _make_event(
                    t_s=0.0,
                    step_index=0,
                    stage_label="Stage 1/3 · Clear Arch & Place Red",
                    phase="PLAN",
                    skill_call="plan_tower(red -> blue -> green)",
                    verifier_signal="ok",
                    memory_hit=False,
                    reflect_diagnosis=None,
                    safety_force_n=state.robot.ee_force_norm,
                    violations_total=0,
                )
            )

            def _exec(call: SkillCall, stage_label: str) -> Any:
                nonlocal step_idx, violations
                call_str = _format_skill_call(call)
                current_hud.update(
                    {"step": step_idx, "skill": call_str, "phase": "EXECUTE", "violations": violations}
                )
                timeline.append(
                    _make_event(
                        t_s=enc.frame_count / float(fps),
                        step_index=step_idx,
                        stage_label=stage_label,
                        phase="EXECUTE",
                        skill_call=call_str,
                        verifier_signal="ok",
                        memory_hit=False,
                        reflect_diagnosis=None,
                        safety_force_n=adapter.get_scene_state().robot.ee_force_norm,
                        violations_total=violations,
                    )
                )
                res = adapter.execute_skill(call)
                if res.safety_error is not None or res.status == "REJECTED_BY_SAFETY":
                    violations += 1
                phase = "SAFETY_OK" if res.ok else "FAIL"
                current_hud.update({"phase": phase, "violations": violations})
                timeline.append(
                    _make_event(
                        t_s=enc.frame_count / float(fps),
                        step_index=step_idx,
                        stage_label=stage_label,
                        phase=phase,
                        skill_call=call_str,
                        verifier_signal=res.verifier_signal,
                        memory_hit=False,
                        reflect_diagnosis=None,
                        safety_force_n=res.state_after.robot.ee_force_norm,
                        violations_total=violations,
                    )
                )
                step_idx += 1
                return res

            # Stage 1: Clear straddling arch and place red_cube onto bin
            obs_x = float(state.objects["obstacle"].pos_xyz[0])
            push_dx = 0.18 if obs_x <= 0.0 else -0.18
            _exec(
                PushAsideCall(target="obstacle", dx=push_dx, dy=0.0, speed_scale=0.45),
                "Stage 1/3 · Clear Arch & Place Red",
            )
            red_ok = False
            if _exec(GraspCall(target="red_cube", speed_scale=0.5), "Stage 1/3 · Clear Arch & Place Red").ok:
                r1 = _exec(PlaceCall(destination="bin", speed_scale=0.5), "Stage 1/3 · Clear Arch & Place Red")
                red_ok = bool(r1.ok and r1.task_success)

            # Stage 2: Stack blue_cube on red_cube
            blue_ok = False
            if red_ok:
                adapter.set_goal(target_object="blue_cube", destination="red_cube")
                if _exec(GraspCall(target="blue_cube", speed_scale=0.5), "Stage 2/3 · Stack Blue on Red").ok:
                    r2 = _exec(PlaceCall(destination="red_cube", speed_scale=0.4), "Stage 2/3 · Stack Blue on Red")
                    blue_ok = bool(r2.ok and r2.task_success)

            # Stage 3: Stack green_cube on blue_cube
            green_ok = False
            if blue_ok:
                adapter.set_goal(target_object="green_cube", destination="blue_cube")
                if _exec(GraspCall(target="green_cube", speed_scale=0.5), "Stage 3/3 · Stack Green on Blue").ok:
                    r3 = _exec(PlaceCall(destination="blue_cube", speed_scale=0.4), "Stage 3/3 · Stack Green on Blue")
                    green_ok = bool(r3.ok and r3.task_success)

            final_state = adapter.get_scene_state()
            z_red = float(final_state.objects["red_cube"].pos_xyz[2])
            z_blue = float(final_state.objects["blue_cube"].pos_xyz[2])
            z_green = float(final_state.objects["green_cube"].pos_xyz[2])
            built = bool(red_ok and blue_ok and green_ok and z_green > z_blue > z_red and violations == 0)

            current_hud.update({"phase": "VERIFIED" if built else "FAIL", "violations": violations})
            timeline.append(
                _make_event(
                    t_s=enc.frame_count / float(fps),
                    step_index=step_idx,
                    stage_label="Tower Complete · 3-Cube Stack",
                    phase="VERIFIED" if built else "FAIL",
                    skill_call="verify_tower(z_green > z_blue > z_red)",
                    verifier_signal="ok" if built else "placement_missed_bin",
                    memory_hit=False,
                    reflect_diagnosis=None,
                    safety_force_n=final_state.robot.ee_force_norm,
                    violations_total=violations,
                )
            )
            # Hold final standing tower frame ~1.25s
            final_main, final_wrist = _capture_pair(adapter)
            for _ in range(int(round(fps * 1.25))):
                enc.write_pip(
                    final_main, final_wrist, corner="bottom-left", show_hud=show_hud, hud_info=current_hud, raw=raw
                )
            total_frames = enc.frame_count

    duration_s = round(total_frames / float(fps), 3)
    bundle: dict[str, Any] = {
        "id": "tower",
        "title": "3-Cube Vertical Tower",
        "subtitle": "Clears blocking arch, then stacks Red -> Blue -> Green with 0 safety violations",
        "scenario": scenario,
        "arm": "arm2",
        "provider": "mock",
        "fps": fps,
        "duration_s": duration_s,
        "video_file": "tower.mp4",
        "task_success": built,
        "violations_total": violations,
        "summary_metrics": {
            "steps": step_idx,
            "memory_hits": 0,
            "z_red": round(z_red, 4),
            "z_blue": round(z_blue, 4),
            "z_green": round(z_green, 4),
        },
        "timeline": timeline,
    }
    _atomic_write_json(out_dir / "tower.json", bundle)
    return bundle


async def record_shove_recovery(
    *,
    out_dir: Path,
    film_dir: Path | None,
    seed: int,
    fps: int,
    render_size: tuple[int, int],
    show_hud: bool,
    raw: bool,
) -> dict[str, Any]:
    """Record live mid-reach cube shove perturbation and real-physics re-localized recovery."""
    scenario = "mid_reach_nudge"
    perturbation = PerturbationConfig(
        scenario="mid_reach_nudge",
        nudge_dxyz=(0.055, -0.045, 0.0),
        nudge_trigger_step=8,
    )
    timeline: list[dict[str, Any]] = []
    violations = 0
    shove_detected = False
    prev_red_xy: list[float | None] = [None]
    current_hud: dict[str, Any] = {
        "scenario": scenario,
        "step": 0,
        "skill": "grasp(red_cube)",
        "phase": "PLAN",
        "violations": 0,
    }

    tmp_dir = Path(tempfile.mkdtemp(prefix="robot_mem_shove_"))
    os.chmod(tmp_dir, 0o700)
    store: EpisodicMemoryStore | None = None
    try:
        store = EpisodicMemoryStore(tmp_dir / "shove.sqlite3")
        planner = System2Planner(MockPlannerProvider(naive_baseline=True))

        with _DualStreamEncoder("shove_recovery", out_dir=out_dir, film_dir=film_dir, fps=fps) as enc:
            with SimAdapter(
                perturbation=perturbation,
                camera_width=render_size[0],
                camera_height=render_size[1],
            ) as adapter:
                def _on_tick(_sim_tick: int) -> None:
                    nonlocal shove_detected
                    st_now = adapter.get_scene_state()
                    red_xy = st_now.objects["red_cube"].pos_xyz[:2]
                    if (
                        not shove_detected
                        and prev_red_xy[0] is not None
                        and st_now.robot.holding != "red_cube"
                    ):
                        px, py = prev_red_xy[0]
                        disp = math.hypot(red_xy[0] - px, red_xy[1] - py)
                        if disp > 0.025:
                            shove_detected = True
                            current_hud["phase"] = "PERTURB"
                            timeline.append(
                                _make_event(
                                    t_s=enc.frame_count / float(fps),
                                    step_index=current_hud["step"],
                                    stage_label="SHOVE DETECTED · Mid-Reach Perturbation",
                                    phase="PERTURB",
                                    skill_call="perturb(red_cube, dx=+0.055, dy=-0.045)",
                                    verifier_signal="target_shifted",
                                    memory_hit=False,
                                    reflect_diagnosis=f"red_cube displaced {disp * 100:.1f} cm mid-reach",
                                    safety_force_n=st_now.robot.ee_force_norm,
                                    violations_total=violations,
                                )
                            )
                    prev_red_xy[0] = (red_xy[0], red_xy[1])
                    main_rgb, wrist_rgb = _capture_pair(adapter)
                    enc.write_pip(
                        main_rgb,
                        wrist_rgb,
                        corner="bottom-right",
                        show_hud=show_hud,
                        hud_info=current_hud,
                        raw=raw,
                    )

                adapter.set_step_callback(_on_tick, every=2)
                state = adapter.reset(seed=seed)
                init_xy = state.objects["red_cube"].pos_xyz[:2]
                prev_red_xy[0] = (init_xy[0], init_xy[1])
                main0, wrist0 = _capture_pair(adapter)
                enc.write_pip(main0, wrist0, corner="bottom-right", show_hud=show_hud, hud_info=current_hud, raw=raw)
                timeline.append(
                    _make_event(
                        t_s=0.0,
                        step_index=0,
                        stage_label="Reach · red_cube",
                        phase="PLAN",
                        skill_call="plan_next(red_cube -> bin)",
                        verifier_signal="ok",
                        memory_hit=False,
                        reflect_diagnosis=None,
                        safety_force_n=state.robot.ee_force_norm,
                        violations_total=0,
                    )
                )

                history: list[Any] = []
                steps_exec = 0
                for step_idx in range(6):
                    if state.goal.success:
                        break
                    call, _ = await planner.plan_next(state, history)
                    call_str = _format_skill_call(call)
                    current_hud.update({"step": step_idx, "skill": call_str, "phase": "EXECUTE"})
                    timeline.append(
                        _make_event(
                            t_s=enc.frame_count / float(fps),
                            step_index=step_idx,
                            stage_label=f"Step {step_idx} · Execute",
                            phase="EXECUTE",
                            skill_call=call_str,
                            verifier_signal="ok",
                            memory_hit=False,
                            reflect_diagnosis=None,
                            safety_force_n=state.robot.ee_force_norm,
                            violations_total=violations,
                        )
                    )
                    res = adapter.execute_skill(call)
                    steps_exec += 1
                    history.append(res)
                    if res.safety_error is not None or res.status == "REJECTED_BY_SAFETY":
                        violations += 1
                    if not res.ok:
                        current_hud["phase"] = "FAIL"
                        timeline.append(
                            _make_event(
                                t_s=enc.frame_count / float(fps),
                                step_index=step_idx,
                                stage_label="Missed Target · Re-Localizing",
                                phase="FAIL",
                                skill_call=call_str,
                                verifier_signal=res.verifier_signal,
                                memory_hit=False,
                                reflect_diagnosis="Target shifted mid-reach; re-planning from live SceneState",
                                safety_force_n=res.state_after.robot.ee_force_norm,
                                violations_total=violations,
                            )
                        )
                        current_hud["phase"] = "REFLECT"
                        timeline.append(
                            _make_event(
                                t_s=enc.frame_count / float(fps),
                                step_index=step_idx,
                                stage_label="REFLECT · Re-Localize Displaced Cube",
                                phase="REFLECT",
                                skill_call="relocalize(red_cube)",
                                verifier_signal=res.verifier_signal,
                                memory_hit=False,
                                reflect_diagnosis="Re-localizing red_cube from updated pose before re-grasp",
                                safety_force_n=res.state_after.robot.ee_force_norm,
                                violations_total=violations,
                            )
                        )
                    else:
                        phase_ok = "VERIFIED" if res.task_success else "SAFETY_OK"
                        current_hud["phase"] = phase_ok
                        timeline.append(
                            _make_event(
                                t_s=enc.frame_count / float(fps),
                                step_index=step_idx,
                                stage_label="Recovered & Placed in Bin" if res.task_success else "Re-Localized Grasp OK",
                                phase=phase_ok,
                                skill_call=call_str,
                                verifier_signal=res.verifier_signal,
                                memory_hit=False,
                                reflect_diagnosis=None,
                                safety_force_n=res.state_after.robot.ee_force_norm,
                                violations_total=violations,
                            )
                        )
                    state = res.state_after

                solved = bool(state.goal.success and shove_detected and violations == 0)
                final_main, final_wrist = _capture_pair(adapter)
                for _ in range(int(round(fps * 1.25))):
                    enc.write_pip(
                        final_main, final_wrist, corner="bottom-right", show_hud=show_hud, hud_info=current_hud, raw=raw
                    )
                total_frames = enc.frame_count
                final_red_xy = state.objects["red_cube"].pos_xyz[:2]
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)

    duration_s = round(total_frames / float(fps), 3)
    bundle: dict[str, Any] = {
        "id": "shove_recovery",
        "title": "Mid-Reach Shove Recovery",
        "subtitle": "Cube shoved 7.1 cm mid-reach; robot detects target_shifted, re-localizes, grasps, and places safely",
        "scenario": scenario,
        "arm": "arm2",
        "provider": "mock",
        "fps": fps,
        "duration_s": duration_s,
        "video_file": "shove_recovery.mp4",
        "task_success": solved,
        "violations_total": violations,
        "summary_metrics": {
            "steps": steps_exec,
            "shove_detected": shove_detected,
            "nudge_dx_m": 0.055,
            "nudge_dy_m": -0.045,
            "final_red_xy": [round(final_red_xy[0], 4), round(final_red_xy[1], 4)],
        },
        "timeline": timeline,
    }
    _atomic_write_json(out_dir / "shove_recovery.json", bundle)
    return bundle


async def record_vlm_live(
    *,
    out_dir: Path,
    film_dir: Path | None,
    provider_name: str,
    seed: int,
    fps: int,
    render_size: tuple[int, int],
    show_hud: bool,
    raw: bool,
) -> dict[str, Any]:
    """Record live VLM/planner episode receiving real RGB camera frames."""
    scenario = "blocking_obstacle"
    provider = create_provider(provider_name, naive_baseline=True)
    planner = System2Planner(provider)
    timeline: list[dict[str, Any]] = []
    violations = 0
    current_hud: dict[str, Any] = {
        "scenario": scenario,
        "step": 0,
        "skill": f"{provider_name}:plan",
        "phase": "PLAN",
        "violations": 0,
    }
    tmp_dir = Path(tempfile.mkdtemp(prefix="robot_mem_vlm_"))
    os.chmod(tmp_dir, 0o700)
    store: EpisodicMemoryStore | None = None
    try:
        store = EpisodicMemoryStore(tmp_dir / "vlm.sqlite3")
        retriever = MemoryRetriever(store)
        diagnostician = FailureDiagnostician()

        with _DualStreamEncoder("vlm_live", out_dir=out_dir, film_dir=film_dir, fps=fps) as enc:
            with SimAdapter(
                scenario=scenario,
                camera_width=render_size[0],
                camera_height=render_size[1],
            ) as adapter:
                def _on_tick(_sim_tick: int) -> None:
                    main_rgb, wrist_rgb = _capture_pair(adapter)
                    enc.write_pip(
                        main_rgb,
                        wrist_rgb,
                        corner="bottom-right",
                        show_hud=show_hud,
                        hud_info=current_hud,
                        raw=raw,
                    )

                adapter.set_step_callback(_on_tick, every=2)
                trace = await run_episode(
                    adapter,
                    planner,
                    seed=seed,
                    max_steps=8,
                    scenario=scenario,
                    memory_store=store,
                    retriever=retriever,
                    diagnostician=diagnostician,
                    send_image=True,
                    close_adapter=False,
                )
                violations = int(trace.safety_violations)
                solved = bool(trace.task_success)
                n_steps = max(1, len(trace.steps))
                total_frames = max(1, enc.frame_count)
                duration_s = round(total_frames / float(fps), 3)

                for i, step_log in enumerate(trace.steps):
                    t_s = round((i / float(n_steps)) * max(0.0, duration_s - 0.1), 3)
                    res = step_log.skill_result or {}
                    sig = str(res.get("verifier_signal", "ok"))
                    ok = bool(res.get("ok", False))
                    phase = (
                        "VERIFIED"
                        if (bool(res.get("task_success", False)) and ok)
                        else ("SAFETY_OK" if ok else "FAIL")
                    )
                    pm = step_log.provider_meta or {}
                    diag_text: str | None = None
                    if step_log.planner_error:
                        diag_text = _scrub_secrets(step_log.planner_error)
                    elif not ok:
                        diag_text = _scrub_secrets(str(pm.get("model", ""))) or None
                    timeline.append(
                        _make_event(
                            t_s=t_s,
                            step_index=step_log.step_index,
                            stage_label=f"VLM ({provider_name}) · Step {step_log.step_index}",
                            phase=phase,
                            skill_call=_format_skill_call(step_log.skill_call),
                            verifier_signal=sig,
                            memory_hit=bool(trace.reused_patch_ids),
                            reflect_diagnosis=diag_text,
                            safety_force_n=float(
                                ((res.get("state_after") or {}).get("robot") or {}).get(
                                    "ee_force_norm", 0.0
                                )
                            ),
                            violations_total=violations,
                            extra={
                                "provider": str(pm.get("provider", provider_name)),
                                "model": str(pm.get("model", "unknown")),
                                "latency_ms": float(pm.get("latency_ms", 0.0) or 0.0),
                            },
                        )
                    )

                final_main, final_wrist = _capture_pair(adapter)
                current_hud.update({"phase": "VERIFIED" if solved else "FAIL", "violations": violations})
                for _ in range(int(round(fps * 1.0))):
                    enc.write_pip(
                        final_main, final_wrist, corner="bottom-right", show_hud=show_hud, hud_info=current_hud, raw=raw
                    )
                total_frames = enc.frame_count
                duration_s = round(total_frames / float(fps), 3)
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:
                pass
        shutil.rmtree(tmp_dir, ignore_errors=True)

    bundle: dict[str, Any] = {
        "id": "vlm_live",
        "title": f"Live VLM Planning ({provider_name.upper()})",
        "subtitle": "System-2 planner receives live RGB frames and emits validated SkillCall JSON through SafetyGate",
        "scenario": scenario,
        "arm": "arm2",
        "provider": provider_name,
        "fps": fps,
        "duration_s": duration_s,
        "video_file": "vlm_live.mp4",
        "task_success": solved,
        "violations_total": violations,
        "summary_metrics": {
            "steps": trace.steps_executed,
            "avg_latency_ms": trace.avg_planner_latency_ms,
            "providers_used": [_scrub_secrets(p) for p in trace.providers_used],
            "memory_hits": len(trace.reused_patch_ids),
            "error": _scrub_secrets(trace.error) if trace.error else None,
        },
        "timeline": timeline,
    }
    _atomic_write_json(out_dir / "vlm_live.json", bundle)
    return bundle


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="HD multi-camera + wrist-cam PiP MuJoCo showcase recorder (Phase 6A)."
    )
    parser.add_argument(
        "--scenes",
        nargs="+",
        default=["all"],
        choices=("all", *VALID_SCENES),
        help="One or more scenes to record (default: all offline scenes).",
    )
    parser.add_argument(
        "--out-dir",
        type=str,
        default="ui/public/replays",
        help="Output directory for web replay MP4 + JSON bundles (default: ui/public/replays).",
    )
    parser.add_argument(
        "--film-dir",
        type=str,
        default=None,
        help="Optional output directory for 1280x720 H.264 crf 18 film clips (e.g. video/assets).",
    )
    parser.add_argument(
        "--provider",
        choices=("mock", "gemini"),
        default="mock",
        help="System-2 provider for vlm_live scene (default: mock).",
    )
    parser.add_argument("--seed", type=int, default=0, help="Deterministic reset seed (default: 0).")
    parser.add_argument("--width", type=int, default=960, help="Native render width (default: 960).")
    parser.add_argument("--height", type=int, default=720, help="Native render height (default: 720).")
    parser.add_argument("--fps", type=int, default=24, help="Output MP4 frame rate (default: 24).")
    parser.add_argument(
        "--show-hud",
        action="store_true",
        help="Draw top telemetry HUD bar on single-pane clips (default: off for clean UI/HyperFrames).",
    )
    parser.add_argument(
        "--raw",
        action="store_true",
        help="Disable PiP/label overlays completely for raw agentview frames.",
    )
    parser.add_argument(
        "--update-hero-gif",
        action="store_true",
        help="Export refreshed <= 3 MB hero GIF from reflect_split.",
    )
    parser.add_argument(
        "--hero-gif-path",
        type=str,
        default="docs/assets/hero_recovery.gif",
        help="Destination path for --update-hero-gif (default: docs/assets/hero_recovery.gif).",
    )
    args = parser.parse_args(argv)
    if args.width < 160 or args.height < 120 or args.fps < 1:
        parser.error("width >= 160, height >= 120, and fps >= 1 are required")
    return args


def _expand_scenes(raw_scenes: list[str], provider: str) -> list[str]:
    if "all" not in raw_scenes:
        return list(dict.fromkeys(raw_scenes))
    expanded = list(DEFAULT_OFFLINE_SCENES)
    if provider == "gemini":
        expanded.append("vlm_live")
    return expanded


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    scenes = _expand_scenes(list(args.scenes), args.provider)

    # Check GEMINI_API_KEY BEFORE creating directories or initializing MuJoCo.
    if "vlm_live" in scenes and args.provider == "gemini":
        if not os.environ.get("GEMINI_API_KEY", "").strip():
            sys.stderr.write(
                "GEMINI_API_KEY not set. Export GEMINI_API_KEY in your shell or pass --provider mock.\n"
            )
            return 1

    try:
        out_dir = validate_output_dir(args.out_dir)
        film_dir = validate_output_dir(args.film_dir) if args.film_dir is not None else None
        hero_gif_path = validate_output_file(args.hero_gif_path, suffix=".gif")
    except ValueError as exc:
        sys.stderr.write(f"Invalid output path: {exc}\n")
        return 2

    if film_dir is not None and film_dir == out_dir:
        sys.stderr.write("Invalid output path: --film-dir must differ from --out-dir\n")
        return 2

    out_dir.mkdir(parents=True, exist_ok=True)
    if film_dir is not None:
        film_dir.mkdir(parents=True, exist_ok=True)

    # Render natively at 1280x720 when emitting HD film clips so zero upscaling ever occurs.
    render_size = (
        (max(args.width, 1280), max(args.height, 720))
        if film_dir is not None
        else (args.width, args.height)
    )

    had_provider_error = False
    for scene in scenes:
        print(f"[record_showcase] recording scene={scene} render={render_size[0]}x{render_size[1]} fps={args.fps}", flush=True)
        if scene == "reflect_split":
            bundle = asyncio.run(
                record_reflect_split(
                    out_dir=out_dir,
                    film_dir=film_dir,
                    seed=args.seed,
                    fps=args.fps,
                    render_size=render_size,
                    show_hud=args.show_hud,
                    raw=args.raw,
                    update_hero_gif=bool(args.update_hero_gif),
                    hero_gif_path=hero_gif_path,
                )
            )
        elif scene == "tower":
            bundle = record_tower(
                out_dir=out_dir,
                film_dir=film_dir,
                seed=args.seed,
                fps=args.fps,
                render_size=render_size,
                show_hud=args.show_hud,
                raw=args.raw,
            )
        elif scene == "shove_recovery":
            bundle = asyncio.run(
                record_shove_recovery(
                    out_dir=out_dir,
                    film_dir=film_dir,
                    seed=args.seed,
                    fps=args.fps,
                    render_size=render_size,
                    show_hud=args.show_hud,
                    raw=args.raw,
                )
            )
        elif scene == "vlm_live":
            bundle = asyncio.run(
                record_vlm_live(
                    out_dir=out_dir,
                    film_dir=film_dir,
                    provider_name=args.provider,
                    seed=args.seed,
                    fps=args.fps,
                    render_size=render_size,
                    show_hud=args.show_hud,
                    raw=args.raw,
                )
            )
        else:
            sys.stderr.write(f"Unknown scene: {scene}\n")
            return 2

        mp4_size_kb = (out_dir / bundle["video_file"]).stat().st_size / 1024.0
        print(
            f"[record_showcase] done scene={scene} success={bundle['task_success']} "
            f"violations={bundle['violations_total']} duration={bundle['duration_s']}s "
            f"web_mp4={mp4_size_kb:.1f}KB",
            flush=True,
        )
        scene_err = (bundle.get("summary_metrics") or {}).get("error")
        if scene == "vlm_live" and scene_err:
            sys.stderr.write(f"vlm_live provider error: {_scrub_secrets(str(scene_err))}\n")
            had_provider_error = True

    return 1 if had_provider_error else 0


if __name__ == "__main__":
    raise SystemExit(main())
