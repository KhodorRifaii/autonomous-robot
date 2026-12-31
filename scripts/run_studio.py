#!/usr/bin/env python3
"""Launch the security-hardened Mission Control Studio backend on localhost.

Usage:
    env -u MUJOCO_GL PYTHONPATH=src .venv/bin/python scripts/run_studio.py --port 8765
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Sequence
from pathlib import Path

if sys.platform.startswith("linux"):
    os.environ.setdefault("MUJOCO_GL", "egl")

_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC_DIR = _REPO_ROOT / "src"
if _SRC_DIR.is_dir() and str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from robot_mem.sim import configure_mujoco_gl  # noqa: E402

configure_mujoco_gl()

import uvicorn  # noqa: E402

from robot_mem.studio.server import ALL_SCENARIOS, create_studio_app  # noqa: E402

_ALLOWED_HOSTS: frozenset[str] = frozenset({"127.0.0.1", "localhost", "::1"})


def _valid_port(raw: str) -> int:
    try:
        port = int(raw)
    except ValueError as exc:
        raise argparse.ArgumentTypeError(f"Expected integer port, got {raw!r}") from exc
    if not (1024 <= port <= 65535):
        raise argparse.ArgumentTypeError(f"Port must be in 1024..65535, got {port}")
    return port


def _valid_host(raw: str) -> str:
    host = raw.strip().lower()
    if host not in _ALLOWED_HOSTS:
        raise argparse.ArgumentTypeError(
            f"Refusing non-localhost bind host {raw!r}; allowed: 127.0.0.1, localhost, ::1"
        )
    return host


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="run_studio.py",
        description="Run the localhost-only Mission Control Studio FastAPI + WebSocket server.",
    )
    parser.add_argument(
        "--host",
        type=_valid_host,
        default="127.0.0.1",
        help="Loopback bind host (default: 127.0.0.1; non-localhost refused).",
    )
    parser.add_argument(
        "--port",
        type=_valid_port,
        default=8765,
        help="Localhost TCP port in 1024..65535 (default: 8765).",
    )
    parser.add_argument(
        "--scenario",
        choices=ALL_SCENARIOS,
        default="blocking_obstacle",
        help="Initial tabletop scenario (default: blocking_obstacle).",
    )
    parser.add_argument(
        "--db-path",
        default=None,
        help="Optional SQLite episodic memory DB path.",
    )
    parser.add_argument(
        "--ablation-dir",
        default=None,
        help="Optional directory for Phase 3 ablation summary/CSV/PNG artifacts.",
    )
    parser.add_argument(
        "--policy-path",
        default=None,
        help="Optional local M4 residual RL policy bundle directory for arm3.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    app = create_studio_app(
        port=args.port,
        default_scenario=args.scenario,
        db_path=args.db_path,
        ablation_dir=args.ablation_dir,
        policy_path=args.policy_path,
        allow_testserver=False,
    )
    uvicorn.run(app, host=args.host, port=args.port, workers=1, log_level="info")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
