"""Interactive 3D demo for Module 1 Panda pick-and-place under macOS mjpython.

Launch on macOS with:
    .venv/bin/mjpython scripts/demo_m1.py
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from robot_mem.contracts import GraspCall, PlaceCall  # noqa: E402
from robot_mem.sim import SimAdapter  # noqa: E402


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Interactive M1 Panda pick-and-place 3D demo.")
    parser.add_argument("--seed", type=int, default=0, help="Starting random seed (default: 0).")
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=0,
        help="Stop after N episodes (0 = loop until viewer window is closed).",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help="Optional wall-clock timeout in seconds (0 = unlimited).",
    )
    parser.add_argument(
        "--speed",
        type=float,
        default=0.45,
        help="OSC speed scale in [0.1, 1.0] (default: 0.45).",
    )
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    start_time = time.monotonic()
    episode = 0
    seed = args.seed

    with SimAdapter(viewer=True, viewer_realtime=True) as adapter:
        while adapter.is_viewer_running():
            if args.max_episodes > 0 and episode >= args.max_episodes:
                break
            if args.max_seconds > 0.0 and (time.monotonic() - start_time) >= args.max_seconds:
                break

            adapter.reset(seed=seed)
            if not adapter.is_viewer_running():
                break

            r_grasp = adapter.execute_skill(GraspCall(target="red_cube", speed_scale=args.speed))
            if not adapter.is_viewer_running():
                break
            if args.max_seconds > 0.0 and (time.monotonic() - start_time) >= args.max_seconds:
                break

            r_place = (
                adapter.execute_skill(PlaceCall(destination="bin", speed_scale=args.speed))
                if r_grasp.ok
                else None
            )
            ok = bool(r_place and r_place.task_success)
            print(
                f"[demo_m1] episode={episode} seed={seed} "
                f"grasp={r_grasp.status}({r_grasp.steps_taken}) "
                f"place={r_place.status if r_place else 'SKIPPED'}({r_place.steps_taken if r_place else 0}) "
                f"task_success={ok}",
                flush=True,
            )

            episode += 1
            seed += 1

            # Pause briefly so user can observe the placed cube before next episode
            pause_end = time.monotonic() + 0.6
            while adapter.is_viewer_running() and time.monotonic() < pause_end:
                if args.max_seconds > 0.0 and (time.monotonic() - start_time) >= args.max_seconds:
                    break
                time.sleep(0.05)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
