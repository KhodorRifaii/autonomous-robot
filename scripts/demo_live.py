"""Interactive 3D & headless learning showcase for the Autonomous Robot.

Launch interactively on macOS with:
    .venv/bin/mjpython scripts/demo_live.py --mode learning
    .venv/bin/mjpython scripts/demo_live.py --mode clutter

Run headlessly for automated verification with:
    env -u MUJOCO_GL PYTHONPATH=src .venv/bin/python scripts/demo_live.py --headless --mode learning --max-episodes 2 --max-seconds 60
    env -u MUJOCO_GL PYTHONPATH=src .venv/bin/python scripts/demo_live.py --headless --mode clutter --max-episodes 1 --max-seconds 60
"""

from __future__ import annotations

import argparse
import asyncio
import math
import os
import shutil
import sys
import tempfile
import time
from pathlib import Path
from typing import Any

_REPO_ROOT = Path(__file__).resolve().parent.parent
_SRC_DIR = _REPO_ROOT / "src"
if str(_SRC_DIR) not in sys.path:
    sys.path.insert(0, str(_SRC_DIR))

from robot_mem.contracts import GraspCall, PlaceCall, PushAsideCall, ScenarioName  # noqa: E402
from robot_mem.memory import (  # noqa: E402
    EpisodicMemoryStore,
    FailureDiagnostician,
    MemoryRetriever,
    validate_db_path,
)
from robot_mem.planner.providers import MockPlannerProvider  # noqa: E402
from robot_mem.planner.system2 import EpisodeTrace, System2Planner, run_episode  # noqa: E402
from robot_mem.sim import SimAdapter  # noqa: E402

_LEARNING_SCENARIOS: tuple[ScenarioName, ...] = ("blocking_obstacle", "slippery_grasp")


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Live 3D & headless learning showcase (Phase 5A)."
    )
    parser.add_argument(
        "--mode",
        choices=("learning", "clutter", "tower"),
        default="learning",
        help=(
            "Showcase mode: 'learning' (Trial 1 vs Trial 2 memory), "
            "'clutter' (multi-object sort), or 'tower' (3-cube vertical stacking)."
        ),
    )
    parser.add_argument("--seed", type=int, default=0, help="Starting random seed (default: 0).")
    parser.add_argument(
        "--max-episodes",
        type=int,
        default=0,
        help="Stop after N episodes (0 = run until viewer closes, or one full cycle in headless).",
    )
    parser.add_argument(
        "--max-seconds",
        type=float,
        default=0.0,
        help="Optional wall-clock timeout in seconds (0 = unlimited).",
    )
    parser.add_argument(
        "--headless",
        action="store_true",
        help="Run headless without opening an interactive 3D viewer window.",
    )
    parser.add_argument(
        "--db-path",
        type=str,
        default=None,
        help="Optional SQLite episodic memory DB path (default: secure temp dir cleaned on exit).",
    )
    args = parser.parse_args(argv)
    if args.max_episodes < 0:
        parser.error(f"--max-episodes must be >= 0, got {args.max_episodes}")
    if not math.isfinite(args.max_seconds) or args.max_seconds < 0.0:
        parser.error(f"--max-seconds must be a finite number >= 0.0, got {args.max_seconds}")
    return args


def _timed_out(start_time: float, max_seconds: float) -> bool:
    return max_seconds > 0.0 and (time.monotonic() - start_time) >= max_seconds


def _print_banner(
    *,
    scenario: str,
    trial: int,
    step: int,
    skill: str,
    safety: str,
    verifier: str,
    memory: str,
) -> None:
    print(
        f"[demo_live] scenario={scenario} trial={trial} step={step} "
        f"skill={skill} safety={safety} verifier={verifier} memory={memory}",
        flush=True,
    )


def _print_trace_steps(trace: EpisodeTrace, *, scenario: str, trial: int) -> None:
    reused = len(trace.reused_patch_ids)
    saved = len(trace.consolidated_patch_ids)
    for step_entry in trace.steps:
        skill_name = "none"
        if isinstance(step_entry.skill_call, dict):
            skill_name = str(step_entry.skill_call.get("skill", "unknown"))
        res = step_entry.skill_result or {}
        safety_err = res.get("safety_error")
        status = str(res.get("status", "UNKNOWN"))
        safety_str = "OK" if (safety_err is None and status != "REJECTED_BY_SAFETY") else "BLOCKED"
        verifier_sig = str(res.get("verifier_signal", "unknown"))
        mem_str = f"reused={reused},saved={saved}"
        _print_banner(
            scenario=scenario,
            trial=trial,
            step=step_entry.step_index,
            skill=skill_name,
            safety=safety_str,
            verifier=verifier_sig,
            memory=mem_str,
        )
    print(
        f"[demo_live] summary scenario={scenario} trial={trial} "
        f"success={trace.task_success} first_try={trace.first_try_success} "
        f"steps={trace.steps_executed} reused={reused} saved={saved}",
        flush=True,
    )


def _pause_if_interactive(
    adapter: SimAdapter,
    *,
    headless: bool,
    seconds: float,
    start_time: float,
    max_seconds: float,
) -> None:
    if headless or seconds <= 0.0:
        return
    pause_end = time.monotonic() + seconds
    while adapter.is_viewer_running() and time.monotonic() < pause_end:
        if _timed_out(start_time, max_seconds):
            break
        time.sleep(0.05)


async def _run_learning_mode(args: argparse.Namespace) -> int:
    start_time = time.monotonic()
    headless = bool(args.headless)
    viewer = not headless
    tmp_dir: Path | None = None
    store: EpisodicMemoryStore | None = None

    try:
        if args.db_path is not None:
            db_path = validate_db_path(args.db_path)
        else:
            tmp_dir = Path(tempfile.mkdtemp(prefix="robot_mem_demo_"))
            os.chmod(tmp_dir, 0o700)
            db_path = tmp_dir / "demo_memory.sqlite3"

        store = EpisodicMemoryStore(db_path)
        retriever = MemoryRetriever(store)
        diagnostician = FailureDiagnostician()
        planner = System2Planner(MockPlannerProvider(naive_baseline=True))

        episodes_done = 0
        cycle = 0
        # In headless mode with max_episodes == 0, run one full 4-episode showcase cycle.
        effective_max_episodes = args.max_episodes if args.max_episodes > 0 else (4 if headless else 0)

        while True:
            if effective_max_episodes > 0 and episodes_done >= effective_max_episodes:
                break
            if _timed_out(start_time, args.max_seconds):
                break

            scenario = _LEARNING_SCENARIOS[cycle % len(_LEARNING_SCENARIOS)]
            seed = args.seed + (cycle // len(_LEARNING_SCENARIOS))

            with SimAdapter(
                scenario=scenario,
                viewer=viewer,
                viewer_realtime=viewer,
                camera_height=120,
                camera_width=160,
            ) as adapter:
                for trial in (1, 2):
                    if effective_max_episodes > 0 and episodes_done >= effective_max_episodes:
                        break
                    if _timed_out(start_time, args.max_seconds):
                        break
                    if viewer and not adapter.is_viewer_running():
                        return 0

                    trace = await run_episode(
                        adapter,
                        planner,
                        seed=seed,
                        max_steps=8,
                        scenario=scenario,
                        memory_store=store,
                        retriever=retriever,
                        diagnostician=diagnostician,
                        close_adapter=False,
                    )
                    _print_trace_steps(trace, scenario=scenario, trial=trial)
                    episodes_done += 1
                    _pause_if_interactive(
                        adapter,
                        headless=headless,
                        seconds=0.6,
                        start_time=start_time,
                        max_seconds=args.max_seconds,
                    )
                    if viewer and not adapter.is_viewer_running():
                        return 0

            cycle += 1
    finally:
        if store is not None:
            try:
                store.close()
            except Exception:
                pass
        if tmp_dir is not None:
            shutil.rmtree(tmp_dir, ignore_errors=True)

    return 0


def _run_clutter_mode(args: argparse.Namespace) -> int:
    start_time = time.monotonic()
    headless = bool(args.headless)
    viewer = not headless
    episodes_done = 0
    effective_max_episodes = args.max_episodes if args.max_episodes > 0 else (1 if headless else 0)

    with SimAdapter(
        scenario="multi_object_clutter",
        viewer=viewer,
        viewer_realtime=viewer,
        camera_height=120,
        camera_width=160,
    ) as adapter:
        while True:
            if effective_max_episodes > 0 and episodes_done >= effective_max_episodes:
                break
            if _timed_out(start_time, args.max_seconds):
                break
            if viewer and not adapter.is_viewer_running():
                break

            seed = args.seed + episodes_done
            trial = episodes_done + 1
            step_idx = 0
            state = adapter.reset(seed=seed, target_object="red_cube", destination="bin")
            bin_obj = state.objects["bin"]
            bin_top_z = float(bin_obj.pos_xyz[2]) + 0.5 * float(bin_obj.bbox_xyz[2])
            bin_x, bin_y = float(bin_obj.pos_xyz[0]), float(bin_obj.pos_xyz[1])

            def _exec(call: Any) -> bool:
                nonlocal step_idx
                res = adapter.execute_skill(call)
                safety_str = (
                    "OK"
                    if (res.safety_error is None and res.status != "REJECTED_BY_SAFETY")
                    else "BLOCKED"
                )
                _print_banner(
                    scenario="multi_object_clutter",
                    trial=trial,
                    step=step_idx,
                    skill=str(call.skill),
                    safety=safety_str,
                    verifier=str(res.verifier_signal),
                    memory="n/a",
                )
                step_idx += 1
                return bool(res.ok)

            # 1) Clear straddling obstacle over red_cube
            obs_x = float(state.objects["obstacle"].pos_xyz[0])
            push_dx = 0.18 if obs_x <= 0.0 else -0.18
            _exec(PushAsideCall(target="obstacle", dx=push_dx, dy=0.0, speed_scale=0.45))

            if (viewer and not adapter.is_viewer_running()) or _timed_out(
                start_time, args.max_seconds
            ):
                break

            # 2) Sort red_cube -> bin (left slot)
            if _exec(GraspCall(target="red_cube", speed_scale=0.5)):
                _exec(
                    PlaceCall(
                        destination="bin",
                        target_xyz=(bin_x - 0.032, bin_y, bin_top_z),
                        speed_scale=0.5,
                    )
                )

            if (viewer and not adapter.is_viewer_running()) or _timed_out(
                start_time, args.max_seconds
            ):
                break

            # 3) Sort blue_cube -> sort_zone
            if _exec(GraspCall(target="blue_cube", speed_scale=0.5)):
                _exec(PlaceCall(destination="sort_zone", speed_scale=0.5))

            if (viewer and not adapter.is_viewer_running()) or _timed_out(
                start_time, args.max_seconds
            ):
                break

            # 4) Sort green_cube -> bin (right slot)
            if _exec(GraspCall(target="green_cube", speed_scale=0.5)):
                _exec(
                    PlaceCall(
                        destination="bin",
                        target_xyz=(bin_x + 0.032, bin_y, bin_top_z),
                        speed_scale=0.5,
                    )
                )

            episodes_done += 1
            _pause_if_interactive(
                adapter,
                headless=headless,
                seconds=0.8,
                start_time=start_time,
                max_seconds=args.max_seconds,
            )

    return 0


def _run_tower_mode(args: argparse.Namespace) -> int:
    start_time = time.monotonic()
    headless = bool(args.headless)
    viewer = not headless
    episodes_done = 0
    effective_max_episodes = args.max_episodes if args.max_episodes > 0 else (1 if headless else 0)
    all_built = True

    with SimAdapter(
        scenario="multi_object_clutter",
        viewer=viewer,
        viewer_realtime=viewer,
        camera_height=120,
        camera_width=160,
    ) as adapter:
        while True:
            if effective_max_episodes > 0 and episodes_done >= effective_max_episodes:
                break
            if _timed_out(start_time, args.max_seconds):
                break
            if viewer and not adapter.is_viewer_running():
                break

            seed = args.seed + episodes_done
            trial = episodes_done + 1
            step_idx = 0
            safety_violations = 0
            state = adapter.reset(seed=seed, target_object="red_cube", destination="bin")

            def _exec(call: Any) -> Any:
                nonlocal step_idx, safety_violations
                res = adapter.execute_skill(call)
                is_violation = res.safety_error is not None or res.status == "REJECTED_BY_SAFETY"
                if is_violation:
                    safety_violations += 1
                _print_banner(
                    scenario="multi_object_clutter",
                    trial=trial,
                    step=step_idx,
                    skill=str(call.skill),
                    safety="BLOCKED" if is_violation else "OK",
                    verifier=str(res.verifier_signal),
                    memory="tower",
                )
                step_idx += 1
                return res

            # 1) Clear straddling obstacle arch smoothly
            obs_x = float(state.objects["obstacle"].pos_xyz[0])
            push_dx = 0.18 if obs_x <= 0.0 else -0.18
            _exec(PushAsideCall(target="obstacle", dx=push_dx, dy=0.0, speed_scale=0.45))

            if (viewer and not adapter.is_viewer_running()) or _timed_out(
                start_time, args.max_seconds
            ):
                break

            # 2) Place red_cube onto bin
            red_ok = False
            if _exec(GraspCall(target="red_cube", speed_scale=0.5)).ok:
                r_p1 = _exec(PlaceCall(destination="bin", speed_scale=0.5))
                red_ok = bool(r_p1.ok and r_p1.task_success)

            if (viewer and not adapter.is_viewer_running()) or _timed_out(
                start_time, args.max_seconds
            ):
                break

            # 3) Stack blue_cube squarely onto red_cube
            blue_ok = False
            if red_ok:
                adapter.set_goal(target_object="blue_cube", destination="red_cube")
                if _exec(GraspCall(target="blue_cube", speed_scale=0.5)).ok:
                    r_p2 = _exec(PlaceCall(destination="red_cube", speed_scale=0.4))
                    blue_ok = bool(r_p2.ok and r_p2.task_success)

            if (viewer and not adapter.is_viewer_running()) or _timed_out(
                start_time, args.max_seconds
            ):
                break

            # 4) Stack green_cube squarely onto blue_cube
            green_ok = False
            if blue_ok:
                adapter.set_goal(target_object="green_cube", destination="blue_cube")
                if _exec(GraspCall(target="green_cube", speed_scale=0.5)).ok:
                    r_p3 = _exec(PlaceCall(destination="blue_cube", speed_scale=0.4))
                    green_ok = bool(r_p3.ok and r_p3.task_success)

            final_state = adapter.get_scene_state()
            z_red = final_state.objects["red_cube"].pos_xyz[2]
            z_blue = final_state.objects["blue_cube"].pos_xyz[2]
            z_green = final_state.objects["green_cube"].pos_xyz[2]
            built = bool(
                red_ok
                and blue_ok
                and green_ok
                and z_green > z_blue > z_red
                and safety_violations == 0
            )
            if built:
                print(
                    f"[demo_live] 3-CUBE TOWER BUILT! z_red={z_red:.4f} z_blue={z_blue:.4f} "
                    f"z_green={z_green:.4f} safety_violations={safety_violations}",
                    flush=True,
                )
            else:
                all_built = False
                print(
                    f"[demo_live] TOWER INCOMPLETE red_ok={red_ok} blue_ok={blue_ok} "
                    f"green_ok={green_ok} z_red={z_red:.4f} z_blue={z_blue:.4f} "
                    f"z_green={z_green:.4f} safety_violations={safety_violations}",
                    flush=True,
                )

            episodes_done += 1
            _pause_if_interactive(
                adapter,
                headless=headless,
                seconds=1.2,
                start_time=start_time,
                max_seconds=args.max_seconds,
            )

    return 0 if all_built else 1


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.mode == "learning":
        return asyncio.run(_run_learning_mode(args))
    if args.mode == "tower":
        return _run_tower_mode(args)
    return _run_clutter_mode(args)


if __name__ == "__main__":
    raise SystemExit(main())
