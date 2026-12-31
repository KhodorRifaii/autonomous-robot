"""Phase 4A tests: circular import fix, multi_object_clutter arena, multi-camera RGB,
safe live perturbations, and headless demo_live showcase.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from robot_mem.contracts import (
    ALLOWED_CAMERAS,
    ALLOWED_DESTINATIONS,
    ALLOWED_TARGET_OBJECTS,
    GraspCall,
    PerturbationConfig,
    PlaceCall,
    PushAsideCall,
)
from robot_mem.planner.scene_graph import build_scene_graph
from robot_mem.sim import SimAdapter
from robot_mem.sim.safety import DEFAULT_WORKSPACE_BOUNDS

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"


def _clean_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("MUJOCO_GL", None)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}:{existing}" if existing else str(SRC_DIR)
    return env


def test_standalone_memory_import_has_no_circular_import() -> None:
    """Criterion 1: standalone `import robot_mem.memory` exits 0 with no circular import."""
    proc = subprocess.run(
        [sys.executable, "-c", "import robot_mem.memory; print('MEMORY_IMPORT_OK')"],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"stderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "MEMORY_IMPORT_OK" in proc.stdout


def test_phase4_contract_allowlists_and_scenario() -> None:
    """Criterion 2a: contracts export Phase 4 allowlists and multi_object_clutter scenario."""
    assert ALLOWED_TARGET_OBJECTS == ("red_cube", "blue_cube", "green_cube")
    assert ALLOWED_DESTINATIONS == ("bin", "sort_zone")
    assert ALLOWED_CAMERAS == ("agentview", "frontview", "robot0_eye_in_hand")
    cfg = PerturbationConfig(scenario="multi_object_clutter")
    assert cfg.scenario == "multi_object_clutter"


def test_multi_object_clutter_spawn_and_dynamic_goal_reset() -> None:
    """Criterion 2b: 6 entities spawn inside workspace; dynamic target/dest & fail-closed validation."""
    with SimAdapter(scenario="multi_object_clutter", camera_height=120, camera_width=160) as adapter:
        state = adapter.reset(seed=0, target_object="blue_cube", destination="sort_zone")

        expected_entities = {"red_cube", "blue_cube", "green_cube", "bin", "sort_zone", "obstacle"}
        assert set(state.objects.keys()) == expected_entities

        # All 6 entities strictly inside DEFAULT_WORKSPACE_BOUNDS
        for name, obj in state.objects.items():
            x, y, z = obj.pos_xyz
            assert DEFAULT_WORKSPACE_BOUNDS["x"][0] <= x <= DEFAULT_WORKSPACE_BOUNDS["x"][1], name
            assert DEFAULT_WORKSPACE_BOUNDS["y"][0] <= y <= DEFAULT_WORKSPACE_BOUNDS["y"][1], name
            assert DEFAULT_WORKSPACE_BOUNDS["z"][0] <= z <= DEFAULT_WORKSPACE_BOUNDS["z"][1], name

        # Movability flags
        for movable_name in ("red_cube", "blue_cube", "green_cube", "obstacle"):
            assert state.objects[movable_name].movable is True
        for static_name in ("bin", "sort_zone"):
            assert state.objects[static_name].movable is False

        # Dynamic GoalSpec and SceneGraph reflect blue_cube -> sort_zone
        assert state.goal.target_object == "blue_cube"
        assert state.goal.destination == "sort_zone"
        assert "blue_cube" in state.goal.instruction
        assert "sort_zone" in state.goal.instruction
        assert state.goal.success is False
        assert np.allclose(state.goal.destination_xyz, state.objects["sort_zone"].pos_xyz, atol=1e-4)

        sg = build_scene_graph(state)
        assert sg["goal"]["target_object"] == "blue_cube"
        assert sg["goal"]["destination"] == "sort_zone"

        # Invalid targets / destinations fail closed with ValueError
        with pytest.raises(ValueError):
            adapter.reset(seed=0, target_object="bin", destination="sort_zone")
        with pytest.raises(ValueError):
            adapter.reset(seed=0, target_object="nonexistent_cube", destination="bin")
        with pytest.raises(ValueError):
            adapter.reset(seed=0, target_object="red_cube", destination="red_cube")
        with pytest.raises(ValueError):
            adapter.reset(seed=0, target_object="red_cube", destination="nonexistent_zone")


def test_multi_object_clutter_end_to_end_pick_place_and_obstacle_clear() -> None:
    """Criterion 3: real-sim pick-place of blue_cube -> sort_zone and obstacle + red_cube -> bin."""
    with SimAdapter(scenario="multi_object_clutter", camera_height=120, camera_width=160) as adapter:
        # 1) Pick blue_cube and place into sort_zone
        adapter.reset(seed=0, target_object="blue_cube", destination="sort_zone")
        r_grasp_blue = adapter.execute_skill(GraspCall(target="blue_cube", speed_scale=0.5))
        assert r_grasp_blue.ok, f"grasp blue_cube failed: {r_grasp_blue.verifier_signal}"
        r_place_blue = adapter.execute_skill(PlaceCall(destination="sort_zone", speed_scale=0.5))
        assert r_place_blue.ok, f"place blue_cube->sort_zone failed: {r_place_blue.verifier_signal}"
        assert r_place_blue.task_success is True

        # 2) Clear straddling obstacle over red_cube and place red_cube -> bin
        state_red = adapter.reset(seed=0, target_object="red_cube", destination="bin")
        obs_x = state_red.objects["obstacle"].pos_xyz[0]
        push_dx = 0.18 if obs_x <= 0.0 else -0.18
        r_push = adapter.execute_skill(
            PushAsideCall(target="obstacle", dx=push_dx, dy=0.0, speed_scale=0.45)
        )
        assert r_push.ok, f"push_aside obstacle failed: {r_push.verifier_signal}"
        r_grasp_red = adapter.execute_skill(GraspCall(target="red_cube", speed_scale=0.5))
        assert r_grasp_red.ok, f"grasp red_cube failed: {r_grasp_red.verifier_signal}"
        r_place_red = adapter.execute_skill(PlaceCall(destination="bin", speed_scale=0.5))
        assert r_place_red.ok, f"place red_cube->bin failed: {r_place_red.verifier_signal}"
        assert r_place_red.task_success is True


def test_render_rgb_multi_camera_and_fail_closed() -> None:
    """Criterion 4: render_rgb supports all 3 allowlisted cameras + both kwargs; rejects unknown."""
    with SimAdapter(scenario="multi_object_clutter", camera_height=96, camera_width=128) as adapter:
        adapter.reset(seed=0)
        for cam in ALLOWED_CAMERAS:
            img_a = adapter.render_rgb(camera=cam)
            img_b = adapter.render_rgb(camera_name=cam)
            assert img_a.shape == (96, 128, 3)
            assert img_a.dtype == np.uint8
            assert img_b.shape == (96, 128, 3)
            assert img_b.dtype == np.uint8

        with pytest.raises(ValueError):
            adapter.render_rgb(camera="unknown_cam")
        with pytest.raises(ValueError):
            adapter.render_rgb(camera_name="birdview")


def test_inject_live_perturbation_safe_and_fail_closed() -> None:
    """Criterion 5: inject_live_perturbation handles nudge/slip/reset_friction and rejects bad kind."""
    with SimAdapter(scenario="multi_object_clutter", camera_height=96, camera_width=128) as adapter:
        # Uninitialized must fail closed
        with pytest.raises(RuntimeError):
            adapter.inject_live_perturbation("nudge")

        s0 = adapter.reset(seed=0, target_object="green_cube", destination="bin")
        pos_before = np.array(s0.objects["green_cube"].pos_xyz)

        # Nudge stays inside workspace bounds and moves target
        res_nudge = adapter.inject_live_perturbation("nudge")
        assert res_nudge["ok"] is True
        assert res_nudge["kind"] == "nudge"
        assert res_nudge["target_object"] == "green_cube"
        assert isinstance(res_nudge["detail"], str)
        s1 = adapter.get_scene_state()
        pos_after = np.array(s1.objects["green_cube"].pos_xyz)
        assert np.linalg.norm(pos_after - pos_before) > 0.01
        for idx, axis in enumerate(("x", "y", "z")):
            lo, hi = adapter.safety_gate.workspace_bounds[axis]
            assert lo <= float(pos_after[idx]) <= hi

        # Slip lowers target geom friction with priority=1
        res_slip = adapter.inject_live_perturbation("slip")
        assert res_slip["ok"] is True
        assert res_slip["kind"] == "slip"
        green_obj = adapter._env.scene_objects["green_cube"]
        mj_model = adapter._env.sim.model._model
        for gname in green_obj.contact_geoms:
            gid = adapter._env.sim.model.geom_name2id(gname)
            assert int(mj_model.geom_priority[gid]) == 1
            assert float(mj_model.geom_friction[gid][0]) == pytest.approx(
                adapter.perturbation.slippery_friction[0], abs=1e-6
            )

        # Reset friction restores default friction (1.0, 0.005, 0.0001) and priority=0
        res_reset = adapter.inject_live_perturbation("reset_friction")
        assert res_reset["ok"] is True
        assert res_reset["kind"] == "reset_friction"
        for gname in green_obj.contact_geoms:
            gid = adapter._env.sim.model.geom_name2id(gname)
            assert int(mj_model.geom_priority[gid]) == 0
            assert float(mj_model.geom_friction[gid][0]) == pytest.approx(1.0, abs=1e-6)

        # Invalid kind fails closed; raw ctrl/torque never accepted
        with pytest.raises(ValueError):
            adapter.inject_live_perturbation("raw_ctrl")  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            adapter.inject_live_perturbation("torque")  # type: ignore[arg-type]


def test_demo_live_headless_learning_and_clutter() -> None:
    """Criterion 6: demo_live.py --headless exits 0 cleanly for both learning and clutter modes."""
    demo_script = REPO_ROOT / "scripts" / "demo_live.py"
    assert demo_script.is_file(), "scripts/demo_live.py does not exist yet"

    proc_learning = subprocess.run(
        [
            sys.executable,
            str(demo_script),
            "--headless",
            "--mode",
            "learning",
            "--max-episodes",
            "2",
            "--max-seconds",
            "60",
        ],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc_learning.returncode == 0, (
        f"learning mode failed:\nstderr:\n{proc_learning.stderr}\nstdout:\n{proc_learning.stdout}"
    )
    assert "[demo_live]" in proc_learning.stdout

    proc_clutter = subprocess.run(
        [
            sys.executable,
            str(demo_script),
            "--headless",
            "--mode",
            "clutter",
            "--max-episodes",
            "1",
            "--max-seconds",
            "60",
        ],
        cwd=str(REPO_ROOT),
        env=_clean_env(),
        capture_output=True,
        text=True,
        timeout=90,
        check=False,
    )
    assert proc_clutter.returncode == 0, (
        f"clutter mode failed:\nstderr:\n{proc_clutter.stderr}\nstdout:\n{proc_clutter.stdout}"
    )
    assert "[demo_live]" in proc_clutter.stdout
