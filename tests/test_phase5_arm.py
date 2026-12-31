"""Phase 5A tests: 3-cube stacking, SafetyGate stacking rules, persistent set_goal,
smooth step_callback + HD 640x480 rendering, and headless demo_live --mode tower.
"""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from scipy.spatial.transform import Rotation

from robot_mem.contracts import GraspCall, PlaceCall, PushAsideCall
from robot_mem.sim import SafetyGate, SimAdapter

REPO_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = REPO_ROOT / "src"


def _clean_env() -> dict[str, str]:
    env = os.environ.copy()
    env.pop("MUJOCO_GL", None)
    existing = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{SRC_DIR}:{existing}" if existing else str(SRC_DIR)
    return env


def test_three_cube_tower_stacking_multi_object_clutter() -> None:
    """Criterion 1: full 3-cube tower in multi_object_clutter (seed 0) with 0 safety violations."""
    with SimAdapter(
        scenario="multi_object_clutter",
        camera_height=120,
        camera_width=160,
    ) as adapter:
        state0 = adapter.reset(seed=0, target_object="red_cube", destination="bin")

        # Verify bin and sort_zone are cleanly separated with a visible gap
        bin_x = state0.objects["bin"].pos_xyz[0]
        sort_x = state0.objects["sort_zone"].pos_xyz[0]
        assert abs(bin_x - sort_x) > 0.22, f"bin ({bin_x}) and sort_zone ({sort_x}) too close"

        # 1) Clear straddling obstacle arch smoothly without flipping upside-down
        obs_x = state0.objects["obstacle"].pos_xyz[0]
        push_dx = 0.18 if obs_x <= 0.0 else -0.18
        r_push = adapter.execute_skill(
            PushAsideCall(target="obstacle", dx=push_dx, dy=0.0, speed_scale=0.45)
        )
        assert r_push.ok, f"push_aside obstacle failed: {r_push.verifier_signal}"
        assert r_push.safety_error is None
        obs_quat_xyzw = np.array(r_push.state_after.objects["obstacle"].quat_xyzw, dtype=np.float64)
        obs_up_z = float(Rotation.from_quat(obs_quat_xyzw).as_matrix()[2, 2])
        assert obs_up_z > 0.5, f"Obstacle arch flipped during push_aside (up_z={obs_up_z:.3f})"

        # 2) Place red_cube onto bin
        r_g1 = adapter.execute_skill(GraspCall(target="red_cube", speed_scale=0.5))
        assert r_g1.ok and r_g1.safety_error is None, f"grasp red_cube failed: {r_g1.verifier_signal}"
        r_p1 = adapter.execute_skill(PlaceCall(destination="bin", speed_scale=0.5))
        assert r_p1.ok and r_p1.safety_error is None, f"place red_cube->bin failed: {r_p1.verifier_signal}"
        assert r_p1.task_success is True

        # 3) Chain set_goal: stack blue_cube onto red_cube
        s_goal2 = adapter.set_goal(target_object="blue_cube", destination="red_cube")
        assert s_goal2.goal.target_object == "blue_cube"
        assert s_goal2.goal.destination == "red_cube"
        r_g2 = adapter.execute_skill(GraspCall(target="blue_cube", speed_scale=0.5))
        assert r_g2.ok and r_g2.safety_error is None, f"grasp blue_cube failed: {r_g2.verifier_signal}"
        r_p2 = adapter.execute_skill(PlaceCall(destination="red_cube", speed_scale=0.4))
        assert r_p2.ok and r_p2.safety_error is None, (
            f"stack blue_cube->red_cube failed: {r_p2.verifier_signal}"
        )
        assert r_p2.task_success is True

        # 4) Chain set_goal: stack green_cube onto blue_cube
        s_goal3 = adapter.set_goal(target_object="green_cube", destination="blue_cube")
        assert s_goal3.goal.target_object == "green_cube"
        assert s_goal3.goal.destination == "blue_cube"
        r_g3 = adapter.execute_skill(GraspCall(target="green_cube", speed_scale=0.5))
        assert r_g3.ok and r_g3.safety_error is None, f"grasp green_cube failed: {r_g3.verifier_signal}"
        r_p3 = adapter.execute_skill(PlaceCall(destination="blue_cube", speed_scale=0.4))
        assert r_p3.ok and r_p3.safety_error is None, (
            f"stack green_cube->blue_cube failed: {r_p3.verifier_signal}"
        )
        assert r_p3.task_success is True

        # Verify final tower geometry and stability
        final_state = r_p3.state_after
        z_red = final_state.objects["red_cube"].pos_xyz[2]
        z_blue = final_state.objects["blue_cube"].pos_xyz[2]
        z_green = final_state.objects["green_cube"].pos_xyz[2]
        assert z_green > z_blue + 0.032, f"green ({z_green:.4f}) not squarely on blue ({z_blue:.4f})"
        assert z_blue > z_red + 0.032, f"blue ({z_blue:.4f}) not squarely on red ({z_red:.4f})"

        for name in ("red_cube", "blue_cube", "green_cube"):
            speed = float(np.linalg.norm(adapter._env.get_object_linvel(name)))
            assert speed < 0.05, f"{name} not resting stably (speed={speed:.4f})"


def test_safety_gate_stacking_and_reset_rejections() -> None:
    """Criterion 2: SafetyGate rejects self-stack, obstacle-stack, OOB stack height, and reset(obstacle)."""
    with SimAdapter(
        scenario="multi_object_clutter",
        camera_height=96,
        camera_width=128,
    ) as adapter:
        # reset() must reject obstacle as target_object
        with pytest.raises(ValueError):
            adapter.reset(seed=0, target_object="obstacle", destination="bin")

        # Grasp blue_cube so holding == "blue_cube"
        adapter.reset(seed=0, target_object="blue_cube", destination="sort_zone")
        r_grasp = adapter.execute_skill(GraspCall(target="blue_cube", speed_scale=0.5))
        assert r_grasp.ok

        # Cannot stack a cube onto itself
        r_self = adapter.execute_skill(PlaceCall(destination="blue_cube", speed_scale=0.4))
        assert r_self.status == "REJECTED_BY_SAFETY"
        assert r_self.safety_error is not None
        assert r_self.safety_error.code == "PRECONDITION_FAILED"

        # Cannot stack onto obstacle
        r_obs = adapter.execute_skill(PlaceCall(destination="obstacle", speed_scale=0.4))
        assert r_obs.status == "REJECTED_BY_SAFETY"
        assert r_obs.safety_error is not None
        assert r_obs.safety_error.code == "PRECONDITION_FAILED"

        # Raw torque/ctrl payload still strictly forbidden
        r_raw = adapter.execute_skill(
            {"skill": "place", "destination": "green_cube", "ctrl": [0.0] * 7}
        )
        assert r_raw.status == "REJECTED_BY_SAFETY"
        assert r_raw.safety_error is not None
        assert r_raw.safety_error.code == "RAW_CONTROL_FORBIDDEN"

        # OOB stack height under tight custom workspace_bounds must reject with OUT_OF_WORKSPACE
        tight_gate = SafetyGate(
            workspace_bounds={"x": [-0.30, 0.30], "y": [-0.35, 0.35], "z": [0.80, 0.89]}
        )
        decision = tight_gate.validate(
            PlaceCall(destination="green_cube", release_height=0.04, speed_scale=0.4),
            adapter.get_scene_state(),
            env_initialized=True,
        )
        assert decision.allowed is False
        assert decision.error is not None
        assert decision.error.code == "OUT_OF_WORKSPACE"


def test_set_goal_preserves_physics_and_validates_fail_closed() -> None:
    """Criterion 3: set_goal switches goal without resetting physics and fails closed on invalid args."""
    with SimAdapter(
        scenario="multi_object_clutter",
        camera_height=96,
        camera_width=128,
    ) as adapter:
        with pytest.raises(RuntimeError):
            adapter.set_goal(target_object="blue_cube", destination="red_cube")

        adapter.reset(seed=0, target_object="red_cube", destination="bin")
        adapter.nudge_object("green_cube", (0.04, 0.0, 0.0))
        s_before = adapter.get_scene_state()

        s_after = adapter.set_goal(
            target_object="blue_cube",
            destination="red_cube",
            instruction="Stack blue_cube on red_cube.",
        )
        assert s_after.goal.target_object == "blue_cube"
        assert s_after.goal.destination == "red_cube"
        assert s_after.goal.instruction == "Stack blue_cube on red_cube."
        assert s_after.sim_steps == s_before.sim_steps
        for name in ("red_cube", "blue_cube", "green_cube", "obstacle"):
            assert np.allclose(
                s_after.objects[name].pos_xyz,
                s_before.objects[name].pos_xyz,
                atol=1e-6,
            )

        # Invalid set_goal inputs fail closed with ValueError
        with pytest.raises(ValueError):
            adapter.set_goal(target_object="obstacle", destination="bin")
        with pytest.raises(ValueError):
            adapter.set_goal(target_object="red_cube", destination="obstacle")
        with pytest.raises(ValueError):
            adapter.set_goal(target_object="red_cube", destination="red_cube")
        with pytest.raises(ValueError):
            adapter.set_goal(target_object="bin", destination="sort_zone")
        with pytest.raises(ValueError):
            adapter.set_goal(target_object="blue_cube", destination="red_cube", instruction="   ")
        with pytest.raises(ValueError):
            adapter.set_goal(target_object="blue_cube", destination="red_cube", instruction="\ud800")


def test_step_callback_and_hd_640x480_render() -> None:
    """Criterion 4: step_callback fires >= 5 intermediate ticks and 640x480 renders cleanly."""
    ticks: list[int] = []

    with SimAdapter(
        scenario="multi_object_clutter",
        camera_width=640,
        camera_height=480,
    ) as adapter:
        # Invalid callback / every values fail closed
        with pytest.raises(ValueError):
            adapter.set_step_callback("not_callable", every=3)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            adapter.set_step_callback(ticks.append, every=0)
        with pytest.raises(ValueError):
            adapter.set_step_callback(ticks.append, every=True)  # type: ignore[arg-type]

        adapter.reset(seed=0, target_object="blue_cube", destination="sort_zone")
        frame = adapter.render_rgb("agentview")
        assert frame.shape == (480, 640, 3)
        assert frame.dtype == np.uint8

        adapter.set_step_callback(ticks.append, every=3)
        r_grasp = adapter.execute_skill(GraspCall(target="blue_cube", speed_scale=0.5))
        assert r_grasp.ok
        assert len(ticks) >= 5
        assert all(t % 3 == 0 for t in ticks)
        assert ticks == sorted(ticks)

        place_ticks: list[int] = []
        r_place = adapter.execute_skill(
            PlaceCall(destination="sort_zone", speed_scale=0.5),
            step_callback=place_ticks.append,
            step_callback_every=3,
        )
        assert r_place.ok
        assert len(place_ticks) >= 5
        assert all(t % 3 == 0 for t in place_ticks)


def test_demo_live_headless_tower_mode_and_arg_validation() -> None:
    """Criterion 5: demo_live.py validates args and exits 0 in --headless --mode tower."""
    demo_script = REPO_ROOT / "scripts" / "demo_live.py"
    assert demo_script.is_file()

    # Invalid negative/non-finite CLI args must exit non-zero
    for bad_args in (
        ["--headless", "--mode", "tower", "--max-episodes", "-1"],
        ["--headless", "--mode", "tower", "--max-seconds", "-5"],
        ["--headless", "--mode", "tower", "--max-seconds", "nan"],
        ["--headless", "--mode", "tower", "--max-seconds", "inf"],
    ):
        bad_proc = subprocess.run(
            [sys.executable, str(demo_script), *bad_args],
            cwd=str(REPO_ROOT),
            env=_clean_env(),
            capture_output=True,
            text=True,
            timeout=20,
            check=False,
        )
        assert bad_proc.returncode != 0, f"Expected failure for {bad_args}, got 0"

    proc = subprocess.run(
        [
            sys.executable,
            str(demo_script),
            "--headless",
            "--mode",
            "tower",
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
    assert proc.returncode == 0, f"tower mode failed:\nstderr:\n{proc.stderr}\nstdout:\n{proc.stdout}"
    assert "3-CUBE TOWER BUILT!" in proc.stdout
    assert "safety_violations=0" in proc.stdout
