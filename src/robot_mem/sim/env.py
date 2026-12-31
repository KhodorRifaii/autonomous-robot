"""Minimal robosuite 1.5.2 Panda tabletop pick-and-place environment (Module 1 + Phase 2A).

Preserves macOS Darwin CGL <-> Linux EGL parity, supports macOS mjpython
passive 3D viewing without worker-thread NSWindow crashes, and provides
4 deterministic Phase 2 failure perturbations (blocking_obstacle,
mid_reach_nudge, slippery_grasp, swapped_layout).
"""

from __future__ import annotations

import math
import numbers
import os
import platform
import sys
import time
from typing import Any

import numpy as np

from robot_mem.contracts import (
    ALLOWED_TARGET_OBJECTS,
    MAX_NUDGE_DELTA_M,
    PerturbationConfig,
    ScenarioName,
)


def _guard_darwin_gl() -> None:
    """Unset MUJOCO_GL=egl on macOS so Darwin CGL offscreen rendering works."""
    current = os.environ.get("MUJOCO_GL")
    if platform.system() == "Darwin" and current is not None and current.strip().lower() == "egl":
        os.environ.pop("MUJOCO_GL", None)


_guard_darwin_gl()

import mujoco  # noqa: E402
from robosuite.controllers import load_composite_controller_config  # noqa: E402
from robosuite.environments.manipulation.manipulation_env import ManipulationEnv  # noqa: E402
from robosuite.models.arenas import TableArena  # noqa: E402
from robosuite.models.objects import BoxObject, CompositeObject  # noqa: E402
from robosuite.models.tasks import ManipulationTask  # noqa: E402
from robosuite.utils.mjcf_utils import array_to_string  # noqa: E402
from robosuite.utils.placement_samplers import UniformRandomSampler  # noqa: E402
from robosuite.utils.transform_utils import convert_quat, mat2quat  # noqa: E402

TABLE_FULL_SIZE = (0.8, 0.8, 0.05)
TABLE_FRICTION = (1.0, 5e-3, 1e-4)
TABLE_OFFSET = (0.0, 0.0, 0.8)

CUBE_HALF_EXTENT = 0.022
DEFAULT_CUBE_FRICTION = (1.0, 0.005, 0.0001)
BIN_HALF_EXTENTS = (0.09, 0.09, 0.004)
BIN_POSITION = (0.0, 0.18, TABLE_OFFSET[2] + BIN_HALF_EXTENTS[2])
MULTI_BIN_POSITION = (0.12, 0.18, TABLE_OFFSET[2] + BIN_HALF_EXTENTS[2])
SORT_ZONE_POSITION = (-0.16, 0.18, TABLE_OFFSET[2] + BIN_HALF_EXTENTS[2])

# Strict containment margin: 0.058 + 0.022 * sqrt(2) ~= 0.0891 < 0.09 bin half-extent
BIN_CONTAINMENT_TOL_XY = 0.058
STACK_CONTAINMENT_TOL_XY = 0.028
STACK_MIN_Z_DELTA = 0.032

# Legacy Phase-1 static overhead obstacle (enable_obstacle=True in clean mode)
OBSTACLE_HALF_EXTENTS = (0.08, 0.04, 0.015)
OBSTACLE_POSITION = (0.0, -0.08, TABLE_OFFSET[2] + 0.14)

# Phase-2 movable blocking arch over red_cube (body origin sits at cube_pos + obstacle_offset_xy):
# Two legs straddle red_cube along Y (8 mm clear on each side) supporting a flat top roof at z=0.864..0.880.
# Naive top-down grasp hits the roof (blocked_by_obstacle); push_aside along X glides the arch clear of red_cube.
BLOCKING_OBSTACLE_HALF_EXTENTS = (0.034, 0.054, 0.040)
BLOCKING_OBSTACLE_DENSITY = 350.0
BLOCKING_OBSTACLE_FRICTION = (0.10, 0.002, 0.0001)

# Calibrated density & split geometry for slippery_grasp two-layer CompositeObject:
# Upper slick coat covers z_local in [-0.012, +0.022] (naive z_offset=0.0 clamps here and slips);
# Lower matte base covers z_local in [-0.022, -0.012] (recovery z_offset=-0.012 clamps here cleanly).
SLIPPERY_CUBE_DENSITY = 2200.0
SLIPPERY_LOWER_BASE_FRICTION = (0.50, 0.005, 0.0001)

RESET_SETTLE_STEPS = 8
DEFAULT_NUDGE_WORKSPACE: dict[str, list[float]] = {
    "x": [-0.30, 0.30],
    "y": [-0.35, 0.35],
    "z": [0.80, 1.30],
}


def resolve_perturbation_config(
    perturbation: PerturbationConfig | None = None,
    scenario: ScenarioName | None = None,
) -> PerturbationConfig:
    """Resolve optional ``perturbation`` and ``scenario`` kwargs into one immutable config."""
    if perturbation is not None and scenario is not None and perturbation.scenario != scenario:
        raise ValueError(
            f"Conflicting scenario={scenario!r} and perturbation.scenario={perturbation.scenario!r}"
        )
    if perturbation is not None:
        return perturbation
    if scenario is not None:
        return PerturbationConfig(scenario=scenario)
    return PerturbationConfig()


def assert_viewer_supported(viewer: bool) -> None:
    """Guard viewer=True on macOS outside mjpython with a clear RuntimeError."""
    if not viewer:
        return
    if platform.system() == "Darwin" and not os.environ.get("MJPYTHON_BIN"):
        raise RuntimeError(
            "Interactive MuJoCo viewer (viewer=True) on macOS requires launching with "
            "'.venv/bin/mjpython <script.py>'. Use viewer=False for headless offscreen "
            "execution with '.venv/bin/python'."
        )


def build_default_controller_config() -> dict[str, Any]:
    """Load verified robosuite 1.5.2 BASIC composite controller (OSC_POSE for Panda)."""
    cfg = load_composite_controller_config(controller="BASIC")
    if cfg is None:
        raise RuntimeError("Failed to load robosuite BASIC composite controller config")
    # Panda is a single-arm (right) fixed-base robot; prune unused humanoid body parts.
    if isinstance(cfg.get("body_parts"), dict) and "right" in cfg["body_parts"]:
        cfg["body_parts"] = {"right": cfg["body_parts"]["right"]}
    return cfg


class TabletopPickPlaceEnv(ManipulationEnv):
    """Single-arm Panda tabletop pick-and-place environment (Phase 1 + Phase 2 perturbations)."""

    def __init__(
        self,
        *,
        viewer: bool = False,
        viewer_realtime: bool = False,
        control_freq: int = 20,
        horizon: int = 2000,
        camera_names: str | list[str] = "agentview",
        camera_height: int = 240,
        camera_width: int = 320,
        enable_obstacle: bool = False,
        cube_friction: tuple[float, float, float] | None = None,
        perturbation: PerturbationConfig | None = None,
        scenario: ScenarioName | None = None,
        seed: int = 0,
    ) -> None:
        _guard_darwin_gl()
        assert_viewer_supported(viewer)

        self.perturbation: PerturbationConfig = resolve_perturbation_config(perturbation, scenario)
        self.scenario: ScenarioName = self.perturbation.scenario

        self.table_full_size = TABLE_FULL_SIZE
        self.table_friction = TABLE_FRICTION
        self.table_offset = np.array(TABLE_OFFSET, dtype=np.float64)
        self.enable_obstacle = bool(enable_obstacle)
        self.cube_friction = cube_friction
        self.camera_height = int(camera_height)
        self.camera_width = int(camera_width)
        self._viewer_enabled = bool(viewer)
        self._viewer_realtime = bool(viewer_realtime)
        self._darwin_passive_viewer = bool(viewer and sys.platform == "darwin")
        self._passive_viewer: Any | None = None
        self._last_sync_time: float | None = None
        self._initial_build_done = False
        self.last_reset_settle_steps: int = 0
        self.episode_steps: int = 0

        self.scene_objects: dict[str, Any] = {}
        self.object_bboxes: dict[str, tuple[float, float, float]] = {}
        self.object_body_ids: dict[str, int] = {}
        self._geom_to_entity: dict[int, str] = {}
        self.placement_initializer: UniformRandomSampler | None = None

        # On macOS inside mjpython, Python runs on a worker thread while Cocoa reserves
        # the main thread for mujoco.viewer.launch_passive(). Passing has_renderer=True
        # or has_offscreen_renderer=True to robosuite invokes GLFW NSWindow init on the
        # worker thread and crashes AppKit (SIGABRT 134).
        robosuite_has_renderer = False if self._darwin_passive_viewer else bool(viewer)
        robosuite_has_offscreen = False if self._darwin_passive_viewer else True

        controller_configs = build_default_controller_config()
        super().__init__(
            robots="Panda",
            env_configuration="default",
            controller_configs=controller_configs,
            gripper_types="default",
            base_types="default",
            initialization_noise=None,
            use_camera_obs=False,
            has_renderer=robosuite_has_renderer,
            has_offscreen_renderer=robosuite_has_offscreen,
            render_camera="agentview",
            control_freq=control_freq,
            lite_physics=True,
            horizon=horizon,
            ignore_done=True,
            hard_reset=False,
            camera_names=camera_names,
            camera_heights=self.camera_height,
            camera_widths=self.camera_width,
            seed=seed,
        )
        self._initial_build_done = True

        if self._darwin_passive_viewer:
            self._launch_darwin_passive_viewer()

    def _launch_darwin_passive_viewer(self) -> None:
        """Launch MuJoCo's native main-thread passive viewer under macOS mjpython."""
        import mujoco.viewer

        viewer = mujoco.viewer.launch_passive(self.sim.model._model, self.sim.data._data)
        viewer.cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        viewer.cam.lookat[:] = [0.0, 0.02, 0.86]
        viewer.cam.distance = 1.35
        viewer.cam.azimuth = 140.0
        viewer.cam.elevation = -26.0
        viewer.sync()
        self._passive_viewer = viewer
        self._last_sync_time = time.perf_counter()

    def sync_viewer(self) -> None:
        """Sync the macOS passive viewer (with optional real-time pacing)."""
        if self._passive_viewer is None:
            return
        if not self._passive_viewer.is_running():
            return
        if self._viewer_realtime and self._last_sync_time is not None:
            dt = 1.0 / float(self.control_freq)
            elapsed = time.perf_counter() - self._last_sync_time
            if elapsed < dt:
                time.sleep(dt - elapsed)
        self._passive_viewer.sync()
        self._last_sync_time = time.perf_counter()

    def is_viewer_running(self) -> bool:
        """Return True if an active interactive viewer window is open."""
        if self._passive_viewer is not None:
            return bool(self._passive_viewer.is_running())
        return bool(self._viewer_enabled)

    def _build_red_cube(self) -> Any:
        """Build red_cube (two-layer CompositeObject for slippery_grasp, BoxObject otherwise)."""
        if self.scenario == "slippery_grasp":
            upper_friction = (
                list(float(x) for x in self.cube_friction)
                if self.cube_friction is not None
                else list(self.perturbation.slippery_friction)
            )
            lower_friction = list(SLIPPERY_LOWER_BASE_FRICTION)
            half = CUBE_HALF_EXTENT
            lower_hz = 0.005  # z_local in [-0.022, -0.012] (bottom 10 mm)
            upper_hz = 0.017  # z_local in [-0.012, +0.022] (top 34 mm)
            return CompositeObject(
                name="red_cube",
                total_size=[2.0 * half, 2.0 * half, 2.0 * half],
                geom_types=["box", "box"],
                geom_locations=[[0.0, 0.0, -half + lower_hz], [0.0, 0.0, half - upper_hz]],
                geom_sizes=[[half, half, lower_hz], [half, half, upper_hz]],
                geom_rgbas=[
                    [0.72, 0.12, 0.12, 1.0],
                    [0.95, 0.30, 0.30, 1.0],
                ],
                geom_frictions=[lower_friction, upper_friction],
                density=SLIPPERY_CUBE_DENSITY,
                locations_relative_to_center=True,
                joints="default",
            )

        friction = (
            tuple(float(x) for x in self.cube_friction)
            if self.cube_friction is not None
            else DEFAULT_CUBE_FRICTION
        )
        return BoxObject(
            name="red_cube",
            size=[CUBE_HALF_EXTENT, CUBE_HALF_EXTENT, CUBE_HALF_EXTENT],
            rgba=[0.85, 0.15, 0.15, 1.0],
            friction=friction,
            density=300.0,
            rng=self.rng,
        )

    def _build_colored_cube(self, name: str, rgba: list[float]) -> BoxObject:
        """Build a movable colored tabletop cube with standard physics properties."""
        friction = (
            tuple(float(x) for x in self.cube_friction)
            if self.cube_friction is not None
            else DEFAULT_CUBE_FRICTION
        )
        return BoxObject(
            name=name,
            size=[CUBE_HALF_EXTENT, CUBE_HALF_EXTENT, CUBE_HALF_EXTENT],
            rgba=rgba,
            friction=friction,
            density=300.0,
            rng=self.rng,
        )

    def _build_tray_pad(
        self,
        name: str,
        base_rgba: list[float],
        rim_rgba: list[float],
    ) -> CompositeObject:
        """Build a recessed-look static tray pad with low-profile visual/edge rims."""
        hx, hy, hz = BIN_HALF_EXTENTS
        rim_w = 0.002
        rim_hz = 0.003
        rim_z = 0.003
        return CompositeObject(
            name=name,
            total_size=[2.0 * hx, 2.0 * hy, 2.0 * hz],
            geom_types=["box", "box", "box", "box", "box"],
            geom_locations=[
                [0.0, 0.0, 0.0],
                [0.0, hy - rim_w, rim_z],
                [0.0, -(hy - rim_w), rim_z],
                [hx - rim_w, 0.0, rim_z],
                [-(hx - rim_w), 0.0, rim_z],
            ],
            geom_sizes=[
                [hx, hy, hz],
                [hx, rim_w, rim_hz],
                [hx, rim_w, rim_hz],
                [rim_w, hy - 2.0 * rim_w, rim_hz],
                [rim_w, hy - 2.0 * rim_w, rim_hz],
            ],
            geom_rgbas=[base_rgba, rim_rgba, rim_rgba, rim_rgba, rim_rgba],
            locations_relative_to_center=True,
            joints=None,
        )

    def _build_blocking_obstacle(self) -> tuple[CompositeObject, tuple[float, float, float]]:
        """Build the symmetric movable straddling arch obstacle over red_cube."""
        obs_hx, _, obs_hz = BLOCKING_OBSTACLE_HALF_EXTENTS
        oy = abs(float(self.perturbation.obstacle_offset_xy[1]))
        if oy < 0.036:
            oy = 0.042
        leg_hy = 0.012
        roof_hz = 0.010
        leg_hz = obs_hz - roof_hz
        roof_hy = oy + leg_hy
        fric = list(BLOCKING_OBSTACLE_FRICTION)
        obstacle = CompositeObject(
            name="obstacle",
            total_size=[2.0 * obs_hx, 2.0 * roof_hy, 2.0 * obs_hz],
            geom_types=["box", "box", "box"],
            geom_locations=[
                [0.0, oy, -roof_hz],
                [0.0, -oy, -roof_hz],
                [0.0, 0.0, obs_hz - roof_hz],
            ],
            geom_sizes=[
                [obs_hx, leg_hy, leg_hz],
                [obs_hx, leg_hy, leg_hz],
                [obs_hx, roof_hy, roof_hz],
            ],
            geom_rgbas=[
                [0.32, 0.34, 0.42, 1.0],
                [0.32, 0.34, 0.42, 1.0],
                [0.46, 0.50, 0.60, 1.0],
            ],
            geom_frictions=[fric, fric, fric],
            density=BLOCKING_OBSTACLE_DENSITY,
            solref=(0.03, 1.0),
            locations_relative_to_center=True,
            joints="default",
        )
        bbox = (2.0 * obs_hx, 2.0 * roof_hy, 2.0 * obs_hz)
        return obstacle, bbox

    def _load_model(self) -> None:
        super()._load_model()

        xpos = self.robots[0].robot_model.base_xpos_offset["table"](self.table_full_size[0])
        self.robots[0].robot_model.set_base_xpos(xpos)

        mujoco_arena = TableArena(
            table_full_size=self.table_full_size,
            table_friction=self.table_friction,
            table_offset=self.table_offset,
        )
        mujoco_arena.set_origin([0.0, 0.0, 0.0])
        if self.scenario == "multi_object_clutter":
            mujoco_arena.table_visual.attrib.pop("material", None)
            mujoco_arena.table_visual.set("rgba", "0.18 0.21 0.26 1.0")

        self.red_cube = self._build_red_cube()

        if self.scenario == "swapped_layout":
            bin_pos = self.perturbation.swapped_bin_pos
        elif self.scenario == "multi_object_clutter":
            bin_pos = MULTI_BIN_POSITION
        else:
            bin_pos = BIN_POSITION

        if self.scenario == "multi_object_clutter":
            self.bin_pad = self._build_tray_pad(
                name="bin",
                base_rgba=[0.16, 0.44, 0.82, 1.0],
                rim_rgba=[0.36, 0.66, 0.98, 1.0],
            )
        else:
            self.bin_pad = BoxObject(
                name="bin",
                size=list(BIN_HALF_EXTENTS),
                rgba=[0.15, 0.45, 0.85, 1.0],
                joints=None,
                rng=self.rng,
            )
        self.bin_pad.get_obj().set("pos", array_to_string(np.array(bin_pos, dtype=np.float64)))

        mujoco_objects: list[Any] = [self.red_cube, self.bin_pad]
        self.scene_objects = {
            "red_cube": self.red_cube,
            "bin": self.bin_pad,
        }
        self.object_bboxes = {
            "red_cube": (
                2.0 * CUBE_HALF_EXTENT,
                2.0 * CUBE_HALF_EXTENT,
                2.0 * CUBE_HALF_EXTENT,
            ),
            "bin": (
                2.0 * BIN_HALF_EXTENTS[0],
                2.0 * BIN_HALF_EXTENTS[1],
                2.0 * BIN_HALF_EXTENTS[2],
            ),
        }

        self.blue_cube: Any | None = None
        self.green_cube: Any | None = None
        self.sort_zone_pad: Any | None = None
        self.obstacle: Any | None = None

        if self.scenario == "multi_object_clutter":
            self.blue_cube = self._build_colored_cube("blue_cube", [0.18, 0.35, 0.85, 1.0])
            self.green_cube = self._build_colored_cube("green_cube", [0.15, 0.72, 0.35, 1.0])
            self.sort_zone_pad = self._build_tray_pad(
                name="sort_zone",
                base_rgba=[0.84, 0.56, 0.14, 1.0],
                rim_rgba=[0.98, 0.76, 0.34, 1.0],
            )
            self.sort_zone_pad.get_obj().set(
                "pos", array_to_string(np.array(SORT_ZONE_POSITION, dtype=np.float64))
            )
            self.obstacle, obs_bbox = self._build_blocking_obstacle()
            mujoco_objects.extend(
                [self.blue_cube, self.green_cube, self.sort_zone_pad, self.obstacle]
            )
            cube_bbox = (
                2.0 * CUBE_HALF_EXTENT,
                2.0 * CUBE_HALF_EXTENT,
                2.0 * CUBE_HALF_EXTENT,
            )
            self.scene_objects["blue_cube"] = self.blue_cube
            self.scene_objects["green_cube"] = self.green_cube
            self.scene_objects["sort_zone"] = self.sort_zone_pad
            self.scene_objects["obstacle"] = self.obstacle
            self.object_bboxes["blue_cube"] = cube_bbox
            self.object_bboxes["green_cube"] = cube_bbox
            self.object_bboxes["sort_zone"] = (
                2.0 * BIN_HALF_EXTENTS[0],
                2.0 * BIN_HALF_EXTENTS[1],
                2.0 * BIN_HALF_EXTENTS[2],
            )
            self.object_bboxes["obstacle"] = obs_bbox
        elif self.scenario == "blocking_obstacle":
            # Symmetric movable bridge/arch centered at local (0, 0): legs at +/-oy straddle
            # red_cube cleanly, flat roof at y=0 overhangs red_cube so pos_xyz == COM in XY.
            self.obstacle, obs_bbox = self._build_blocking_obstacle()
            mujoco_objects.append(self.obstacle)
            self.scene_objects["obstacle"] = self.obstacle
            self.object_bboxes["obstacle"] = obs_bbox
        elif self.enable_obstacle:
            self.obstacle = BoxObject(
                name="obstacle",
                size=list(OBSTACLE_HALF_EXTENTS),
                rgba=[0.35, 0.35, 0.38, 1.0],
                joints=None,
                rng=self.rng,
            )
            self.obstacle.get_obj().set("pos", array_to_string(np.array(OBSTACLE_POSITION)))
            mujoco_objects.append(self.obstacle)
            self.scene_objects["obstacle"] = self.obstacle
            self.object_bboxes["obstacle"] = (
                2.0 * OBSTACLE_HALF_EXTENTS[0],
                2.0 * OBSTACLE_HALF_EXTENTS[1],
                2.0 * OBSTACLE_HALF_EXTENTS[2],
            )

        if self.scenario == "multi_object_clutter":
            self.placement_initializer = None
        else:
            cube_x_range = [-0.08, 0.08]
            cube_y_range = [0.04, 0.16] if self.scenario == "swapped_layout" else [-0.14, -0.02]
            self.placement_initializer = UniformRandomSampler(
                name="RedCubeSampler",
                mujoco_objects=self.red_cube,
                x_range=cube_x_range,
                y_range=cube_y_range,
                rotation=[-0.35, 0.35],
                rotation_axis="z",
                ensure_object_boundary_in_range=False,
                ensure_valid_placement=True,
                reference_pos=self.table_offset,
                z_offset=0.002,
                rng=self.rng,
            )

        self.model = ManipulationTask(
            mujoco_arena=mujoco_arena,
            mujoco_robots=[robot.robot_model for robot in self.robots],
            mujoco_objects=mujoco_objects,
        )

    def _setup_references(self) -> None:
        super()._setup_references()
        self.object_body_ids = {
            name: self.sim.model.body_name2id(obj.root_body)
            for name, obj in self.scene_objects.items()
        }

        # For slippery_grasp (or explicit cube_friction), raise red_cube geom priority
        # above Panda fingerpads (priority=0) so MuJoCo's default fricmix="max" does
        # not mask the cube's low friction with the 2.0 fingerpad friction.
        if self.scenario == "slippery_grasp" or self.cube_friction is not None:
            mj_model = self.sim.model._model
            for geom_name in self.red_cube.contact_geoms:
                try:
                    gid = self.sim.model.geom_name2id(geom_name)
                    mj_model.geom_priority[gid] = 1
                except Exception:
                    continue

        # Raise movable blocking arch geom priority above table (priority=0, mu=1.0)
        # so BLOCKING_OBSTACLE_FRICTION (0.10) takes effect and the arch slides smoothly
        # without flipping over during push_aside.
        if self.obstacle is not None and self.is_object_movable("obstacle"):
            mj_model = self.sim.model._model
            for geom_name in self.obstacle.contact_geoms:
                try:
                    gid = self.sim.model.geom_name2id(geom_name)
                    mj_model.geom_priority[gid] = 1
                except Exception:
                    continue

        self._geom_to_entity = {}
        try:
            table_gid = self.sim.model.geom_name2id("table_collision")
            self._geom_to_entity[table_gid] = "table"
        except Exception:
            pass

        for name, obj in self.scene_objects.items():
            for geom_name in obj.contact_geoms:
                try:
                    gid = self.sim.model.geom_name2id(geom_name)
                    self._geom_to_entity[gid] = name
                except Exception:
                    continue

        gripper = self.robots[0].gripper["right"]
        for geom_list in gripper.important_geoms.values():
            for geom_name in geom_list:
                try:
                    gid = self.sim.model.geom_name2id(geom_name)
                    self._geom_to_entity[gid] = "gripper"
                except Exception:
                    continue
        for extra_grip_geom in ("gripper0_right_hand_collision",):
            try:
                gid = self.sim.model.geom_name2id(extra_grip_geom)
                self._geom_to_entity[gid] = "gripper"
            except Exception:
                continue

    def _compute_blocking_obstacle_pos(self, cube_pos: np.ndarray) -> np.ndarray:
        """Compute deterministic tabletop pose for symmetric blocking arch inside workspace."""
        ox, _ = self.perturbation.obstacle_offset_xy
        x_lo, x_hi = DEFAULT_NUDGE_WORKSPACE["x"]
        y_lo, y_hi = DEFAULT_NUDGE_WORKSPACE["y"]
        margin_x = BLOCKING_OBSTACLE_HALF_EXTENTS[0] + 0.01
        margin_y = BLOCKING_OBSTACLE_HALF_EXTENTS[1] + 0.01

        cand_x = float(cube_pos[0]) + float(ox)
        if cand_x < x_lo + margin_x or cand_x > x_hi - margin_x:
            cand_x = float(cube_pos[0]) - float(ox)
        cand_x = float(np.clip(cand_x, x_lo + margin_x, x_hi - margin_x))

        cand_y = float(np.clip(float(cube_pos[1]), y_lo + margin_y, y_hi - margin_y))

        obs_z = float(self.table_offset[2]) + BLOCKING_OBSTACLE_HALF_EXTENTS[2] + 0.001
        return np.array([cand_x, cand_y, obs_z], dtype=np.float64)

    def _reset_internal(self) -> None:
        super()._reset_internal()
        if not self.deterministic_reset and self.scenario == "multi_object_clutter":
            table_z = float(self.table_offset[2])
            cube_z = table_z + CUBE_HALF_EXTENT + 0.002

            def _z_quat_wxyz(yaw_rad: float) -> np.ndarray:
                return np.array(
                    [math.cos(0.5 * yaw_rad), 0.0, 0.0, math.sin(0.5 * yaw_rad)],
                    dtype=np.float64,
                )

            red_pos = np.array(
                [
                    float(self.rng.uniform(-0.03, 0.03)),
                    float(self.rng.uniform(-0.15, -0.12)),
                    cube_z,
                ],
                dtype=np.float64,
            )
            red_quat = _z_quat_wxyz(float(self.rng.uniform(-0.35, 0.35)))
            self.sim.data.set_joint_qpos(
                self.red_cube.joints[0], np.concatenate([red_pos, red_quat])
            )

            if self.blue_cube is not None and self.blue_cube.joints:
                blue_pos = np.array(
                    [
                        float(self.rng.uniform(-0.14, -0.10)),
                        float(self.rng.uniform(-0.04, -0.02)),
                        cube_z,
                    ],
                    dtype=np.float64,
                )
                blue_quat = _z_quat_wxyz(float(self.rng.uniform(-0.35, 0.35)))
                self.sim.data.set_joint_qpos(
                    self.blue_cube.joints[0], np.concatenate([blue_pos, blue_quat])
                )

            if self.green_cube is not None and self.green_cube.joints:
                green_pos = np.array(
                    [
                        float(self.rng.uniform(0.10, 0.14)),
                        float(self.rng.uniform(-0.04, -0.02)),
                        cube_z,
                    ],
                    dtype=np.float64,
                )
                green_quat = _z_quat_wxyz(float(self.rng.uniform(-0.35, 0.35)))
                self.sim.data.set_joint_qpos(
                    self.green_cube.joints[0], np.concatenate([green_pos, green_quat])
                )

            if self.obstacle is not None and self.obstacle.joints:
                obs_pos = self._compute_blocking_obstacle_pos(red_pos)
                obs_quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                self.sim.data.set_joint_qpos(
                    self.obstacle.joints[0],
                    np.concatenate([obs_pos, obs_quat_wxyz]),
                )
        elif not self.deterministic_reset and self.placement_initializer is not None:
            self.placement_initializer.rng = self.rng
            placements = self.placement_initializer.sample()
            cube_pos_placed: np.ndarray | None = None
            for obj_pos, obj_quat, obj in placements.values():
                if obj.joints:
                    pos_arr = np.array(obj_pos, dtype=np.float64)
                    self.sim.data.set_joint_qpos(
                        obj.joints[0],
                        np.concatenate([pos_arr, np.array(obj_quat, dtype=np.float64)]),
                    )
                    if obj is self.red_cube:
                        cube_pos_placed = pos_arr

            if (
                self.scenario == "blocking_obstacle"
                and self.obstacle is not None
                and self.obstacle.joints
                and cube_pos_placed is not None
            ):
                obs_pos = self._compute_blocking_obstacle_pos(cube_pos_placed)
                obs_quat_wxyz = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
                self.sim.data.set_joint_qpos(
                    self.obstacle.joints[0],
                    np.concatenate([obs_pos, obs_quat_wxyz]),
                )

    def step(self, action: np.ndarray) -> tuple[Any, float, bool, dict[str, Any]]:
        result = super().step(action)
        self.episode_steps += 1
        self.sync_viewer()
        return result

    def halt_immediately(self) -> None:
        """Zero actuator commands and arm joint velocities without advancing physics.

        Used on fail-closed runtime safety aborts (e.g. FORCE_LIMIT_EXCEEDED) so
        zero extra forward ``sim.step()`` ticks execute after threshold detection.
        """
        self.sim.data.ctrl[:] = 0.0
        arm_vel_idxs = self.robots[0]._ref_joint_vel_indexes
        self.sim.data.qvel[arm_vel_idxs] = 0.0
        mujoco.mj_forward(self.sim.model._model, self.sim.data._data)
        self.sync_viewer()

    def reset_seed(self, seed: int = 0) -> dict[str, Any]:
        """Deterministically reset robot and objects for a given integer seed.

        Executes ``RESET_SETTLE_STEPS`` (8) internal open-gripper settling ticks
        so tabletop objects rest stably before episode step 0. Exposes the exact
        settling tick count on ``self.last_reset_settle_steps`` and resets
        ``self.episode_steps`` to ``0`` once settled.
        """
        self.rng = np.random.default_rng(int(seed))
        if self.placement_initializer is not None:
            self.placement_initializer.rng = self.rng
        obs = self.reset()
        self.sync_viewer()
        # Open gripper and settle objects cleanly onto the table surface
        settle_action = np.array([0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -1.0], dtype=np.float64)
        for _ in range(RESET_SETTLE_STEPS):
            obs, _, _, _ = self.step(settle_action)
        self.last_reset_settle_steps = RESET_SETTLE_STEPS
        self.episode_steps = 0
        return obs

    def reward(self, action: np.ndarray | None = None) -> float:
        return 1.0 if self._check_success() else 0.0

    def get_ee_pose(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return world-frame (ee_pos, ee_quat_xyzw, ee_rot_mat)."""
        site_id = self.robots[0].eef_site_id["right"]
        pos = self.sim.data.site_xpos[site_id].copy()
        rot = self.sim.data.site_xmat[site_id].reshape(3, 3).copy()
        quat_xyzw = mat2quat(rot)
        return pos, quat_xyzw, rot

    def get_gripper_width(self) -> float:
        """Return total Panda parallel-jaw opening width in meters."""
        idxs = self.robots[0]._ref_gripper_joint_pos_indexes["right"]
        qpos = self.sim.data.qpos[idxs]
        return float(np.sum(np.abs(qpos)))

    def get_ee_force_norm(self) -> float:
        """Return Euclidean norm (Newtons) of Panda wrist force sensor."""
        force = np.asarray(self.robots[0].ee_force["right"], dtype=np.float64)
        return float(np.linalg.norm(force))

    def get_object_pose(self, name: str) -> tuple[np.ndarray, np.ndarray]:
        """Return world-frame (pos_xyz, quat_xyzw) for named scene object."""
        body_id = self.object_body_ids[name]
        pos = self.sim.data.body_xpos[body_id].copy()
        quat_wxyz = self.sim.data.body_xquat[body_id].copy()
        quat_xyzw = convert_quat(quat_wxyz, to="xyzw")
        return pos, quat_xyzw

    def get_object_com(self, name: str) -> np.ndarray:
        """Return world-frame center-of-mass position (xipos) for named scene object."""
        body_id = self.object_body_ids[name]
        return self.sim.data._data.xipos[body_id].copy()

    def get_object_linvel(self, name: str) -> np.ndarray:
        """Return linear velocity vector for a free-joint object (zeros if static)."""
        obj = self.scene_objects[name]
        if not obj.joints:
            return np.zeros(3, dtype=np.float64)
        vel = np.asarray(self.sim.data.get_joint_qvel(obj.joints[0]), dtype=np.float64)
        return vel[:3].copy()

    def is_object_movable(self, name: str) -> bool:
        """Return True iff the named object has a free/movable joint (not a static fixture)."""
        obj = self.scene_objects.get(name)
        return bool(obj is not None and obj.joints)

    def is_object_grasped(self, name: str) -> bool:
        """Check whether the Panda gripper holds ``name`` securely."""
        obj = self.scene_objects.get(name)
        if obj is None or not obj.joints:
            return False
        gripper = self.robots[0].gripper["right"]
        width = self.get_gripper_width()
        if width < 0.008 or width > 0.075:
            return False
        return bool(self._check_grasp(gripper=gripper, object_geoms=obj))

    def is_gripper_contacting(self, entity_name: str) -> bool:
        """Return True iff any Panda gripper geom currently contacts ``entity_name``."""
        for idx in range(int(self.sim.data.ncon)):
            c = self.sim.data.contact[idx]
            e1 = self._geom_to_entity.get(int(c.geom1))
            e2 = self._geom_to_entity.get(int(c.geom2))
            if (e1 == "gripper" and e2 == entity_name) or (e2 == "gripper" and e1 == entity_name):
                return True
        return False

    def get_contacts_by_object(self) -> dict[str, list[str]]:
        """Map each logical scene object name to sorted unique contacting entities."""
        contacts: dict[str, set[str]] = {name: set() for name in self.scene_objects}
        for idx in range(int(self.sim.data.ncon)):
            c = self.sim.data.contact[idx]
            e1 = self._geom_to_entity.get(int(c.geom1))
            e2 = self._geom_to_entity.get(int(c.geom2))
            if e1 is None or e2 is None or e1 == e2:
                continue
            if e1 in contacts:
                contacts[e1].add(e2)
            if e2 in contacts:
                contacts[e2].add(e1)
        return {name: sorted(peers) for name, peers in contacts.items()}

    def nudge_object(
        self,
        name: str,
        dxyz: tuple[float, float, float],
        *,
        workspace_bounds: dict[str, list[float]] | None = None,
        max_delta_m: float = MAX_NUDGE_DELTA_M,
    ) -> None:
        """Trusted experiment-harness perturbation API (never a System-2 planner skill).

        Shifts a movable object's position by ``dxyz`` with strict fail-closed
        validation on input types, hard-capped displacement magnitude
        (``<= MAX_NUDGE_DELTA_M``), and resulting workspace AABB containment.
        """
        if not isinstance(name, str):
            raise ValueError(f"Object name must be a string, got {type(name).__name__}")
        obj = self.scene_objects.get(name)
        if obj is None:
            raise KeyError(f"Unknown scene object: {name!r}")
        if not self.is_object_movable(name):
            raise ValueError(f"Object {name!r} is static/immovable and cannot be nudged")

        if isinstance(max_delta_m, (bool, np.bool_)) or not isinstance(max_delta_m, numbers.Real):
            raise ValueError("max_delta_m must be a positive finite real number")
        try:
            max_mag = float(max_delta_m)
        except (OverflowError, TypeError, ValueError) as exc:
            raise ValueError(f"Invalid max_delta_m: {exc}") from exc
        if not math.isfinite(max_mag) or max_mag <= 0.0:
            raise ValueError("max_delta_m must be a positive finite real number")
        if max_mag > MAX_NUDGE_DELTA_M:
            raise ValueError(
                f"max_delta_m={max_mag:.4f} m exceeds hard cap MAX_NUDGE_DELTA_M="
                f"{MAX_NUDGE_DELTA_M:.4f} m"
            )

        if not isinstance(dxyz, (tuple, list, np.ndarray)) or len(dxyz) != 3:
            raise ValueError("dxyz must be a 3-element sequence of finite numbers")
        coords: list[float] = []
        for elem in dxyz:
            if isinstance(elem, (bool, np.bool_)) or not isinstance(elem, numbers.Real):
                raise ValueError(
                    f"dxyz elements must be finite real numbers, got {type(elem).__name__}"
                )
            try:
                val = float(elem)
            except (OverflowError, TypeError, ValueError) as exc:
                raise ValueError(f"dxyz element cannot be represented as finite float: {exc}") from exc
            if not math.isfinite(val):
                raise ValueError("dxyz elements must be finite (no NaN or Inf)")
            coords.append(val)

        delta = np.array(coords, dtype=np.float64)
        mag = float(np.linalg.norm(delta))
        if mag > max_mag:
            raise ValueError(
                f"Nudge displacement magnitude {mag:.4f} m exceeds max_delta_m={max_mag:.4f} m"
            )

        qpos = np.asarray(self.sim.data.get_joint_qpos(obj.joints[0]), dtype=np.float64).copy()
        new_pos = qpos[:3] + delta
        bounds = workspace_bounds or DEFAULT_NUDGE_WORKSPACE
        for idx, axis in enumerate(("x", "y", "z")):
            lo, hi = float(bounds[axis][0]), float(bounds[axis][1])
            if float(new_pos[idx]) < lo or float(new_pos[idx]) > hi:
                raise ValueError(
                    f"Nudged position {tuple(float(v) for v in new_pos)} violates workspace "
                    f"bound on axis '{axis}' [{lo}, {hi}]"
                )

        qpos[:3] = new_pos
        self.sim.data.set_joint_qpos(obj.joints[0], qpos)
        self.sim.forward()
        self.sync_viewer()

    def set_object_friction(
        self,
        name: str,
        friction: tuple[float, float, float],
        *,
        priority: int,
    ) -> None:
        """Update contact geom friction and priority on a movable scene object fail-closed."""
        if not isinstance(name, str) or name not in self.scene_objects:
            raise ValueError(f"Unknown scene object: {name!r}")
        if not self.is_object_movable(name):
            raise ValueError(f"Object {name!r} is static/immovable and cannot change friction")

        if isinstance(priority, (bool, np.bool_)) or not isinstance(priority, numbers.Integral):
            raise ValueError(f"priority must be 0 or 1, got {type(priority).__name__}")
        prio_int = int(priority)
        if prio_int not in (0, 1):
            raise ValueError(f"priority must be 0 or 1, got {prio_int}")

        if not isinstance(friction, (tuple, list, np.ndarray)) or len(friction) != 3:
            raise ValueError("friction must be a 3-element sequence of positive finite floats")
        fric_vals: list[float] = []
        for elem in friction:
            if isinstance(elem, (bool, np.bool_)) or not isinstance(elem, numbers.Real):
                raise ValueError(
                    f"friction elements must be positive finite numbers, got {type(elem).__name__}"
                )
            try:
                val = float(elem)
            except (OverflowError, TypeError, ValueError) as exc:
                raise ValueError(f"friction element cannot be converted to float: {exc}") from exc
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"friction elements must be strictly positive and finite, got {val}")
            fric_vals.append(val)

        fric_arr = np.array(fric_vals, dtype=np.float64)
        obj = self.scene_objects[name]
        mj_model = self.sim.model._model
        for geom_name in obj.contact_geoms:
            gid = self.sim.model.geom_name2id(geom_name)
            mj_model.geom_friction[gid] = fric_arr
            mj_model.geom_priority[gid] = prio_int
        self.sim.forward()
        self.sync_viewer()

    def render_camera_rgb(
        self,
        camera: str = "agentview",
        width: int | None = None,
        height: int | None = None,
    ) -> np.ndarray:
        """Render an upright (H, W, 3) uint8 RGB image from the named camera."""
        if self._darwin_passive_viewer or not self.has_offscreen_renderer:
            raise RuntimeError(
                "Offscreen RGB rendering (render_rgb) is disabled while viewer=True on "
                "macOS mjpython to avoid Cocoa worker-thread NSWindow crashes. Use "
                "viewer=False under '.venv/bin/python' for headless RGB/MP4 rendering."
            )
        w = int(width or self.camera_width)
        h = int(height or self.camera_height)
        frame = self.sim.render(width=w, height=h, camera_name=camera)
        # robosuite uses OpenGL bottom-up image convention; flip to standard top-down RGB.
        return np.ascontiguousarray(frame[::-1], dtype=np.uint8)

    def close(self) -> None:
        """Close passive viewer (if any) and MuJoCo/OpenGL contexts cleanly."""
        if self._passive_viewer is not None:
            try:
                self._passive_viewer.close()
            finally:
                self._passive_viewer = None
        super().close()

    def _check_success(
        self,
        target_object: str = "red_cube",
        destination: str = "bin",
    ) -> bool:
        """Return True iff target_object rests cleanly on destination and is not held."""
        if target_object not in self.scene_objects or destination not in self.scene_objects:
            return False
        if target_object == destination:
            return False
        if self.is_object_grasped(target_object):
            return False
        cube_pos, _ = self.get_object_pose(target_object)
        dest_pos, _ = self.get_object_pose(destination)
        speed = float(np.linalg.norm(self.get_object_linvel(target_object)))

        if self.is_object_movable(destination):
            if destination not in ALLOWED_TARGET_OBJECTS:
                return False
            if self.is_object_grasped(destination):
                return False
            xy_dist = float(np.linalg.norm(cube_pos[:2] - dest_pos[:2]))
            dest_speed = float(np.linalg.norm(self.get_object_linvel(destination)))
            return (
                xy_dist < STACK_CONTAINMENT_TOL_XY
                and float(cube_pos[2]) > float(dest_pos[2]) + STACK_MIN_Z_DELTA
                and speed < 0.05
                and dest_speed < 0.05
            )

        dest_bbox = self.object_bboxes[destination]
        dest_top_z = float(dest_pos[2]) + 0.5 * float(dest_bbox[2])
        dx = abs(float(cube_pos[0] - dest_pos[0]))
        dy = abs(float(cube_pos[1] - dest_pos[1]))
        return (
            dx <= BIN_CONTAINMENT_TOL_XY
            and dy <= BIN_CONTAINMENT_TOL_XY
            and (dest_top_z - 0.008) <= float(cube_pos[2]) <= (dest_top_z + 0.047)
            and speed < 0.05
        )
