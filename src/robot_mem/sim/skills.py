"""Deterministic OSC_POSE low-level control primitives (System-1 skills).

Every step executes through ``StepContext.step(action, speed_scale)`` so that
``SafetyGate.clamp_action``, ``SafetyGate.clamp_action_to_workspace``,
``SafetyGate.check_force``, and rollout recording are enforced unconditionally
on every single ``env.step()``.
"""

from __future__ import annotations

import math
import numbers
from dataclasses import dataclass
from typing import Callable

import numpy as np
from scipy.spatial.transform import Rotation

from robot_mem.contracts import (
    ALLOWED_TARGET_OBJECTS,
    GraspCall,
    MoveToCall,
    PlaceCall,
    PushAsideCall,
    SafetyError,
    SkillCall,
    SkillStatus,
)
from robot_mem.sim.env import (
    BIN_CONTAINMENT_TOL_XY,
    CUBE_HALF_EXTENT,
    STACK_CONTAINMENT_TOL_XY,
    STACK_MIN_Z_DELTA,
    TabletopPickPlaceEnv,
)
from robot_mem.sim.safety import DEFAULT_WORKSPACE_BOUNDS
from robot_mem.sim.verifier import ExecutionMetrics

# Canonical Panda top-down orientation (EE +Z pointing straight down -Z_world)
_R_TOP_DOWN = np.diag([1.0, -1.0, -1.0]).astype(np.float64)

_POS_GAIN = 10.0
_ORI_GAIN = 2.5
_POS_TOL = 0.014
_DESCEND_POS_TOL = 0.012

_BUDGET_MOVE_TO = 120
_BUDGET_GRASP = 240
_BUDGET_PLACE = 240
_BUDGET_PLACE_STACK = 360
_BUDGET_PUSH = 240


@dataclass(frozen=True)
class SkillExecutionOutcome:
    """Internal return record from a System-1 skill executor."""

    ok: bool
    status: SkillStatus
    verifier_signal: str
    steps_taken: int
    safety_error: SafetyError | None = None


class ForceAbortException(Exception):
    """Raised internally when SafetyGate aborts execution on excess EE force."""

    def __init__(self, error: SafetyError, steps_taken: int) -> None:
        super().__init__(error.message)
        self.error = error
        self.steps_taken = steps_taken


class StepContext:
    """Bounded stepping harness that enforces SafetyGate clamps and force aborts."""

    def __init__(
        self,
        env: TabletopPickPlaceEnv,
        step_fn: Callable[[np.ndarray, float], SafetyError | None],
        max_steps: int,
        speed_scale: float,
        workspace_bounds: dict[str, list[float]],
        *,
        step_callback: Callable[[int], None] | None = None,
        step_callback_every: int = 3,
    ) -> None:
        if step_callback is not None and not callable(step_callback):
            raise ValueError("step_callback must be callable or None")
        if (
            isinstance(step_callback_every, (bool, np.bool_))
            or not isinstance(step_callback_every, numbers.Integral)
            or int(step_callback_every) < 1
        ):
            raise ValueError("step_callback_every must be a non-bool integer >= 1")
        self.env = env
        self._step_fn = step_fn
        self.max_steps = int(max_steps)
        self.speed_scale = float(speed_scale)
        self.workspace_bounds = {axis: list(workspace_bounds[axis]) for axis in ("x", "y", "z")}
        self.ws_lo = np.array(
            [self.workspace_bounds["x"][0], self.workspace_bounds["y"][0], self.workspace_bounds["z"][0]],
            dtype=np.float64,
        )
        self.ws_hi = np.array(
            [self.workspace_bounds["x"][1], self.workspace_bounds["y"][1], self.workspace_bounds["z"][1]],
            dtype=np.float64,
        )
        self._step_callback = step_callback
        self._step_callback_every = int(step_callback_every)
        self.steps_taken = 0

    @property
    def remaining(self) -> int:
        return self.max_steps - self.steps_taken

    def point_within_workspace(self, pt: np.ndarray) -> str | None:
        """Return violating axis name if ``pt`` is outside workspace bounds, else None."""
        for idx, axis in enumerate(("x", "y", "z")):
            val = float(pt[idx])
            lo, hi = self.workspace_bounds[axis]
            if not math.isfinite(val) or val < lo or val > hi:
                return axis
        return None

    def step(self, action: np.ndarray) -> bool:
        """Execute one clamped/force-checked step. Returns False on step budget exhaustion."""
        if self.steps_taken >= self.max_steps:
            return False
        self.steps_taken += 1
        force_err = self._step_fn(action, self.speed_scale)
        if force_err is not None:
            raise ForceAbortException(force_err, self.steps_taken)
        if self._step_callback is not None and (self.steps_taken % self._step_callback_every == 0):
            self._step_callback(self.steps_taken)
        return True


def _target_rotation(yaw_rad: float = 0.0, pitch_deg: float = 0.0) -> np.ndarray:
    """Build world-frame target EE rotation matrix from yaw and approach pitch."""
    r_yaw = Rotation.from_euler("z", yaw_rad, degrees=False).as_matrix()
    r_pitch = Rotation.from_euler("y", pitch_deg, degrees=True).as_matrix()
    return r_yaw @ r_pitch @ _R_TOP_DOWN


def _extract_yaw_rad(quat_xyzw: np.ndarray) -> float:
    """Extract Z-axis yaw (radians) from an XYZW quaternion, folded to [-pi/4, pi/4]."""
    rot_mat = Rotation.from_quat(quat_xyzw).as_matrix()
    yaw = float(math.atan2(rot_mat[1, 0], rot_mat[0, 0]))
    # A symmetric square cube has 90-deg rotational symmetry; wrap to [-pi/4, pi/4]
    # so the Panda wrist never rotates excessively.
    half_turn = math.pi / 2.0
    yaw = ((yaw + half_turn / 2.0) % half_turn) - half_turn / 2.0
    return yaw


def _compute_pose_action(
    env: TabletopPickPlaceEnv,
    target_pos: np.ndarray,
    target_rot: np.ndarray,
    gripper_cmd: float,
    speed_scale: float,
    ws_lo: np.ndarray,
    ws_hi: np.ndarray,
) -> tuple[np.ndarray, float]:
    """Compute 7-DoF OSC_POSE delta action toward workspace-clamped target pose."""
    safe_target = np.clip(target_pos, ws_lo, ws_hi)
    ee_pos, _, ee_rot = env.get_ee_pose()
    pos_err = safe_target - ee_pos
    pos_dist = float(np.linalg.norm(pos_err))

    rot_err_mat = target_rot @ ee_rot.T
    rotvec_err = Rotation.from_matrix(rot_err_mat).as_rotvec()

    pos_cmd = np.clip(_POS_GAIN * pos_err, -speed_scale, speed_scale)
    ori_cmd = np.clip(_ORI_GAIN * rotvec_err, -speed_scale, speed_scale)
    action = np.array(
        [
            pos_cmd[0],
            pos_cmd[1],
            pos_cmd[2],
            ori_cmd[0],
            ori_cmd[1],
            ori_cmd[2],
            gripper_cmd,
        ],
        dtype=np.float64,
    )
    return action, pos_dist


def _servo_to_pose(
    ctx: StepContext,
    target_pos: np.ndarray,
    target_rot: np.ndarray,
    gripper_cmd: float,
    *,
    pos_tol: float = _POS_TOL,
    max_phase_steps: int = 80,
    speed_override: float | None = None,
    abort_if: Callable[[], bool] | None = None,
    on_step: Callable[[int], None] | None = None,
) -> tuple[bool, bool]:
    """Servo EE toward target pose. Returns ``(reached, aborted_by_predicate)``."""
    safe_target = np.clip(target_pos, ctx.ws_lo, ctx.ws_hi)
    eff_speed = ctx.speed_scale if speed_override is None else min(ctx.speed_scale, float(speed_override))
    for phase_tick in range(1, max_phase_steps + 1):
        if abort_if is not None and abort_if():
            return False, True
        action, dist = _compute_pose_action(
            ctx.env, safe_target, target_rot, gripper_cmd, eff_speed, ctx.ws_lo, ctx.ws_hi
        )
        if dist <= pos_tol:
            return True, False
        if not ctx.step(action):
            return False, False
        if on_step is not None:
            on_step(phase_tick)
    _, final_dist = _compute_pose_action(
        ctx.env, safe_target, target_rot, gripper_cmd, eff_speed, ctx.ws_lo, ctx.ws_hi
    )
    return final_dist <= pos_tol * 1.35, False


def _hold_gripper(
    ctx: StepContext,
    hold_pos: np.ndarray,
    target_rot: np.ndarray,
    gripper_cmd: float,
    steps: int,
) -> bool:
    """Hold current pose while actuating gripper for ``steps`` control cycles."""
    safe_hold = np.clip(hold_pos, ctx.ws_lo, ctx.ws_hi)
    for _ in range(steps):
        action, _ = _compute_pose_action(
            ctx.env,
            safe_hold,
            target_rot,
            gripper_cmd,
            min(ctx.speed_scale, 0.35),
            ctx.ws_lo,
            ctx.ws_hi,
        )
        if not ctx.step(action):
            return False
    return True


def execute_move_to(
    env: TabletopPickPlaceEnv,
    call: MoveToCall,
    step_fn: Callable[[np.ndarray, float], SafetyError | None],
    workspace_bounds: dict[str, list[float]] | None = None,
    *,
    step_callback: Callable[[int], None] | None = None,
    step_callback_every: int = 3,
) -> SkillExecutionOutcome:
    """Move end-effector smoothly to ``call.target_xyz``."""
    ws = workspace_bounds or DEFAULT_WORKSPACE_BOUNDS
    ctx = StepContext(
        env,
        step_fn,
        _BUDGET_MOVE_TO,
        call.speed_scale,
        ws,
        step_callback=step_callback,
        step_callback_every=step_callback_every,
    )
    target_pos = np.clip(np.array(call.target_xyz, dtype=np.float64), ctx.ws_lo, ctx.ws_hi)
    holding = any(env.is_object_grasped(n) for n in env.scene_objects)
    gripper_cmd = 1.0 if holding else -1.0
    target_rot = _target_rotation(0.0, 0.0)

    try:
        reached, _ = _servo_to_pose(
            ctx,
            target_pos,
            target_rot,
            gripper_cmd,
            pos_tol=_POS_TOL,
            max_phase_steps=_BUDGET_MOVE_TO,
        )
    except ForceAbortException as exc:
        return SkillExecutionOutcome(
            ok=False,
            status="EXECUTION_FAILED",
            verifier_signal="collision_force_exceeded",
            steps_taken=exc.steps_taken,
            safety_error=exc.error,
        )

    if reached:
        return SkillExecutionOutcome(
            ok=True,
            status="SUCCESS",
            verifier_signal="ok",
            steps_taken=ctx.steps_taken,
        )
    if ctx.remaining <= 0:
        return SkillExecutionOutcome(
            ok=False,
            status="TIMEOUT",
            verifier_signal="timeout",
            steps_taken=ctx.steps_taken,
        )
    return SkillExecutionOutcome(
        ok=False,
        status="EXECUTION_FAILED",
        verifier_signal="target_not_reached",
        steps_taken=ctx.steps_taken,
    )


def execute_grasp(
    env: TabletopPickPlaceEnv,
    call: GraspCall,
    step_fn: Callable[[np.ndarray, float], SafetyError | None],
    workspace_bounds: dict[str, list[float]] | None = None,
    *,
    metrics: ExecutionMetrics | None = None,
    on_descent_step: Callable[[int], None] | None = None,
    step_callback: Callable[[int], None] | None = None,
    step_callback_every: int = 3,
) -> SkillExecutionOutcome:
    """Hover over target, descend with offsets/pitch, close gripper, lift, and verify."""
    ws = workspace_bounds or DEFAULT_WORKSPACE_BOUNDS
    ctx = StepContext(
        env,
        step_fn,
        _BUDGET_GRASP,
        call.speed_scale,
        ws,
        step_callback=step_callback,
        step_callback_every=step_callback_every,
    )
    z_min, z_max = ctx.workspace_bounds["z"]
    obj_pos, obj_quat = env.get_object_pose(call.target)
    table_z = float(env.table_offset[2])

    yaw = _extract_yaw_rad(obj_quat)
    pitch = call.approach_pitch_deg if call.approach == "angled" else 0.0
    target_rot = _target_rotation(yaw_rad=yaw, pitch_deg=pitch)

    grasp_z = min(max(table_z + 0.008, float(obj_pos[2]) + float(call.z_offset)), z_max)
    grasp_z = max(grasp_z, z_min)
    hover_z = max(grasp_z, min(float(obj_pos[2]) + 0.12, z_max))
    lift_z = max(grasp_z, min(float(obj_pos[2]) + 0.14, z_max))

    hover_pos = np.array([obj_pos[0], obj_pos[1], hover_z], dtype=np.float64)
    grasp_pos = np.array([obj_pos[0], obj_pos[1], grasp_z], dtype=np.float64)
    lift_pos = np.array([obj_pos[0], obj_pos[1], lift_z], dtype=np.float64)

    try:
        # Phase 1: pre-grasp hover with open gripper
        reached_hover, _ = _servo_to_pose(
            ctx, hover_pos, target_rot, -1.0, pos_tol=0.018, max_phase_steps=75
        )
        if not reached_hover and ctx.remaining <= 0:
            return SkillExecutionOutcome(
                ok=False,
                status="TIMEOUT",
                verifier_signal="timeout",
                steps_taken=ctx.steps_taken,
            )

        # Refresh live target pose right before descent and verify workspace bounds
        live_pos, _ = env.get_object_pose(call.target)
        if metrics is not None:
            metrics.pre_descent_target_pos = (
                float(live_pos[0]),
                float(live_pos[1]),
                float(live_pos[2]),
            )

        live_grasp_z = min(max(table_z + 0.008, float(live_pos[2]) + float(call.z_offset)), z_max)
        live_target = np.array([live_pos[0], live_pos[1], live_grasp_z], dtype=np.float64)
        bad_axis = ctx.point_within_workspace(live_target)
        if bad_axis is not None:
            return SkillExecutionOutcome(
                ok=False,
                status="EXECUTION_FAILED",
                verifier_signal="target_not_reached",
                steps_taken=ctx.steps_taken,
                safety_error=SafetyError(
                    code="OUT_OF_WORKSPACE",
                    message=(
                        f"Live target {tuple(float(v) for v in live_target)} moved outside "
                        f"workspace bound on axis '{bad_axis}' {ctx.workspace_bounds[bad_axis]}."
                    ),
                    field="target",
                    bounds={axis: list(ctx.workspace_bounds[axis]) for axis in ("x", "y", "z")},
                ),
            )
        grasp_pos = live_target
        lift_pos = np.array(
            [live_pos[0], live_pos[1], max(live_grasp_z, min(float(live_pos[2]) + 0.14, z_max))],
            dtype=np.float64,
        )

        # Phase 2: descend to grasp pose with open gripper; halt cleanly on obstacle contact
        def _hit_obstacle() -> bool:
            return (
                "obstacle" in env.scene_objects
                and call.target != "obstacle"
                and env.is_gripper_contacting("obstacle")
            )

        reached_grasp, hit_obstacle = _servo_to_pose(
            ctx,
            grasp_pos,
            target_rot,
            -1.0,
            pos_tol=_DESCEND_POS_TOL,
            max_phase_steps=65,
            abort_if=_hit_obstacle,
            on_step=on_descent_step,
        )

        # Measure target shift occurring during descent (before fingers close)
        post_desc_pos, _ = env.get_object_pose(call.target)
        if metrics is not None:
            metrics.post_descent_target_pos = (
                float(post_desc_pos[0]),
                float(post_desc_pos[1]),
                float(post_desc_pos[2]),
            )
            metrics.target_displacement_m = float(
                np.linalg.norm(post_desc_pos[:2] - live_pos[:2])
            )

        if hit_obstacle:
            if metrics is not None:
                metrics.obstacle_contact_during_skill = True
            return SkillExecutionOutcome(
                ok=False,
                status="EXECUTION_FAILED",
                verifier_signal="blocked_by_obstacle",
                steps_taken=ctx.steps_taken,
            )

        if not reached_grasp and ctx.remaining <= 0:
            return SkillExecutionOutcome(
                ok=False,
                status="TIMEOUT",
                verifier_signal="timeout",
                steps_taken=ctx.steps_taken,
            )

        # Phase 3: close gripper firmly while holding position
        if not _hold_gripper(ctx, grasp_pos, target_rot, 1.0, steps=18):
            return SkillExecutionOutcome(
                ok=False,
                status="TIMEOUT",
                verifier_signal="timeout",
                steps_taken=ctx.steps_taken,
            )

        # Record pre-lift grasp engagement (detects real slip during Phase 4 lift)
        if metrics is not None:
            metrics.grasped_before_lift = env.is_object_grasped(call.target)

        # Phase 4: lift vertically while keeping gripper closed
        reached_lift, _ = _servo_to_pose(
            ctx, lift_pos, target_rot, 1.0, pos_tol=0.02, max_phase_steps=65
        )
        if not reached_lift and ctx.remaining <= 0:
            return SkillExecutionOutcome(
                ok=False,
                status="TIMEOUT",
                verifier_signal="timeout",
                steps_taken=ctx.steps_taken,
            )
    except ForceAbortException as exc:
        return SkillExecutionOutcome(
            ok=False,
            status="EXECUTION_FAILED",
            verifier_signal="collision_force_exceeded",
            steps_taken=exc.steps_taken,
            safety_error=exc.error,
        )

    post_pos, _ = env.get_object_pose(call.target)
    grasped = env.is_object_grasped(call.target)
    lifted = float(post_pos[2]) > table_z + 0.05
    if grasped and lifted:
        return SkillExecutionOutcome(
            ok=True,
            status="SUCCESS",
            verifier_signal="ok",
            steps_taken=ctx.steps_taken,
        )
    return SkillExecutionOutcome(
        ok=False,
        status="EXECUTION_FAILED",
        verifier_signal="gripper_closed_empty_after_lift",
        steps_taken=ctx.steps_taken,
    )


def execute_place(
    env: TabletopPickPlaceEnv,
    call: PlaceCall,
    held_object: str,
    step_fn: Callable[[np.ndarray, float], SafetyError | None],
    workspace_bounds: dict[str, list[float]] | None = None,
    *,
    metrics: ExecutionMetrics | None = None,
    step_callback: Callable[[int], None] | None = None,
    step_callback_every: int = 3,
) -> SkillExecutionOutcome:
    """Transport held object over destination, descend, open gripper, and retreat."""
    ws = workspace_bounds or DEFAULT_WORKSPACE_BOUNDS
    is_stacking = (
        call.target_xyz is None
        and call.destination in ALLOWED_TARGET_OBJECTS
        and env.is_object_movable(call.destination)
    )
    budget = _BUDGET_PLACE_STACK if is_stacking else _BUDGET_PLACE
    ctx = StepContext(
        env,
        step_fn,
        budget,
        call.speed_scale,
        ws,
        step_callback=step_callback,
        step_callback_every=step_callback_every,
    )
    z_min, z_max = ctx.workspace_bounds["z"]
    dest_pos, _ = env.get_object_pose(call.destination)
    dest_bbox = env.object_bboxes[call.destination]
    held_bbox = env.object_bboxes[held_object]

    if call.target_xyz is not None:
        tx, ty, surface_z = (
            float(call.target_xyz[0]),
            float(call.target_xyz[1]),
            float(call.target_xyz[2]),
        )
    else:
        tx = float(dest_pos[0])
        ty = float(dest_pos[1])
        surface_z = float(dest_pos[2]) + 0.5 * float(dest_bbox[2])

    held_half_z = 0.5 * float(held_bbox[2])
    if is_stacking:
        release_z = min(max(surface_z + CUBE_HALF_EXTENT + 0.008, z_min), z_max)
        hover_z = max(release_z, min(surface_z + 0.12, z_max))
        retreat_z = max(release_z, min(release_z + 0.12, z_max))
    else:
        release_z = min(max(surface_z + float(call.release_height) + held_half_z, z_min), z_max)
        hover_z = max(release_z, min(surface_z + 0.16, z_max))
        retreat_z = max(release_z, min(surface_z + 0.16, z_max))

    hover_pos = np.array([tx, ty, hover_z], dtype=np.float64)
    release_pos = np.array([tx, ty, release_z], dtype=np.float64)
    retreat_pos = np.array([tx, ty, retreat_z], dtype=np.float64)
    target_rot = _target_rotation(0.0, 0.0)

    def dropped_mid_transit() -> bool:
        return not env.is_object_grasped(held_object)

    try:
        # Phase 1: transit to hover above destination
        reached_hover, dropped = _servo_to_pose(
            ctx,
            hover_pos,
            target_rot,
            1.0,
            pos_tol=0.010 if is_stacking else 0.018,
            max_phase_steps=100 if is_stacking else 85,
            abort_if=dropped_mid_transit,
        )
        if dropped:
            return SkillExecutionOutcome(
                ok=False,
                status="EXECUTION_FAILED",
                verifier_signal="object_dropped",
                steps_taken=ctx.steps_taken,
            )
        if not reached_hover and ctx.remaining <= 0:
            return SkillExecutionOutcome(
                ok=False,
                status="TIMEOUT",
                verifier_signal="timeout",
                steps_taken=ctx.steps_taken,
            )

        if is_stacking:
            # Re-read live base cube pose directly before slow precision descent
            live_dest_pos, _ = env.get_object_pose(call.destination)
            tx = float(live_dest_pos[0])
            ty = float(live_dest_pos[1])
            surface_z = float(live_dest_pos[2]) + 0.5 * float(dest_bbox[2])
            release_z = min(max(surface_z + CUBE_HALF_EXTENT + 0.008, z_min), z_max)
            retreat_z = max(release_z, min(release_z + 0.12, z_max))
            release_pos = np.array([tx, ty, release_z], dtype=np.float64)
            retreat_pos = np.array([tx, ty, retreat_z], dtype=np.float64)

        # Phase 2: descend cleanly to release height (slow precision descent for stacking)
        reached_release, dropped = _servo_to_pose(
            ctx,
            release_pos,
            target_rot,
            1.0,
            pos_tol=0.007 if is_stacking else 0.014,
            max_phase_steps=95 if is_stacking else 65,
            speed_override=min(call.speed_scale, 0.30) if is_stacking else None,
            abort_if=dropped_mid_transit,
        )
        if dropped:
            return SkillExecutionOutcome(
                ok=False,
                status="EXECUTION_FAILED",
                verifier_signal="object_dropped",
                steps_taken=ctx.steps_taken,
            )
        if not reached_release and ctx.remaining <= 0:
            return SkillExecutionOutcome(
                ok=False,
                status="TIMEOUT",
                verifier_signal="timeout",
                steps_taken=ctx.steps_taken,
            )

        # Phase 3: open gripper gently to release object (extra settle ticks for stacking)
        if not _hold_gripper(ctx, release_pos, target_rot, -1.0, steps=14):
            return SkillExecutionOutcome(
                ok=False,
                status="TIMEOUT",
                verifier_signal="timeout",
                steps_taken=ctx.steps_taken,
            )
        if is_stacking:
            if not _hold_gripper(ctx, release_pos, target_rot, -1.0, steps=min(10, ctx.remaining)):
                return SkillExecutionOutcome(
                    ok=False,
                    status="TIMEOUT",
                    verifier_signal="timeout",
                    steps_taken=ctx.steps_taken,
                )

        # Phase 4: retract straight upward cleanly so fingers never clip the cube
        reached_retreat, _ = _servo_to_pose(
            ctx,
            retreat_pos,
            target_rot,
            -1.0,
            pos_tol=0.020 if is_stacking else 0.025,
            max_phase_steps=60 if is_stacking else 50,
            speed_override=min(call.speed_scale, 0.35) if is_stacking else None,
        )
        if not reached_retreat and ctx.remaining <= 0:
            return SkillExecutionOutcome(
                ok=False,
                status="TIMEOUT",
                verifier_signal="timeout",
                steps_taken=ctx.steps_taken,
            )

        # Brief settle so cube comes to rest on destination
        _hold_gripper(ctx, retreat_pos, target_rot, -1.0, steps=min(10, ctx.remaining))
    except ForceAbortException as exc:
        return SkillExecutionOutcome(
            ok=False,
            status="EXECUTION_FAILED",
            verifier_signal="collision_force_exceeded",
            steps_taken=exc.steps_taken,
            safety_error=exc.error,
        )

    final_pos, _ = env.get_object_pose(held_object)
    still_held = env.is_object_grasped(held_object)
    if is_stacking:
        final_dest_pos, _ = env.get_object_pose(call.destination)
        xy_dist = float(np.linalg.norm(final_pos[:2] - final_dest_pos[:2]))
        if metrics is not None:
            metrics.final_bin_xy_error = xy_dist
        held_speed = float(np.linalg.norm(env.get_object_linvel(held_object)))
        dest_speed = float(np.linalg.norm(env.get_object_linvel(call.destination)))
        if (
            not still_held
            and xy_dist < STACK_CONTAINMENT_TOL_XY
            and float(final_pos[2]) > float(final_dest_pos[2]) + STACK_MIN_Z_DELTA
            and held_speed < 0.05
            and dest_speed < 0.05
        ):
            return SkillExecutionOutcome(
                ok=True,
                status="SUCCESS",
                verifier_signal="ok",
                steps_taken=ctx.steps_taken,
            )
        return SkillExecutionOutcome(
            ok=False,
            status="EXECUTION_FAILED",
            verifier_signal="target_not_reached",
            steps_taken=ctx.steps_taken,
        )

    err_x = abs(float(final_pos[0]) - tx)
    err_y = abs(float(final_pos[1]) - ty)
    if metrics is not None:
        metrics.final_bin_xy_error = max(err_x, err_y)

    if not still_held and err_x <= BIN_CONTAINMENT_TOL_XY and err_y <= BIN_CONTAINMENT_TOL_XY:
        return SkillExecutionOutcome(
            ok=True,
            status="SUCCESS",
            verifier_signal="ok",
            steps_taken=ctx.steps_taken,
        )
    return SkillExecutionOutcome(
        ok=False,
        status="EXECUTION_FAILED",
        verifier_signal="target_not_reached",
        steps_taken=ctx.steps_taken,
    )


def execute_push_aside(
    env: TabletopPickPlaceEnv,
    call: PushAsideCall,
    step_fn: Callable[[np.ndarray, float], SafetyError | None],
    workspace_bounds: dict[str, list[float]] | None = None,
    *,
    step_callback: Callable[[int], None] | None = None,
    step_callback_every: int = 3,
) -> SkillExecutionOutcome:
    """Approach side of target with closed fingers, push by (dx, dy), and retreat."""
    ws = workspace_bounds or DEFAULT_WORKSPACE_BOUNDS
    ctx = StepContext(
        env,
        step_fn,
        _BUDGET_PUSH,
        call.speed_scale,
        ws,
        step_callback=step_callback,
        step_callback_every=step_callback_every,
    )
    z_min, z_max = ctx.workspace_bounds["z"]
    start_pos, _ = env.get_object_pose(call.target)
    com_pos = env.get_object_com(call.target)
    table_z = float(env.table_offset[2])

    push_vec = np.array([float(call.dx), float(call.dy)], dtype=np.float64)
    push_dist = float(np.linalg.norm(push_vec))
    if push_dist < 1e-6:
        return SkillExecutionOutcome(
            ok=False,
            status="EXECUTION_FAILED",
            verifier_signal="target_not_reached",
            steps_taken=0,
        )

    unit_dir = push_vec / push_dist
    bbox = env.object_bboxes[call.target]
    half_along = abs(float(unit_dir[0])) * (bbox[0] * 0.5) + abs(float(unit_dir[1])) * (bbox[1] * 0.5)
    standoff = max(0.065, half_along + 0.042)
    # For tall bridge/arch obstacles (bbox_z > 0.06 m), push near the lower roof / COM
    # clear of low tabletop cubes so the arch glides aside smoothly without flipping.
    is_tall_arch = bbox[2] > 0.06
    raw_push_z = float(start_pos[2]) + 0.28 * bbox[2] if is_tall_arch else float(com_pos[2])
    push_z = min(max(table_z + 0.024, raw_push_z, z_min), z_max)
    hover_z = max(push_z, min(push_z + 0.11, z_max))
    retreat_z = max(push_z, min(push_z + 0.12, z_max))

    approach_xy = com_pos[:2] - unit_dir * standoff
    end_xy = com_pos[:2] + push_vec

    hover_start = np.array([approach_xy[0], approach_xy[1], hover_z], dtype=np.float64)
    behind_pos = np.array([approach_xy[0], approach_xy[1], push_z], dtype=np.float64)
    push_end = np.array([end_xy[0], end_xy[1], push_z], dtype=np.float64)
    retreat_pos = np.array([end_xy[0], end_xy[1], retreat_z], dtype=np.float64)
    target_rot = _target_rotation(0.0, 0.0)

    try:
        # Close fingers first so gripper acts as a clean rigid pusher
        reached_hover, _ = _servo_to_pose(
            ctx, hover_start, target_rot, 1.0, pos_tol=0.02, max_phase_steps=65
        )
        if not reached_hover and ctx.remaining <= 0:
            return SkillExecutionOutcome(
                ok=False,
                status="TIMEOUT",
                verifier_signal="timeout",
                steps_taken=ctx.steps_taken,
            )

        reached_behind, _ = _servo_to_pose(
            ctx, behind_pos, target_rot, 1.0, pos_tol=0.016, max_phase_steps=55
        )
        if not reached_behind and ctx.remaining <= 0:
            return SkillExecutionOutcome(
                ok=False,
                status="TIMEOUT",
                verifier_signal="timeout",
                steps_taken=ctx.steps_taken,
            )

        reached_end, _ = _servo_to_pose(
            ctx,
            push_end,
            target_rot,
            1.0,
            pos_tol=0.02,
            max_phase_steps=95,
            speed_override=min(call.speed_scale, 0.40) if is_tall_arch else None,
        )
        if not reached_end and ctx.remaining <= 0:
            return SkillExecutionOutcome(
                ok=False,
                status="TIMEOUT",
                verifier_signal="timeout",
                steps_taken=ctx.steps_taken,
            )

        _servo_to_pose(ctx, retreat_pos, target_rot, -1.0, pos_tol=0.025, max_phase_steps=45)
    except ForceAbortException as exc:
        return SkillExecutionOutcome(
            ok=False,
            status="EXECUTION_FAILED",
            verifier_signal="collision_force_exceeded",
            steps_taken=exc.steps_taken,
            safety_error=exc.error,
        )

    final_pos, _ = env.get_object_pose(call.target)
    disp = final_pos[:2] - start_pos[:2]
    proj = float(np.dot(disp, unit_dir))
    if proj >= min(0.015, 0.35 * push_dist):
        return SkillExecutionOutcome(
            ok=True,
            status="SUCCESS",
            verifier_signal="ok",
            steps_taken=ctx.steps_taken,
        )
    return SkillExecutionOutcome(
        ok=False,
        status="EXECUTION_FAILED",
        verifier_signal="target_not_reached",
        steps_taken=ctx.steps_taken,
    )


def dispatch_skill(
    env: TabletopPickPlaceEnv,
    call: SkillCall,
    held_object: str | None,
    step_fn: Callable[[np.ndarray, float], SafetyError | None],
    workspace_bounds: dict[str, list[float]] | None = None,
    *,
    metrics: ExecutionMetrics | None = None,
    on_descent_step: Callable[[int], None] | None = None,
    step_callback: Callable[[int], None] | None = None,
    step_callback_every: int = 3,
) -> SkillExecutionOutcome:
    """Dispatch a SafetyGate-approved SkillCall to its System-1 controller."""
    ws = workspace_bounds or DEFAULT_WORKSPACE_BOUNDS
    if isinstance(call, MoveToCall):
        return execute_move_to(
            env,
            call,
            step_fn,
            ws,
            step_callback=step_callback,
            step_callback_every=step_callback_every,
        )
    if isinstance(call, GraspCall):
        return execute_grasp(
            env,
            call,
            step_fn,
            ws,
            metrics=metrics,
            on_descent_step=on_descent_step,
            step_callback=step_callback,
            step_callback_every=step_callback_every,
        )
    if isinstance(call, PlaceCall):
        if held_object is None:
            return SkillExecutionOutcome(
                ok=False,
                status="EXECUTION_FAILED",
                verifier_signal="object_dropped",
                steps_taken=0,
            )
        return execute_place(
            env,
            call,
            held_object,
            step_fn,
            ws,
            metrics=metrics,
            step_callback=step_callback,
            step_callback_every=step_callback_every,
        )
    if isinstance(call, PushAsideCall):
        return execute_push_aside(
            env,
            call,
            step_fn,
            ws,
            step_callback=step_callback,
            step_callback_every=step_callback_every,
        )
    return SkillExecutionOutcome(
        ok=False,
        status="EXECUTION_FAILED",
        verifier_signal="runtime_exception",
        steps_taken=0,
    )
