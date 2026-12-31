"""SimAdapter implementing RobotEnvAdapter with SafetyGate, perturbations, and OutcomeVerifier."""

from __future__ import annotations

import numbers
import time
from typing import Any, Callable, Literal

import numpy as np

from robot_mem.contracts import (
    ALLOWED_CAMERAS,
    ALLOWED_DESTINATIONS,
    ALLOWED_TARGET_OBJECTS,
    GoalSpec,
    GraspCall,
    ObjectState,
    PerturbationConfig,
    RobotState,
    SafetyError,
    ScenarioName,
    SceneState,
    SkillCall,
    SkillResult,
)
from robot_mem.sim.env import (
    BIN_POSITION,
    DEFAULT_CUBE_FRICTION,
    TabletopPickPlaceEnv,
    resolve_perturbation_config,
)
from robot_mem.sim.recorder import RolloutRecorder
from robot_mem.sim.safety import SafetyGate
from robot_mem.sim.skills import dispatch_skill
from robot_mem.sim.verifier import ExecutionMetrics, OutcomeVerifier

_GOAL_INSTRUCTION = "Pick up red_cube and place it inside bin."
_MAX_GOAL_INSTRUCTION_LEN = 512


def _validate_step_callback(
    callback: Callable[[int], None] | None,
    every: int,
) -> tuple[Callable[[int], None] | None, int]:
    """Fail-closed validation for intermediate physics-step callbacks."""
    if callback is not None and not callable(callback):
        raise ValueError(f"step_callback must be callable or None, got {type(callback).__name__}")
    if (
        isinstance(every, (bool, np.bool_))
        or not isinstance(every, numbers.Integral)
        or int(every) < 1
    ):
        raise ValueError(f"step_callback_every must be a non-bool integer >= 1, got {every!r}")
    return callback, int(every)


def _uninitialized_scene_state() -> SceneState:
    """Sentinel SceneState returned when SafetyGate rejects before reset()."""
    return SceneState(
        scene_id="uninitialized",
        seed=-1,
        step=0,
        sim_steps=0,
        objects={},
        robot=RobotState(
            ee_xyz=(0.0, 0.0, 0.0),
            ee_quat_xyzw=(0.0, 0.0, 0.0, 1.0),
            gripper_width=0.0,
            holding=None,
            ee_force_norm=0.0,
        ),
        goal=GoalSpec(
            instruction=_GOAL_INSTRUCTION,
            target_object="red_cube",
            destination="bin",
            destination_xyz=BIN_POSITION,
            success=False,
        ),
    )


class SimAdapter:
    """High-level safe adapter wrapping TabletopPickPlaceEnv + SafetyGate + Skills + Verifier."""

    def __init__(
        self,
        *,
        viewer: bool = False,
        viewer_realtime: bool = False,
        control_freq: int = 20,
        camera_height: int = 240,
        camera_width: int = 320,
        enable_obstacle: bool = False,
        cube_friction: tuple[float, float, float] | None = None,
        perturbation: PerturbationConfig | None = None,
        scenario: ScenarioName | None = None,
        safety_gate: SafetyGate | None = None,
        recorder: RolloutRecorder | None = None,
        verifier: OutcomeVerifier | None = None,
        step_callback: Callable[[int], None] | None = None,
        step_callback_every: int = 3,
    ) -> None:
        validated_cb, validated_every = _validate_step_callback(step_callback, step_callback_every)
        self._perturbation: PerturbationConfig = resolve_perturbation_config(
            perturbation, scenario
        )
        self._env = TabletopPickPlaceEnv(
            viewer=viewer,
            viewer_realtime=viewer_realtime,
            control_freq=control_freq,
            camera_height=camera_height,
            camera_width=camera_width,
            enable_obstacle=enable_obstacle,
            cube_friction=cube_friction,
            perturbation=self._perturbation,
            seed=0,
        )
        self.safety_gate = safety_gate or SafetyGate()
        self.verifier = verifier or OutcomeVerifier()
        self._recorder: RolloutRecorder | None = recorder
        self._step_callback: Callable[[int], None] | None = validated_cb
        self._step_callback_every: int = validated_every
        self._initialized = False
        self._closed = False
        self._seed = 0
        self._step = 0
        self._sim_steps = 0
        self._record_counter = 0
        self._nudge_fired = False
        self._active_metrics: ExecutionMetrics | None = None
        self._target_object: str = "red_cube"
        self._destination: str = "bin"
        self._instruction: str | None = None

    @property
    def scenario(self) -> ScenarioName:
        """Read-only active scenario name."""
        return self._perturbation.scenario

    @property
    def perturbation(self) -> PerturbationConfig:
        """Read-only immutable PerturbationConfig snapshot."""
        return self._perturbation

    def is_viewer_running(self) -> bool:
        """Return True while the interactive 3D viewer window remains open."""
        if self._closed:
            return False
        return self._env.is_viewer_running()

    def attach_recorder(self, recorder: RolloutRecorder | None) -> None:
        """Attach or detach a RolloutRecorder for automatic frame capture during skills."""
        self._recorder = recorder

    def set_step_callback(
        self,
        callback: Callable[[int], None] | None,
        every: int = 3,
    ) -> None:
        """Configure an optional intermediate physics-tick callback for live streaming."""
        validated_cb, validated_every = _validate_step_callback(callback, every)
        self._step_callback = validated_cb
        self._step_callback_every = validated_every

    @property
    def last_reset_settle_steps(self) -> int:
        """Number of internal settling physics ticks run during the most recent reset()."""
        return self._env.last_reset_settle_steps

    def reset(
        self,
        seed: int = 0,
        *,
        target_object: str = "red_cube",
        destination: str = "bin",
    ) -> SceneState:
        """Deterministically reset simulation state for ``seed`` and active goal.

        Internal settling steps execute inside ``reset_seed`` before episode
        counters are zeroed so ``SceneState.sim_steps`` starts cleanly at ``0``
        and equals the exact count of post-reset episode ``env.step()`` calls.
        """
        if self._closed:
            raise RuntimeError("Cannot reset a closed SimAdapter")
        if (
            not isinstance(target_object, str)
            or target_object not in ALLOWED_TARGET_OBJECTS
            or target_object not in self._env.scene_objects
            or not self._env.is_object_movable(target_object)
        ):
            raise ValueError(
                f"Invalid target_object {target_object!r}: must be an allowed movable target cube "
                f"in {ALLOWED_TARGET_OBJECTS}."
            )
        if (
            not isinstance(destination, str)
            or destination not in ALLOWED_DESTINATIONS
            or destination not in self._env.scene_objects
            or self._env.is_object_movable(destination)
        ):
            raise ValueError(
                f"Invalid destination {destination!r}: must be an allowed static destination "
                f"in {ALLOWED_DESTINATIONS}."
            )
        self._target_object = target_object
        self._destination = destination
        self._instruction = None
        self._seed = int(seed)
        self._env.reset_seed(self._seed)
        self._step = 0
        self._sim_steps = 0
        self._record_counter = 0
        self._nudge_fired = False
        self._active_metrics = None
        self._initialized = True
        if self._recorder is not None:
            self._recorder.capture(self)
        return self.get_scene_state()

    def set_goal(
        self,
        *,
        target_object: str,
        destination: str,
        instruction: str | None = None,
    ) -> SceneState:
        """Switch active tabletop goal without resetting MuJoCo physics state."""
        if self._closed or not self._initialized:
            raise RuntimeError("SimAdapter is not initialized; call reset() first")
        if (
            not isinstance(target_object, str)
            or target_object not in ALLOWED_TARGET_OBJECTS
            or target_object not in self._env.scene_objects
            or not self._env.is_object_movable(target_object)
        ):
            raise ValueError(
                f"Invalid target_object {target_object!r}: must be an allowed movable cube "
                f"in {ALLOWED_TARGET_OBJECTS}."
            )
        if (
            not isinstance(destination, str)
            or (
                destination not in ALLOWED_DESTINATIONS
                and destination not in ALLOWED_TARGET_OBJECTS
            )
            or destination not in self._env.scene_objects
            or destination == target_object
        ):
            raise ValueError(
                f"Invalid destination {destination!r}: must be a distinct zone in "
                f"{ALLOWED_DESTINATIONS} or cube in {ALLOWED_TARGET_OBJECTS}."
            )
        if instruction is not None:
            if not isinstance(instruction, str):
                raise ValueError(f"instruction must be a string or None, got {type(instruction).__name__}")
            try:
                instruction.encode("utf-8")
            except UnicodeEncodeError as exc:
                raise ValueError("instruction contains invalid UTF-8 lone surrogate characters") from exc
            cleaned_instruction = instruction.strip()
            if not cleaned_instruction or len(cleaned_instruction) > _MAX_GOAL_INSTRUCTION_LEN:
                raise ValueError(
                    f"instruction must be non-empty and <= {_MAX_GOAL_INSTRUCTION_LEN} characters"
                )
            self._instruction = cleaned_instruction
        else:
            self._instruction = None

        self._target_object = target_object
        self._destination = destination
        return self.get_scene_state()

    def _scene_id(self) -> str:
        if self.scenario == "clean":
            return f"tabletop_pick_place_seed_{self._seed}"
        return f"tabletop_{self.scenario}_seed_{self._seed}"

    def get_scene_state(self) -> SceneState:
        """Extract 100% JSON-serializable geometric and contact truth from MuJoCo."""
        if self._closed or not self._initialized:
            raise RuntimeError("SimAdapter is not initialized; call reset() first")

        contacts = self._env.get_contacts_by_object()
        objects: dict[str, ObjectState] = {}
        holding: str | None = None

        for name in sorted(self._env.scene_objects.keys()):
            pos, quat_xyzw = self._env.get_object_pose(name)
            in_gripper = self._env.is_object_grasped(name)
            if in_gripper and holding is None:
                holding = name
            else:
                # Enforce single-object grip invariant if multiple objects touch pads simultaneously
                in_gripper = False
            objects[name] = ObjectState(
                name=name,
                pos_xyz=(float(pos[0]), float(pos[1]), float(pos[2])),
                quat_xyzw=(
                    float(quat_xyzw[0]),
                    float(quat_xyzw[1]),
                    float(quat_xyzw[2]),
                    float(quat_xyzw[3]),
                ),
                bbox_xyz=self._env.object_bboxes[name],
                in_gripper=in_gripper,
                contact_with=contacts.get(name, []),
                movable=self._env.is_object_movable(name),
            )

        ee_pos, ee_quat_xyzw, _ = self._env.get_ee_pose()
        robot = RobotState(
            ee_xyz=(float(ee_pos[0]), float(ee_pos[1]), float(ee_pos[2])),
            ee_quat_xyzw=(
                float(ee_quat_xyzw[0]),
                float(ee_quat_xyzw[1]),
                float(ee_quat_xyzw[2]),
                float(ee_quat_xyzw[3]),
            ),
            gripper_width=self._env.get_gripper_width(),
            holding=holding,
            ee_force_norm=self._env.get_ee_force_norm(),
        )

        dest_pos, _ = self._env.get_object_pose(self._destination)
        if self._instruction is not None:
            goal_instruction = self._instruction
        elif self._destination in ALLOWED_TARGET_OBJECTS:
            goal_instruction = f"Stack {self._target_object} on top of {self._destination}."
        else:
            goal_instruction = f"Pick up {self._target_object} and place it inside {self._destination}."
        goal = GoalSpec(
            instruction=goal_instruction,
            target_object=self._target_object,
            destination=self._destination,
            destination_xyz=(float(dest_pos[0]), float(dest_pos[1]), float(dest_pos[2])),
            success=bool(
                self._env._check_success(
                    target_object=self._target_object,
                    destination=self._destination,
                )
            ),
        )

        return SceneState(
            scene_id=self._scene_id(),
            seed=self._seed,
            step=self._step,
            sim_steps=self._sim_steps,
            objects=objects,
            robot=robot,
            goal=goal,
        )

    def _compute_safe_mid_reach_nudge(
        self,
        target_name: str,
        *,
        base_delta: tuple[float, float, float] | None = None,
    ) -> tuple[float, float, float]:
        """Compute workspace-safe nudge delta, flipping X/Y sign if target would exit AABB."""
        cube_pos, _ = self._env.get_object_pose(target_name)
        dx, dy, dz = base_delta if base_delta is not None else self._perturbation.nudge_dxyz
        bounds = self.safety_gate.workspace_bounds

        x_lo, x_hi = bounds["x"]
        y_lo, y_hi = bounds["y"]
        z_lo, z_hi = bounds["z"]

        if float(cube_pos[0]) + dx < x_lo + 0.02 or float(cube_pos[0]) + dx > x_hi - 0.02:
            dx = -dx
        if float(cube_pos[1]) + dy < y_lo + 0.02 or float(cube_pos[1]) + dy > y_hi - 0.02:
            dy = -dy
        if float(cube_pos[2]) + dz < z_lo + 0.005 or float(cube_pos[2]) + dz > z_hi - 0.02:
            dz = 0.0
        return (float(dx), float(dy), float(dz))

    def _step_checked(self, raw_action: np.ndarray, speed_scale: float) -> SafetyError | None:
        """Clamp OSC delta and workspace headroom via SafetyGate, step, record, check force."""
        clamped = self.safety_gate.clamp_action(raw_action, speed_scale)
        ee_pos, _, _ = self._env.get_ee_pose()
        clamped = self.safety_gate.clamp_action_to_workspace(clamped, ee_pos)
        self._env.step(clamped)
        self._sim_steps += 1

        if (
            self._active_metrics is not None
            and "obstacle" in self._env.scene_objects
            and self._env.is_gripper_contacting("obstacle")
        ):
            self._active_metrics.obstacle_contact_during_skill = True

        if self._recorder is not None:
            self._record_counter += 1
            if self._record_counter % self._recorder.capture_every == 0:
                self._recorder.capture(self)

        force_norm = self._env.get_ee_force_norm()
        force_err = self.safety_gate.check_force(force_norm)
        if force_err is not None:
            # Fail-closed immediate halt: zero ctrl & arm qvel without advancing another sim step
            self._env.halt_immediately()
            return force_err
        return None

    def execute_skill(
        self,
        call: SkillCall | dict[str, Any],
        *,
        step_callback: Callable[[int], None] | None = None,
        step_callback_every: int | None = None,
    ) -> SkillResult:
        """Validate ``call`` with SafetyGate, execute one System-1 skill, and classify outcome."""
        eff_cb = step_callback if step_callback is not None else self._step_callback
        eff_every = (
            step_callback_every if step_callback_every is not None else self._step_callback_every
        )
        eff_cb, eff_every = _validate_step_callback(eff_cb, eff_every)

        t0 = time.perf_counter()

        env_ready = self._initialized and not self._closed
        current_state = self.get_scene_state() if env_ready else None
        fallback_state = current_state if current_state is not None else _uninitialized_scene_state()

        try:
            decision = self.safety_gate.validate(
                call,
                current_state,
                env_initialized=env_ready,
            )
        except Exception as exc:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return SkillResult(
                ok=False,
                skill=None,
                raw_call=None,
                status="REJECTED_BY_SAFETY",
                safety_error=SafetyError(
                    code="SCHEMA_INVALID",
                    message=f"Safety validation failed closed on unexpected {type(exc).__name__}.",
                ),
                verifier_signal="safety_rejected",
                steps_taken=0,
                duration_ms=elapsed_ms,
                state_after=fallback_state,
                task_success=fallback_state.goal.success,
            )

        if not decision.allowed or decision.skill is None:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return SkillResult(
                ok=False,
                skill=decision.skill,
                raw_call=decision.raw_call,
                status="REJECTED_BY_SAFETY",
                safety_error=decision.error,
                verifier_signal="safety_rejected",
                steps_taken=0,
                duration_ms=elapsed_ms,
                state_after=fallback_state,
                task_success=fallback_state.goal.success,
            )

        assert current_state is not None
        parsed_call = decision.skill
        self._step += 1

        metrics = ExecutionMetrics()
        self._active_metrics = metrics

        on_descent_step = None
        if (
            self.scenario == "mid_reach_nudge"
            and not self._nudge_fired
            and isinstance(parsed_call, GraspCall)
        ):
            target_name = parsed_call.target
            trigger_tick = self._perturbation.nudge_trigger_step

            def _mid_reach_hook(descent_tick: int) -> None:
                if not self._nudge_fired and descent_tick == trigger_tick:
                    dxyz = self._compute_safe_mid_reach_nudge(target_name)
                    self._env.nudge_object(
                        target_name,
                        dxyz,
                        workspace_bounds=self.safety_gate.workspace_bounds,
                    )
                    self._nudge_fired = True
                    metrics.nudge_triggered_during_skill = True

            on_descent_step = _mid_reach_hook

        try:
            outcome = dispatch_skill(
                self._env,
                parsed_call,
                current_state.robot.holding,
                self._step_checked,
                self.safety_gate.copy_workspace_bounds(),
                metrics=metrics,
                on_descent_step=on_descent_step,
                step_callback=eff_cb,
                step_callback_every=eff_every,
            )
            if self._recorder is not None:
                self._recorder.capture(self)
            state_after = self.get_scene_state()
            verdict = self.verifier.classify(
                parsed_call,
                current_state,
                state_after,
                outcome,
                metrics=metrics,
            )
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            return SkillResult(
                ok=outcome.ok,
                skill=parsed_call,
                raw_call=decision.raw_call,
                status=outcome.status,
                safety_error=outcome.safety_error,
                verifier_signal=verdict.signal,
                steps_taken=outcome.steps_taken,
                duration_ms=elapsed_ms,
                state_after=state_after,
                task_success=state_after.goal.success,
            )
        except Exception:
            elapsed_ms = (time.perf_counter() - t0) * 1000.0
            try:
                state_after = self.get_scene_state()
            except Exception:
                state_after = _uninitialized_scene_state()
            return SkillResult(
                ok=False,
                skill=parsed_call,
                raw_call=decision.raw_call,
                status="EXECUTION_FAILED",
                safety_error=None,
                verifier_signal="runtime_exception",
                steps_taken=0,
                duration_ms=elapsed_ms,
                state_after=state_after,
                task_success=state_after.goal.success,
                keyframe_path=None,
            )
        finally:
            self._active_metrics = None

    def nudge_object(
        self,
        name: str,
        dxyz: tuple[float, float, float],
        *,
        max_delta_m: float = 0.25,
    ) -> SceneState:
        """Trusted experiment-harness perturbation API (not exposed to System-2 planner).

        Enforces movable-object checks, finite real displacement bounds
        (``||dxyz|| <= max_delta_m <= MAX_NUDGE_DELTA_M``), and workspace AABB
        containment against ``self.safety_gate.workspace_bounds``.
        """
        if self._closed or not self._initialized:
            raise RuntimeError("SimAdapter is not initialized; call reset() first")
        self._env.nudge_object(
            name,
            dxyz,
            workspace_bounds=self.safety_gate.workspace_bounds,
            max_delta_m=max_delta_m,
        )
        return self.get_scene_state()

    def inject_live_perturbation(
        self,
        kind: Literal["nudge", "slip", "reset_friction"],
    ) -> dict[str, Any]:
        """Apply a bounded live perturbation without exposing raw torques or actuator ctrl."""
        if self._closed or not self._initialized:
            raise RuntimeError("SimAdapter is not initialized; call reset() first")
        if not isinstance(kind, str) or kind not in ("nudge", "slip", "reset_friction"):
            raise ValueError(
                f"Unsupported live perturbation kind {kind!r}; expected one of "
                "('nudge', 'slip', 'reset_friction')"
            )

        if kind == "nudge":
            chosen: str | None = None
            if not self._env.is_object_grasped(self._target_object):
                chosen = self._target_object
            else:
                for cand in ALLOWED_TARGET_OBJECTS:
                    if (
                        cand in self._env.scene_objects
                        and self._env.is_object_movable(cand)
                        and not self._env.is_object_grasped(cand)
                    ):
                        chosen = cand
                        break
            if chosen is None:
                return {
                    "ok": False,
                    "kind": "nudge",
                    "target_object": self._target_object,
                    "detail": "No unheld movable cube available to nudge.",
                }
            dxyz = self._compute_safe_mid_reach_nudge(chosen, base_delta=(0.06, 0.0, 0.0))
            self._env.nudge_object(
                chosen,
                dxyz,
                workspace_bounds=self.safety_gate.workspace_bounds,
            )
            return {
                "ok": True,
                "kind": "nudge",
                "target_object": chosen,
                "detail": (
                    f"Nudged {chosen} by ({dxyz[0]:+.3f}, {dxyz[1]:+.3f}, {dxyz[2]:+.3f}) m."
                ),
            }

        if kind == "slip":
            fric = tuple(float(v) for v in self._perturbation.slippery_friction)
            self._env.set_object_friction(self._target_object, fric, priority=1)
            return {
                "ok": True,
                "kind": "slip",
                "target_object": self._target_object,
                "detail": f"Lowered {self._target_object} friction to {fric} (priority=1).",
            }

        # kind == "reset_friction"
        reset_names: list[str] = []
        candidates = list(ALLOWED_TARGET_OBJECTS)
        if self._target_object not in candidates:
            candidates.append(self._target_object)
        for name in candidates:
            if name in self._env.scene_objects and self._env.is_object_movable(name):
                self._env.set_object_friction(name, DEFAULT_CUBE_FRICTION, priority=0)
                reset_names.append(name)
        return {
            "ok": True,
            "kind": "reset_friction",
            "target_object": self._target_object,
            "detail": f"Restored default friction on {', '.join(reset_names)} (priority=0).",
        }

    def render_rgb(
        self,
        camera: str = "agentview",
        *,
        camera_name: str | None = None,
    ) -> np.ndarray:
        """Render an upright (H, W, 3) uint8 RGB image from an allowlisted camera."""
        if self._closed or not self._initialized:
            raise RuntimeError("SimAdapter is not initialized; call reset() first")
        effective = camera_name if camera_name is not None else camera
        if not isinstance(effective, str) or effective not in ALLOWED_CAMERAS:
            raise ValueError(
                f"Camera {effective!r} is not in ALLOWED_CAMERAS {ALLOWED_CAMERAS}"
            )
        available = tuple(getattr(self._env.sim.model, "camera_names", ()))
        if available and effective not in available:
            effective = "agentview"
        return self._env.render_camera_rgb(camera=effective)

    def close(self) -> None:
        """Close MuJoCo and offscreen OpenGL resources cleanly (idempotent)."""
        if self._closed:
            return
        self._closed = True
        self._initialized = False
        try:
            self._env.close()
        finally:
            self._recorder = None
            self._step_callback = None

    def __enter__(self) -> SimAdapter:
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()
