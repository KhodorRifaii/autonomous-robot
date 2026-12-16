"""Pure symbolic Scene Graph builder over Module 1's geometric & contact SceneState.

Derives compact, token-cheap spatial relations (``on(table)``, ``in(<dest>)``,
``holding(<obj>)``, ``blocked_top_by(<other>)``, ``near(<other>)``) and surfaces
each object's ``movable`` flag so the System-2 planner never attempts to grasp
or push static fixtures.
"""

from __future__ import annotations

import math
from typing import Any

from robot_mem.contracts import ObjectState, SceneState

_TABLE_Z = 0.80
_STATIC_TABLE_TOL_Z = 0.005
_BIN_CONTAINMENT_TOL_XY = 0.058
_IN_VERT_BELOW_TOL = 0.01
_IN_VERT_ABOVE_TOL = 0.03
_BLOCKED_TOP_MIN_OVERLAP_TOL = 0.005
_BLOCKED_TOP_MAX_GAP_Z = 0.30
_NEAR_SURFACE_GAP_M = 0.10
_SQRT2 = math.sqrt(2.0)


def _round_vec3(vec: tuple[float, float, float]) -> list[float]:
    return [round(float(vec[0]), 4), round(float(vec[1]), 4), round(float(vec[2]), 4)]


def _is_held(name: str, obj: ObjectState, state: SceneState) -> bool:
    return bool(obj.in_gripper or state.robot.holding == name)


def _is_destination_candidate(name: str, obj: ObjectState, state: SceneState) -> bool:
    return (not obj.movable) and (name == state.goal.destination or "bin" in name.lower())


def _is_in_destination(
    name: str,
    obj: ObjectState,
    dest_name: str,
    dest: ObjectState,
    state: SceneState,
) -> bool:
    if name == dest_name or _is_held(name, obj, state):
        return False

    if (
        name == state.goal.target_object
        and dest_name == state.goal.destination
        and state.goal.success
    ):
        return True

    obj_hx, obj_hy, obj_hz = (
        obj.bbox_xyz[0] * 0.5,
        obj.bbox_xyz[1] * 0.5,
        obj.bbox_xyz[2] * 0.5,
    )
    dest_hx, dest_hy, dest_hz = (
        dest.bbox_xyz[0] * 0.5,
        dest.bbox_xyz[1] * 0.5,
        dest.bbox_xyz[2] * 0.5,
    )

    if dest_name == "bin":
        tol_x = min(_BIN_CONTAINMENT_TOL_XY, max(0.0, dest_hx - obj_hx * _SQRT2))
        tol_y = min(_BIN_CONTAINMENT_TOL_XY, max(0.0, dest_hy - obj_hy * _SQRT2))
    else:
        tol_x = max(0.0, dest_hx - obj_hx * _SQRT2 - 0.001)
        tol_y = max(0.0, dest_hy - obj_hy * _SQRT2 - 0.001)

    dx = abs(obj.pos_xyz[0] - dest.pos_xyz[0])
    dy = abs(obj.pos_xyz[1] - dest.pos_xyz[1])
    if dx > tol_x or dy > tol_y:
        return False

    obj_z_min = obj.pos_xyz[2] - obj_hz
    dest_z_min = dest.pos_xyz[2] - dest_hz
    dest_z_max = dest.pos_xyz[2] + dest_hz
    return (dest_z_min - _IN_VERT_BELOW_TOL) <= obj_z_min <= (dest_z_max + _IN_VERT_ABOVE_TOL)


def _is_blocked_top_by(
    name: str,
    obj: ObjectState,
    other_name: str,
    other: ObjectState,
    state: SceneState,
) -> bool:
    if name == other_name:
        return False
    if _is_held(name, obj, state) or _is_held(other_name, other, state):
        return False

    obj_hx, obj_hy, obj_hz = (
        obj.bbox_xyz[0] * 0.5,
        obj.bbox_xyz[1] * 0.5,
        obj.bbox_xyz[2] * 0.5,
    )
    oth_hx, oth_hy, oth_hz = (
        other.bbox_xyz[0] * 0.5,
        other.bbox_xyz[1] * 0.5,
        other.bbox_xyz[2] * 0.5,
    )

    obj_z_max = obj.pos_xyz[2] + obj_hz
    oth_z_min = other.pos_xyz[2] - oth_hz
    vertical_gap = oth_z_min - obj_z_max
    if vertical_gap < -_BLOCKED_TOP_MIN_OVERLAP_TOL or vertical_gap > _BLOCKED_TOP_MAX_GAP_Z:
        return False

    dx = abs(obj.pos_xyz[0] - other.pos_xyz[0])
    dy = abs(obj.pos_xyz[1] - other.pos_xyz[1])
    return dx <= (obj_hx + oth_hx) and dy <= (obj_hy + oth_hy)


def _aabb_surface_gap(obj: ObjectState, other: ObjectState) -> float:
    gaps: list[float] = []
    for axis in range(3):
        half_sum = (obj.bbox_xyz[axis] + other.bbox_xyz[axis]) * 0.5
        gaps.append(max(0.0, abs(obj.pos_xyz[axis] - other.pos_xyz[axis]) - half_sum))
    return math.sqrt(gaps[0] ** 2 + gaps[1] ** 2 + gaps[2] ** 2)


def build_scene_graph(state: SceneState) -> dict[str, Any]:
    """Build a compact, deterministic, JSON-serializable symbolic Scene Graph.

    Pure function: does not mutate ``state``.
    """
    sorted_names = sorted(state.objects.keys())
    dest_candidates = [
        name
        for name in sorted_names
        if _is_destination_candidate(name, state.objects[name], state)
    ]

    objects_out: dict[str, dict[str, Any]] = {}
    for name in sorted_names:
        obj = state.objects[name]
        relations: set[str] = set()
        held = _is_held(name, obj, state)

        if held:
            relations.add(f"holding({name})")
        else:
            obj_z_min = obj.pos_xyz[2] - obj.bbox_xyz[2] * 0.5
            if "table" in obj.contact_with or (
                not obj.movable and abs(obj_z_min - _TABLE_Z) <= _STATIC_TABLE_TOL_Z
            ):
                relations.add("on(table)")

            in_dests: set[str] = set()
            for dest_name in dest_candidates:
                if _is_in_destination(name, obj, dest_name, state.objects[dest_name], state):
                    relations.add(f"in({dest_name})")
                    in_dests.add(dest_name)

            for other_name in sorted_names:
                if other_name == name:
                    continue
                other = state.objects[other_name]
                if _is_blocked_top_by(name, obj, other_name, other, state):
                    relations.add(f"blocked_top_by({other_name})")
                if (
                    other_name not in in_dests
                    and not _is_held(other_name, other, state)
                    and _aabb_surface_gap(obj, other) <= _NEAR_SURFACE_GAP_M
                ):
                    relations.add(f"near({other_name})")

        objects_out[name] = {
            "pos_xyz": _round_vec3(obj.pos_xyz),
            "bbox_xyz": _round_vec3(obj.bbox_xyz),
            "movable": bool(obj.movable),
            "relations": sorted(relations),
            "last_seen_step": int(state.step),
        }

    return {
        "scene_id": state.scene_id,
        "step": int(state.step),
        "goal": {
            "instruction": state.goal.instruction,
            "target_object": state.goal.target_object,
            "destination": state.goal.destination,
            "destination_xyz": _round_vec3(state.goal.destination_xyz),
            "success": bool(state.goal.success),
        },
        "objects": objects_out,
        "robot": {
            "ee_xyz": _round_vec3(state.robot.ee_xyz),
            "gripper_width": round(float(state.robot.gripper_width), 4),
            "holding": state.robot.holding,
        },
    }
