import type {
  AblationSummary,
  ArmId,
  CameraName,
  DestinationName,
  DiagnosisRecord,
  MemoryItem,
  PerturbKind,
  ScenarioName,
  SceneGraph,
  SceneObjectState,
  SceneState,
  StateResponse,
  StepRecord,
  TargetObjectName,
  Vec3,
} from "../types/studio";

const UNIT_QUAT: [number, number, number, number] = [0, 0, 0, 1];

export const COMMAND_PRESETS: ReadonlyArray<{
  label: string;
  instruction: string;
  target: TargetObjectName;
  destination: DestinationName;
  scenario?: ScenarioName;
}> = [
  {
    label: "Red Cube → Bin",
    instruction: "Pick up the red cube and place it in the bin",
    target: "red_cube",
    destination: "bin",
  },
  {
    label: "Blue Cube → Sort Zone",
    instruction: "Pick up the blue cube and move it to the sort zone",
    target: "blue_cube",
    destination: "sort_zone",
    scenario: "multi_object_clutter",
  },
  {
    label: "Green Cube → Bin",
    instruction: "Grasp the green cube and deposit it inside the bin",
    target: "green_cube",
    destination: "bin",
    scenario: "multi_object_clutter",
  },
  {
    label: "Clear Obstacle → Red Cube",
    instruction: "Clear the blocking arch obstacle then place the red cube in the bin",
    target: "red_cube",
    destination: "bin",
    scenario: "blocking_obstacle",
  },
];

function getDestinationPos(scenario: ScenarioName, destination: DestinationName): Vec3 {
  if (scenario === "swapped_layout") {
    return destination === "bin" ? [-0.14, -0.17, 0.804] : [0.16, 0.16, 0.804];
  }
  return destination === "bin" ? [0.16, 0.16, 0.804] : [-0.15, 0.16, 0.804];
}

function buildInitialObjects(scenario: ScenarioName): Record<string, SceneObjectState> {
  const redPos: Vec3 =
    scenario === "multi_object_clutter"
      ? [-0.04, -0.05, 0.824]
      : scenario === "swapped_layout"
        ? [0.06, 0.08, 0.824]
        : [-0.05, -0.06, 0.824];

  const bluePos: Vec3 =
    scenario === "multi_object_clutter" ? [0.02, -0.03, 0.824] : [0.07, -0.09, 0.824];

  const greenPos: Vec3 =
    scenario === "multi_object_clutter" ? [-0.10, -0.03, 0.824] : [-0.13, -0.11, 0.824];

  const objects: Record<string, SceneObjectState> = {
    red_cube: {
      name: "red_cube",
      pos_xyz: redPos,
      quat_xyzw: UNIT_QUAT,
      bbox_xyz: [0.042, 0.042, 0.042],
      in_gripper: false,
      contact_with: ["table"],
      movable: true,
    },
    blue_cube: {
      name: "blue_cube",
      pos_xyz: bluePos,
      quat_xyzw: UNIT_QUAT,
      bbox_xyz: [0.042, 0.042, 0.042],
      in_gripper: false,
      contact_with: ["table"],
      movable: true,
    },
    green_cube: {
      name: "green_cube",
      pos_xyz: greenPos,
      quat_xyzw: UNIT_QUAT,
      bbox_xyz: [0.042, 0.042, 0.042],
      in_gripper: false,
      contact_with: ["table"],
      movable: true,
    },
  };

  if (scenario === "blocking_obstacle" || scenario === "multi_object_clutter") {
    objects.obstacle = {
      name: "obstacle",
      pos_xyz: [redPos[0] + 0.02, redPos[1] + 0.055, 0.848],
      quat_xyzw: UNIT_QUAT,
      bbox_xyz: [0.14, 0.035, 0.09],
      in_gripper: false,
      contact_with: ["table"],
      movable: true,
    };
  }

  const binPos = getDestinationPos(scenario, "bin");
  const sortPos = getDestinationPos(scenario, "sort_zone");

  objects.bin = {
    name: "bin",
    pos_xyz: binPos,
    quat_xyzw: UNIT_QUAT,
    bbox_xyz: [0.13, 0.13, 0.05],
    in_gripper: false,
    contact_with: ["table"],
    movable: false,
  };

  objects.sort_zone = {
    name: "sort_zone",
    pos_xyz: sortPos,
    quat_xyzw: UNIT_QUAT,
    bbox_xyz: [0.13, 0.13, 0.012],
    in_gripper: false,
    contact_with: ["table"],
    movable: false,
  };

  return objects;
}

export function deriveSceneGraph(
  sceneState: SceneState,
  targetObject: TargetObjectName,
  destination: DestinationName,
): SceneGraph {
  const graphObjects: SceneGraph["objects"] = {};
  const obstacle = sceneState.objects.obstacle;
  const target = sceneState.objects[targetObject];
  const dest = sceneState.objects[destination];

  for (const [key, obj] of Object.entries(sceneState.objects)) {
    const relations: string[] = [];
    if (obj.in_gripper) {
      relations.push(`holding(${key})`);
    } else {
      if (obj.contact_with.includes("table") || !obj.movable) {
        relations.push("on(table)");
      }

      if (key === "obstacle" && target && !target.in_gripper) {
        const dist = Math.hypot(
          obj.pos_xyz[0] - target.pos_xyz[0],
          obj.pos_xyz[1] - target.pos_xyz[1],
        );
        if (dist < 0.11) {
          relations.push(`near(${targetObject})`);
        } else {
          relations.push("cleared(workspace)");
        }
      }

      if (key === targetObject && dest) {
        const distToDest = Math.hypot(
          obj.pos_xyz[0] - dest.pos_xyz[0],
          obj.pos_xyz[1] - dest.pos_xyz[1],
        );
        if (distToDest < 0.075) {
          relations.push(`in(${destination})`);
        }
      }

      if (key === targetObject && obstacle) {
        const distToObs = Math.hypot(
          obj.pos_xyz[0] - obstacle.pos_xyz[0],
          obj.pos_xyz[1] - obstacle.pos_xyz[1],
        );
        if (distToObs < 0.11) {
          relations.push("blocked_top_by(obstacle)");
        }
      }
    }

    graphObjects[key] = {
      pos_xyz: [...obj.pos_xyz] as Vec3,
      bbox_xyz: [...obj.bbox_xyz] as Vec3,
      movable: obj.movable,
      relations,
      last_seen_step: sceneState.step,
    };
  }

  return {
    scene_id: sceneState.scene_id,
    step: sceneState.step,
    goal: {
      ...sceneState.goal,
      destination_xyz: [...sceneState.goal.destination_xyz] as Vec3,
    },
    objects: graphObjects,
    robot: {
      ee_xyz: [...sceneState.robot.ee_xyz] as Vec3,
      gripper_width: sceneState.robot.gripper_width,
      holding: sceneState.robot.holding,
    },
  };
}

export function createDemoState(options?: {
  scenario?: ScenarioName;
  arm?: ArmId;
  camera?: CameraName;
  seed?: number;
  trial?: number;
  target_object?: TargetObjectName;
  destination?: DestinationName;
  retrieved_patches?: MemoryItem[];
}): StateResponse {
  const scenario = options?.scenario ?? "blocking_obstacle";
  const arm = options?.arm ?? "arm2";
  const camera = options?.camera ?? "agentview";
  const seed = options?.seed ?? 0;
  const trial = options?.trial ?? 1;
  const targetObject = options?.target_object ?? "red_cube";
  const destination = options?.destination ?? "bin";

  const objects = buildInitialObjects(scenario);
  const destPos = getDestinationPos(scenario, destination);
  const instruction = `Pick up the ${targetObject.replace("_", " ")} and place it in the ${destination.replace("_", " ")}`;

  const sceneState: SceneState = {
    scene_id: `demo_${scenario}_s${seed}_t${trial}`,
    seed,
    step: 0,
    sim_steps: 0,
    objects,
    robot: {
      ee_xyz: [0.0, -0.02, 1.04],
      ee_quat_xyzw: UNIT_QUAT,
      gripper_width: 0.08,
      holding: null,
      ee_force_norm: 4.2,
    },
    goal: {
      instruction,
      target_object: targetObject,
      destination,
      destination_xyz: destPos,
      success: false,
    },
  };

  return {
    scenario,
    arm,
    camera,
    seed,
    trial,
    running: false,
    target_object: targetObject,
    destination,
    scene_state: sceneState,
    scene_graph: deriveSceneGraph(sceneState, targetObject, destination),
    safety: {
      ee_force_norm: 4.2,
      max_force_n: 120.0,
      gripper_width: 0.08,
      holding: null,
      ee_xyz: [0.0, -0.02, 1.04],
      violations_total: 0,
      zero_raw_torque_locked: true,
    },
    steps: [],
    last_diagnosis: null,
    retrieved_patches: options?.retrieved_patches ?? [],
    frame_b64: "",
    provider: "mock",
    available_providers: {
      mock: true,
      gemini: false,
      groq: false,
      mlx_vlm: false,
    },
    pip_wrist: true,
    wrist_frame_b64: null,
  };
}

export function applyDemoPerturbation(
  prev: StateResponse,
  kind: PerturbKind,
): { state: StateResponse; detail: string } {
  const nextObjects: Record<string, SceneObjectState> = {};
  for (const [k, v] of Object.entries(prev.scene_state.objects)) {
    nextObjects[k] = {
      ...v,
      pos_xyz: [...v.pos_xyz] as Vec3,
      quat_xyzw: [...v.quat_xyzw] as [number, number, number, number],
      bbox_xyz: [...v.bbox_xyz] as Vec3,
      contact_with: [...v.contact_with],
    };
  }

  const target = nextObjects[prev.target_object];
  let detail = "";
  let eeForce = prev.scene_state.robot.ee_force_norm;
  let holding = prev.scene_state.robot.holding;

  if (kind === "nudge" && target) {
    const clampedX = Math.max(-0.2, Math.min(0.2, target.pos_xyz[0] + 0.068));
    target.pos_xyz = [Number(clampedX.toFixed(3)), target.pos_xyz[1], target.pos_xyz[2]];
    detail = `Applied +68 mm lateral nudge to ${prev.target_object} (within MAX_NUDGE_DELTA_M = 0.25 m)`;
    eeForce = Math.min(48.5, eeForce + 12.4);
  } else if (kind === "slip" && target) {
    if (holding === prev.target_object) {
      holding = null;
      target.in_gripper = false;
      target.pos_xyz = [target.pos_xyz[0], target.pos_xyz[1], 0.824];
      target.contact_with = ["table"];
      detail = `Low-friction slip injected (μ = 0.03); ${prev.target_object} dropped onto tabletop`;
    } else {
      detail = `Injected low-friction grasp surface (μ = 0.03) on ${prev.target_object}`;
    }
    eeForce = 18.7;
  } else {
    detail = `Restored nominal contact friction (μ = 1.00) on ${prev.target_object}`;
    eeForce = 5.1;
  }

  const nextScene: SceneState = {
    ...prev.scene_state,
    sim_steps: prev.scene_state.sim_steps + 24,
    objects: nextObjects,
    robot: {
      ...prev.scene_state.robot,
      holding,
      ee_force_norm: Number(eeForce.toFixed(1)),
    },
  };

  const staticDest: DestinationName =
    prev.destination === "sort_zone" ? "sort_zone" : "bin";
  const nextState: StateResponse = {
    ...prev,
    scene_state: nextScene,
    scene_graph: deriveSceneGraph(nextScene, prev.target_object, staticDest),
    safety: {
      ...prev.safety,
      holding,
      ee_force_norm: Number(eeForce.toFixed(1)),
      ee_xyz: [...nextScene.robot.ee_xyz] as Vec3,
    },
  };

  return { state: nextState, detail };
}

interface DemoPlanFrame {
  step: StepRecord;
  ee_xyz: Vec3;
  gripper_width: number;
  holding: string | null;
  ee_force_norm: number;
  moveTargetTo?: Vec3;
  moveObstacleTo?: Vec3;
  taskSuccess?: boolean;
  newPatch?: MemoryItem;
}

function getFailureTemplate(
  scenario: ScenarioName,
  target: TargetObjectName,
): { signal: string; stage: string; rootCause: string; diagnosis: DiagnosisRecord } {
  switch (scenario) {
    case "blocking_obstacle":
    case "multi_object_clutter":
      return {
        signal: "blocked_by_obstacle",
        stage: "approach_and_grasp",
        rootCause: `Arch obstacle occluded direct vertical grasp corridor over ${target}`,
        diagnosis: {
          failure_stage: "approach_and_grasp",
          root_cause: `Obstacle blocks approach corridor to ${target}; require lateral clear prefix before pick`,
          verifier_signal: "blocked_by_obstacle",
          patch_id: `patch_${scenario}_clear_obs`,
          patch_type: "symbolic_prefix_and_param",
          param_delta: { approach_z_offset: 0.045, clearance_margin_m: 0.09 },
          symbolic_prefix: [
            { skill: "push_aside", target: "obstacle", dx: 0.14, dy: 0 },
            { skill: "grasp", target, approach: "top_down" },
          ],
        },
      };
    case "slippery_grasp":
      return {
        signal: "object_slipped_during_lift",
        stage: "lift_transport",
        rootCause: `Low surface friction caused ${target} to slip from parallel-jaw fingers during lift`,
        diagnosis: {
          failure_stage: "lift_transport",
          root_cause: `Insufficient grip closure and rapid lift acceleration on low-friction ${target}`,
          verifier_signal: "object_slipped_during_lift",
          patch_id: "patch_slippery_grip_boost",
          patch_type: "param_delta",
          param_delta: { grip_force_scale: 1.35, lift_speed_scale: 0.55, settle_steps: 14 },
          symbolic_prefix: [{ skill: "grasp", target, z_offset: -0.005, speed_scale: 0.35 }],
        },
      };
    case "mid_reach_nudge":
      return {
        signal: "target_shifted",
        stage: "reach_pregrasp",
        rootCause: `External +68 mm disturbance shifted ${target} mid-reach after initial pose estimate`,
        diagnosis: {
          failure_stage: "reach_pregrasp",
          root_cause: `Stale pre-reach pose after lateral disturbance on ${target}; trigger visual servo re-plan`,
          verifier_signal: "target_shifted",
          patch_id: "patch_nudge_visual_resync",
          patch_type: "symbolic_prefix_and_param",
          param_delta: { pregrasp_resync_hz: 4, approach_speed_scale: 0.72 },
          symbolic_prefix: [
            { skill: "move_to", target_xyz: [0.0, 0.0, 0.96], speed_scale: 0.45 },
            { skill: "grasp", target },
          ],
        },
      };
    case "swapped_layout":
      return {
        signal: "placement_missed_bin",
        stage: "place_release",
        rootCause: `Placement targeted default bin coordinates instead of swapped workspace layout`,
        diagnosis: {
          failure_stage: "place_release",
          root_cause: `Workspace bin relocated to (-0.14, -0.17); bind release pose to live scene-graph bin`,
          verifier_signal: "placement_missed_bin",
          patch_id: "patch_swapped_bin_grounding",
          patch_type: "param_delta",
          param_delta: { use_live_dest_xyz: true, release_z_margin: 0.03 },
          symbolic_prefix: [{ skill: "place", destination: "bin", release_height: 0.04 }],
        },
      };
    default:
      return {
        signal: "ok",
        stage: "none",
        rootCause: "Nominal execution",
        diagnosis: {
          failure_stage: "none",
          root_cause: "Nominal execution",
          verifier_signal: "ok",
          patch_id: "patch_nominal",
          patch_type: "none",
          param_delta: {},
          symbolic_prefix: [],
        },
      };
  }
}

export function buildDemoExecutionPlan(
  state: StateResponse,
  instruction: string,
  existingMemory: MemoryItem[],
): { frames: DemoPlanFrame[]; retrieved: MemoryItem[] } {
  const { scenario, arm, target_object, destination } = state;
  const targetObj = state.scene_state.objects[target_object];
  const staticDest: DestinationName = destination === "sort_zone" ? "sort_zone" : "bin";
  const destPos = getDestinationPos(scenario, staticDest);
  const targetPos: Vec3 = targetObj ? [...targetObj.pos_xyz] : [-0.05, -0.06, 0.824];
  const useMemory = arm === "arm2" || arm === "arm3";
  const useReflect = arm !== "arm0";
  const useResidual = arm === "arm3";

  const matchingPatch = useMemory
    ? existingMemory.find((m) => m.scenario === scenario) ?? null
    : null;
  const retrieved = matchingPatch ? [matchingPatch] : [];

  const isHardScenario = scenario !== "clean";
  const frames: DemoPlanFrame[] = [];
  let idx = 1;

  // Case 1: Clean scenario or Memory Hit on Arm 2/3 -> 1st-try clean success!
  if (!isHardScenario || matchingPatch) {
    if (scenario === "blocking_obstacle" || scenario === "multi_object_clutter") {
      frames.push({
        step: {
          step_index: idx++,
          skill_call: { skill: "push_aside", target: "obstacle", clearance_m: 0.14 },
          ok: true,
          status: "SUCCESS",
          verifier_signal: "ok",
          steps_taken: 42,
          duration_ms: 148,
          task_success: false,
          safety_error: null,
          provider_meta: {
            provider: "demo_replay",
            arm,
            patch_applied: matchingPatch?.patch_id ?? null,
            instruction,
          },
          residual_applied: useResidual,
          diagnosis: null,
        },
        ee_xyz: [targetPos[0] + 0.15, targetPos[1] + 0.08, 0.87],
        gripper_width: 0.03,
        holding: null,
        ee_force_norm: 26.4,
        moveObstacleTo: [0.19, -0.14, 0.848],
      });
    }

    frames.push({
      step: {
        step_index: idx++,
        skill_call: {
          skill: "grasp",
          target: target_object,
          grip_force_scale: matchingPatch ? 1.35 : 1.0,
        },
        ok: true,
        status: "SUCCESS",
        verifier_signal: "ok",
        steps_taken: 56,
        duration_ms: 184,
        task_success: false,
        safety_error: null,
        provider_meta: {
          provider: "demo_replay",
          arm,
          patch_applied: matchingPatch?.patch_id ?? null,
        },
        residual_applied: useResidual,
        diagnosis: null,
      },
      ee_xyz: [targetPos[0], targetPos[1], 0.84],
      gripper_width: 0.042,
      holding: target_object,
      ee_force_norm: 31.8,
      moveTargetTo: [targetPos[0], targetPos[1], 0.92],
    });

    frames.push({
      step: {
        step_index: idx++,
        skill_call: { skill: "place", target: target_object, destination },
        ok: true,
        status: "SUCCESS",
        verifier_signal: "ok",
        steps_taken: 64,
        duration_ms: 196,
        task_success: true,
        safety_error: null,
        provider_meta: {
          provider: "demo_replay",
          arm,
          patch_applied: matchingPatch?.patch_id ?? null,
        },
        residual_applied: useResidual,
        diagnosis: null,
      },
      ee_xyz: [destPos[0], destPos[1], destPos[2] + 0.08],
      gripper_width: 0.08,
      holding: null,
      ee_force_norm: 11.2,
      moveTargetTo: [destPos[0], destPos[1], destPos[2] + 0.024],
      taskSuccess: true,
    });

    return { frames, retrieved };
  }

  // Case 2: Hard scenario without memory patch -> initial failure!
  const failure = getFailureTemplate(scenario, target_object);

  frames.push({
    step: {
      step_index: idx++,
      skill_call: { skill: "grasp", target: target_object, mode: "nominal" },
      ok: false,
      status: "EXECUTION_FAILED",
      verifier_signal: failure.signal,
      steps_taken: 62,
      duration_ms: 215,
      task_success: false,
      safety_error: null,
      provider_meta: { provider: "demo_replay", arm, instruction },
      residual_applied: false,
      diagnosis: useReflect ? failure.diagnosis : null,
    },
    ee_xyz: [targetPos[0], targetPos[1], 0.89],
    gripper_width: 0.014,
    holding: null,
    ee_force_norm: 68.4,
    newPatch: useMemory
      ? {
          episode_id: `ep_${scenario}_${Date.now().toString(36).slice(-4)}`,
          scenario,
          verifier_signal: failure.signal,
          failed_skill_name: "grasp",
          root_cause: failure.diagnosis.root_cause,
          patch_id: failure.diagnosis.patch_id,
          patch_type: failure.diagnosis.patch_type,
          param_delta: failure.diagnosis.param_delta,
          symbolic_prefix: failure.diagnosis.symbolic_prefix,
          uses: 1,
          success_rate_on_reuse: 1.0,
          updated_at: new Date().toISOString(),
        }
      : undefined,
  });

  // Arm 0 has no REFLECT recovery -> stops after retry fails
  if (!useReflect) {
    frames.push({
      step: {
        step_index: idx++,
        skill_call: { skill: "grasp", target: target_object, mode: "nominal_retry" },
        ok: false,
        status: "EXECUTION_FAILED",
        verifier_signal: failure.signal,
        steps_taken: 60,
        duration_ms: 204,
        task_success: false,
        safety_error: null,
        provider_meta: { provider: "demo_replay", arm },
        residual_applied: false,
        diagnosis: null,
      },
      ee_xyz: [targetPos[0], targetPos[1], 0.94],
      gripper_width: 0.08,
      holding: null,
      ee_force_norm: 54.2,
      taskSuccess: false,
    });
    return { frames, retrieved };
  }

  // Arms 1/2/3 recover using FailureDiagnostician patch
  if (scenario === "blocking_obstacle" || scenario === "multi_object_clutter") {
    frames.push({
      step: {
        step_index: idx++,
        skill_call: { skill: "push_aside", target: "obstacle", patch: failure.diagnosis.patch_id },
        ok: true,
        status: "SUCCESS",
        verifier_signal: "ok",
        steps_taken: 44,
        duration_ms: 162,
        task_success: false,
        safety_error: null,
        provider_meta: { provider: "demo_replay", arm, recovery: true },
        residual_applied: useResidual,
        diagnosis: null,
      },
      ee_xyz: [targetPos[0] + 0.16, targetPos[1] + 0.08, 0.87],
      gripper_width: 0.025,
      holding: null,
      ee_force_norm: 28.9,
      moveObstacleTo: [0.19, -0.14, 0.848],
    });
  }

  frames.push({
    step: {
      step_index: idx++,
      skill_call: {
        skill: "grasp",
        target: target_object,
        patch: failure.diagnosis.patch_id,
        ...failure.diagnosis.param_delta,
      },
      ok: true,
      status: "SUCCESS",
      verifier_signal: "ok",
      steps_taken: 54,
      duration_ms: 178,
      task_success: false,
      safety_error: null,
      provider_meta: { provider: "demo_replay", arm, recovery: true },
      residual_applied: useResidual,
      diagnosis: null,
    },
    ee_xyz: [targetPos[0], targetPos[1], 0.84],
    gripper_width: 0.042,
    holding: target_object,
    ee_force_norm: 34.1,
    moveTargetTo: [targetPos[0], targetPos[1], 0.93],
  });

  frames.push({
    step: {
      step_index: idx++,
      skill_call: { skill: "place", target: target_object, destination },
      ok: true,
      status: "SUCCESS",
      verifier_signal: "ok",
      steps_taken: 60,
      duration_ms: 188,
      task_success: true,
      safety_error: null,
      provider_meta: { provider: "demo_replay", arm, recovery: true },
      residual_applied: useResidual,
      diagnosis: null,
    },
    ee_xyz: [destPos[0], destPos[1], destPos[2] + 0.08],
    gripper_width: 0.08,
    holding: null,
    ee_force_norm: 10.6,
    moveTargetTo: [destPos[0], destPos[1], destPos[2] + 0.024],
    taskSuccess: true,
  });

  return { frames, retrieved };
}

export const DEMO_ABLATION_SUMMARY: AblationSummary = {
  mode: "phase3_demo_replay",
  benchmark_scope: "Demo replay benchmark (offline preview — connect FastAPI :8765 for live run)",
  provider: "demo_replay",
  trials_per_scenario: 5,
  eval_seeds: [0, 1, 2, 3, 4],
  max_steps: 10,
  scenarios: [
    "clean",
    "blocking_obstacle",
    "mid_reach_nudge",
    "slippery_grasp",
    "swapped_layout",
    "multi_object_clutter",
  ],
  non_discriminating_scenarios: ["clean"],
  per_scenario: {
    clean: {
      non_discriminating: true,
      arm0: {
        episodes: 5,
        successes: 5,
        success_rate: 1.0,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 4,
        trial2plus_first_try_rate: 1.0,
        episodes_with_failure: 0,
        recovered_after_failure: 0,
        recovery_rate: null,
        avg_steps: 2.0,
        avg_latency_ms: 162,
        safety_violations: 0,
      },
      arm1: {
        episodes: 5,
        successes: 5,
        success_rate: 1.0,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 4,
        trial2plus_first_try_rate: 1.0,
        episodes_with_failure: 0,
        recovered_after_failure: 0,
        recovery_rate: null,
        avg_steps: 2.0,
        avg_latency_ms: 165,
        safety_violations: 0,
      },
      arm2: {
        episodes: 5,
        successes: 5,
        success_rate: 1.0,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 4,
        trial2plus_first_try_rate: 1.0,
        episodes_with_failure: 0,
        recovered_after_failure: 0,
        recovery_rate: null,
        avg_steps: 2.0,
        avg_latency_ms: 168,
        safety_violations: 0,
      },
      arm3: {
        episodes: 5,
        successes: 5,
        success_rate: 1.0,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 4,
        trial2plus_first_try_rate: 1.0,
        episodes_with_failure: 0,
        recovered_after_failure: 0,
        recovery_rate: null,
        avg_steps: 2.0,
        avg_latency_ms: 171,
        safety_violations: 0,
      },
    },
    blocking_obstacle: {
      arm0: {
        episodes: 5,
        successes: 1,
        success_rate: 0.2,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 0,
        trial2plus_first_try_rate: 0.0,
        episodes_with_failure: 4,
        recovered_after_failure: 0,
        recovery_rate: 0.0,
        avg_steps: 6.4,
        avg_latency_ms: 194,
        safety_violations: 0,
      },
      arm1: {
        episodes: 5,
        successes: 4,
        success_rate: 0.8,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 0,
        trial2plus_first_try_rate: 0.0,
        episodes_with_failure: 5,
        recovered_after_failure: 4,
        recovery_rate: 0.8,
        avg_steps: 4.6,
        avg_latency_ms: 218,
        safety_violations: 0,
      },
      arm2: {
        episodes: 5,
        successes: 5,
        success_rate: 1.0,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 4,
        trial2plus_first_try_rate: 1.0,
        episodes_with_failure: 1,
        recovered_after_failure: 1,
        recovery_rate: 1.0,
        avg_steps: 3.2,
        avg_latency_ms: 186,
        safety_violations: 0,
      },
      arm3: {
        episodes: 5,
        successes: 5,
        success_rate: 1.0,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 4,
        trial2plus_first_try_rate: 1.0,
        episodes_with_failure: 1,
        recovered_after_failure: 1,
        recovery_rate: 1.0,
        avg_steps: 3.0,
        avg_latency_ms: 191,
        safety_violations: 0,
      },
    },
    mid_reach_nudge: {
      arm0: {
        episodes: 5,
        successes: 1,
        success_rate: 0.2,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 1,
        trial2plus_first_try_rate: 0.25,
        episodes_with_failure: 4,
        recovered_after_failure: 0,
        recovery_rate: 0.0,
        avg_steps: 6.2,
        avg_latency_ms: 188,
        safety_violations: 0,
      },
      arm1: {
        episodes: 5,
        successes: 4,
        success_rate: 0.8,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 1,
        trial2plus_first_try_rate: 0.25,
        episodes_with_failure: 4,
        recovered_after_failure: 3,
        recovery_rate: 0.75,
        avg_steps: 4.2,
        avg_latency_ms: 210,
        safety_violations: 0,
      },
      arm2: {
        episodes: 5,
        successes: 4,
        success_rate: 0.8,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 3,
        trial2plus_first_try_rate: 0.75,
        episodes_with_failure: 2,
        recovered_after_failure: 1,
        recovery_rate: 0.5,
        avg_steps: 3.4,
        avg_latency_ms: 184,
        safety_violations: 0,
      },
      arm3: {
        episodes: 5,
        successes: 5,
        success_rate: 1.0,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 4,
        trial2plus_first_try_rate: 1.0,
        episodes_with_failure: 1,
        recovered_after_failure: 1,
        recovery_rate: 1.0,
        avg_steps: 2.6,
        avg_latency_ms: 189,
        safety_violations: 0,
      },
    },
    slippery_grasp: {
      arm0: {
        episodes: 5,
        successes: 0,
        success_rate: 0.0,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 0,
        trial2plus_first_try_rate: 0.0,
        episodes_with_failure: 5,
        recovered_after_failure: 0,
        recovery_rate: 0.0,
        avg_steps: 6.8,
        avg_latency_ms: 192,
        safety_violations: 0,
      },
      arm1: {
        episodes: 5,
        successes: 4,
        success_rate: 0.8,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 0,
        trial2plus_first_try_rate: 0.0,
        episodes_with_failure: 5,
        recovered_after_failure: 4,
        recovery_rate: 0.8,
        avg_steps: 4.4,
        avg_latency_ms: 215,
        safety_violations: 0,
      },
      arm2: {
        episodes: 5,
        successes: 5,
        success_rate: 1.0,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 4,
        trial2plus_first_try_rate: 1.0,
        episodes_with_failure: 1,
        recovered_after_failure: 1,
        recovery_rate: 1.0,
        avg_steps: 2.8,
        avg_latency_ms: 182,
        safety_violations: 0,
      },
      arm3: {
        episodes: 5,
        successes: 5,
        success_rate: 1.0,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 4,
        trial2plus_first_try_rate: 1.0,
        episodes_with_failure: 1,
        recovered_after_failure: 1,
        recovery_rate: 1.0,
        avg_steps: 2.4,
        avg_latency_ms: 185,
        safety_violations: 0,
      },
    },
    swapped_layout: {
      arm0: {
        episodes: 5,
        successes: 2,
        success_rate: 0.4,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 1,
        trial2plus_first_try_rate: 0.25,
        episodes_with_failure: 3,
        recovered_after_failure: 0,
        recovery_rate: 0.0,
        avg_steps: 5.4,
        avg_latency_ms: 181,
        safety_violations: 0,
      },
      arm1: {
        episodes: 5,
        successes: 4,
        success_rate: 0.8,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 1,
        trial2plus_first_try_rate: 0.25,
        episodes_with_failure: 4,
        recovered_after_failure: 3,
        recovery_rate: 0.75,
        avg_steps: 3.8,
        avg_latency_ms: 204,
        safety_violations: 0,
      },
      arm2: {
        episodes: 5,
        successes: 5,
        success_rate: 1.0,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 4,
        trial2plus_first_try_rate: 1.0,
        episodes_with_failure: 1,
        recovered_after_failure: 1,
        recovery_rate: 1.0,
        avg_steps: 2.4,
        avg_latency_ms: 179,
        safety_violations: 0,
      },
      arm3: {
        episodes: 5,
        successes: 5,
        success_rate: 1.0,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 4,
        trial2plus_first_try_rate: 1.0,
        episodes_with_failure: 1,
        recovered_after_failure: 1,
        recovery_rate: 1.0,
        avg_steps: 2.4,
        avg_latency_ms: 181,
        safety_violations: 0,
      },
    },
    multi_object_clutter: {
      arm0: {
        episodes: 5,
        successes: 1,
        success_rate: 0.2,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 0,
        trial2plus_first_try_rate: 0.0,
        episodes_with_failure: 4,
        recovered_after_failure: 0,
        recovery_rate: 0.0,
        avg_steps: 6.6,
        avg_latency_ms: 199,
        safety_violations: 0,
      },
      arm1: {
        episodes: 5,
        successes: 3,
        success_rate: 0.6,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 0,
        trial2plus_first_try_rate: 0.0,
        episodes_with_failure: 5,
        recovered_after_failure: 3,
        recovery_rate: 0.6,
        avg_steps: 5.0,
        avg_latency_ms: 224,
        safety_violations: 0,
      },
      arm2: {
        episodes: 5,
        successes: 4,
        success_rate: 0.8,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 3,
        trial2plus_first_try_rate: 0.75,
        episodes_with_failure: 2,
        recovered_after_failure: 1,
        recovery_rate: 0.5,
        avg_steps: 3.6,
        avg_latency_ms: 192,
        safety_violations: 0,
      },
      arm3: {
        episodes: 5,
        successes: 5,
        success_rate: 1.0,
        trial2_plus_count: 4,
        first_try_success_trial2_plus: 4,
        trial2plus_first_try_rate: 1.0,
        episodes_with_failure: 1,
        recovered_after_failure: 1,
        recovery_rate: 1.0,
        avg_steps: 3.0,
        avg_latency_ms: 195,
        safety_violations: 0,
      },
    },
  },
  overall: {
    arm0: {
      episodes: 30,
      successes: 10,
      success_rate: 0.3333,
      trial2_plus_count: 24,
      first_try_success_trial2_plus: 6,
      trial2plus_first_try_rate: 0.25,
      episodes_with_failure: 20,
      recovered_after_failure: 0,
      recovery_rate: 0.0,
      avg_steps: 5.57,
      avg_latency_ms: 186,
      safety_violations: 0,
    },
    arm1: {
      episodes: 30,
      successes: 24,
      success_rate: 0.8,
      trial2_plus_count: 24,
      first_try_success_trial2_plus: 6,
      trial2plus_first_try_rate: 0.25,
      episodes_with_failure: 23,
      recovered_after_failure: 17,
      recovery_rate: 0.7391,
      avg_steps: 4.0,
      avg_latency_ms: 206,
      safety_violations: 0,
    },
    arm2: {
      episodes: 30,
      successes: 28,
      success_rate: 0.9333,
      trial2_plus_count: 24,
      first_try_success_trial2_plus: 22,
      trial2plus_first_try_rate: 0.9167,
      episodes_with_failure: 7,
      recovered_after_failure: 5,
      recovery_rate: 0.7143,
      avg_steps: 2.9,
      avg_latency_ms: 182,
      safety_violations: 0,
    },
    arm3: {
      episodes: 30,
      successes: 30,
      success_rate: 1.0,
      trial2_plus_count: 24,
      first_try_success_trial2_plus: 24,
      trial2plus_first_try_rate: 1.0,
      episodes_with_failure: 5,
      recovered_after_failure: 5,
      recovery_rate: 1.0,
      avg_steps: 2.57,
      avg_latency_ms: 185,
      safety_violations: 0,
    },
  },
};
