/**
 * Exact shared API & WebSocket contract matching FastAPI backend (Order 4B).
 */

export type ScenarioName =
  | "clean"
  | "blocking_obstacle"
  | "mid_reach_nudge"
  | "slippery_grasp"
  | "swapped_layout"
  | "multi_object_clutter";

export type ArmId = "arm0" | "arm1" | "arm2" | "arm3";

export type CameraName = "agentview" | "frontview" | "robot0_eye_in_hand";

export type ProviderName = "mock" | "gemini" | "groq" | "mlx_vlm";

export type AvailableProvidersMap = Record<ProviderName, boolean>;

export type TargetObjectName = "red_cube" | "blue_cube" | "green_cube";

export type DestinationName = "bin" | "sort_zone";

export type PerturbKind = "nudge" | "slip" | "reset_friction";

export type Vec3 = [number, number, number];
export type QuatXYZW = [number, number, number, number];

export interface HealthResponse {
  ok: boolean;
  version: string;
  scenarios: ScenarioName[];
  arms: ArmId[];
  cameras: CameraName[];
  busy: boolean;
  ui_built: boolean;
  provider?: ProviderName;
  available_providers?: Partial<AvailableProvidersMap>;
}

export interface SceneObjectState {
  name: string;
  pos_xyz: Vec3;
  quat_xyzw: QuatXYZW;
  bbox_xyz: Vec3;
  in_gripper: boolean;
  contact_with: string[];
  movable: boolean;
}

export interface RobotState {
  ee_xyz: Vec3;
  ee_quat_xyzw: QuatXYZW;
  gripper_width: number;
  holding: string | null;
  ee_force_norm: number;
}

export interface GoalState {
  instruction: string;
  target_object: string;
  destination: string;
  destination_xyz: Vec3;
  success: boolean;
}

export interface SceneState {
  scene_id: string;
  seed: number;
  step: number;
  sim_steps: number;
  objects: Record<string, SceneObjectState>;
  robot: RobotState;
  goal: GoalState;
}

export interface SceneGraphObject {
  pos_xyz: Vec3;
  bbox_xyz: Vec3;
  movable: boolean;
  relations: string[];
  last_seen_step: number;
}

export interface SceneGraph {
  scene_id: string;
  step: number;
  goal: GoalState | string;
  objects: Record<string, SceneGraphObject>;
  robot: {
    ee_xyz: Vec3;
    gripper_width: number;
    holding: string | null;
  };
}

export interface SafetyTelemetry {
  ee_force_norm: number;
  max_force_n: number;
  gripper_width: number;
  holding: string | null;
  ee_xyz: Vec3;
  violations_total: number;
  zero_raw_torque_locked: true;
}

export type SymbolicPrefixEntry = Record<string, unknown> | string;

export function formatSymbolicStep(entry: SymbolicPrefixEntry): string {
  if (typeof entry === "string") return entry;
  if (!entry || typeof entry !== "object" || Array.isArray(entry)) {
    return String(entry ?? "");
  }
  const skillName =
    typeof entry.skill === "string"
      ? entry.skill
      : typeof entry.name === "string"
        ? entry.name
        : null;
  const params = Object.entries(entry)
    .filter(([k]) => k !== "skill" && k !== "name")
    .map(([k, v]) => {
      const formatted =
        Array.isArray(v) || (v !== null && typeof v === "object")
          ? JSON.stringify(v)
          : String(v);
      return k === "target" || k === "destination" ? formatted : `${k}=${formatted}`;
    });
  if (skillName) {
    return params.length > 0 ? `${skillName}(${params.join(", ")})` : skillName;
  }
  try {
    return JSON.stringify(entry);
  } catch {
    return "[symbolic_step]";
  }
}

export interface SafetyErrorPayload {
  code: string;
  message: string;
  field?: string | null;
  bounds?: Record<string, number[]> | null;
}

export interface DiagnosisRecord {
  failure_stage: string;
  root_cause: string;
  verifier_signal: string;
  patch_id: string;
  patch_type: string;
  param_delta: Record<string, number | string | boolean>;
  symbolic_prefix: SymbolicPrefixEntry[];
}

export interface StepRecord {
  step_index: number;
  skill_call: Record<string, unknown> | string;
  ok: boolean;
  status: string;
  verifier_signal: string;
  steps_taken: number;
  duration_ms: number;
  task_success: boolean;
  safety_error: SafetyErrorPayload | string | null;
  provider_meta: Record<string, unknown> | null;
  residual_applied: boolean;
  diagnosis: DiagnosisRecord | null;
}

export interface MemoryItem {
  episode_id: string;
  scenario: string;
  verifier_signal: string;
  failed_skill_name: string;
  root_cause: string;
  patch_id: string;
  patch_type: string;
  param_delta: Record<string, number | string | boolean>;
  symbolic_prefix: SymbolicPrefixEntry[];
  uses: number;
  success_rate_on_reuse: number;
  updated_at: string;
}

export interface StateResponse {
  scenario: ScenarioName;
  arm: ArmId;
  camera: CameraName;
  seed: number;
  trial: number;
  running: boolean;
  target_object: TargetObjectName;
  destination: DestinationName | TargetObjectName;
  scene_state: SceneState;
  scene_graph: SceneGraph;
  safety: SafetyTelemetry;
  steps: StepRecord[];
  last_diagnosis: DiagnosisRecord | null;
  retrieved_patches: MemoryItem[];
  frame_b64: string;
  provider: ProviderName;
  available_providers: AvailableProvidersMap;
  pip_wrist: boolean;
  wrist_frame_b64: string | null;
}

export interface ResetRequest {
  scenario?: ScenarioName;
  seed?: number;
  arm?: ArmId;
  camera?: CameraName;
  target_object?: TargetObjectName;
  destination?: DestinationName;
  provider?: ProviderName;
  pip_wrist?: boolean;
}

export interface CommandRequest {
  instruction: string;
  arm?: ArmId;
  scenario?: ScenarioName;
  target_object?: TargetObjectName;
  destination?: DestinationName;
  max_steps?: number;
  reset_first?: boolean;
  provider?: ProviderName;
  pip_wrist?: boolean;
}

export interface CommandResponse {
  ok?: boolean;
  task_success?: boolean;
  state: StateResponse;
  [key: string]: unknown;
}

export interface PerturbRequest {
  kind: PerturbKind;
}

export interface PerturbResponse {
  ok: boolean;
  kind: PerturbKind;
  target_object: string;
  detail: string;
  state: StateResponse;
}

export interface MemoryQueryResponse {
  count: number;
  patches: MemoryItem[];
}

export interface MemoryResetResponse {
  ok: boolean;
  cleared: number;
}

export interface ArmMetrics {
  episodes: number;
  successes: number;
  success_rate: number;
  trial2_plus_count: number;
  first_try_success_trial2_plus: number;
  trial2plus_first_try_rate: number | null;
  episodes_with_failure: number;
  recovered_after_failure: number;
  recovery_rate: number | null;
  avg_steps: number;
  avg_latency_ms: number;
  safety_violations: number;
}

export interface ScenarioAblationEntry {
  arm0: ArmMetrics;
  arm1: ArmMetrics;
  arm2: ArmMetrics;
  arm3: ArmMetrics;
  non_discriminating?: boolean;
}

export interface AblationSummary {
  mode?: string;
  benchmark_scope?: string;
  provider?: string;
  trials_per_scenario?: number;
  eval_seeds?: number[];
  max_steps?: number;
  scenarios: string[];
  non_discriminating_scenarios?: string[];
  arm_names?: Record<ArmId, string>;
  arm_definitions?: Record<ArmId, string>;
  per_scenario: Record<string, ScenarioAblationEntry>;
  overall: Record<ArmId, ArmMetrics>;
}

export interface AblationArtifactUrls {
  success_rate_png?: string;
  steps_by_scenario_png?: string;
  summary_json?: string;
  metrics_csv?: string;
}

export interface AblationResponse {
  available: boolean;
  summary: AblationSummary | null;
  artifact_urls: AblationArtifactUrls;
}

export interface WsFramePayload {
  frame_b64: string;
  wrist_frame_b64?: string | null;
  camera?: CameraName;
  step_index?: number;
}

export type LiveWsMessage =
  | { type: "state"; payload: StateResponse }
  | { type: "step"; payload: StepRecord }
  | { type: "frame"; payload: WsFramePayload | string }
  | { type: "done"; payload: { state?: StateResponse; task_success?: boolean; [key: string]: unknown } }
  | { type: "error"; payload: { detail?: string; message?: string } | string };

export type ReplayPhase =
  | "PLAN"
  | "EXECUTE"
  | "FAIL"
  | "PERTURB"
  | "REFLECT"
  | "MEMORY_HIT"
  | "SAFETY_OK"
  | "VERIFIED";

export interface ReplayTimelineEvent {
  t_s: number;
  step_index: number;
  stage_label: string;
  phase: ReplayPhase;
  skill_call: string;
  verifier_signal: string;
  memory_hit: boolean;
  reflect_diagnosis: string | null;
  safety_force_n: number;
  violations_total: number;
}

export type ReplaySummaryValue = string | number | boolean | number[];

export interface ReplayBundle {
  id: string;
  title: string;
  subtitle: string;
  scenario: ScenarioName;
  arm: string;
  provider: string;
  fps: number;
  duration_s: number;
  video_file: string;
  task_success: boolean;
  violations_total: number;
  summary_metrics: Record<string, ReplaySummaryValue>;
  timeline: ReplayTimelineEvent[];
}

export interface ReplaySyncSnapshot {
  bundle: ReplayBundle;
  currentTime: number;
  activeIdx: number;
  activeEvent: ReplayTimelineEvent;
  seenEvents: ReplayTimelineEvent[];
  latestDiagnosisEvent: ReplayTimelineEvent | null;
  hasMemoryHit: boolean;
  hasPerturbOrFail: boolean;
  hasReflect: boolean;
  isPlaying: boolean;
}

export const ALL_SCENARIOS: readonly ScenarioName[] = [
  "clean",
  "blocking_obstacle",
  "mid_reach_nudge",
  "slippery_grasp",
  "swapped_layout",
  "multi_object_clutter",
] as const;

export const ALL_ARMS: readonly ArmId[] = ["arm0", "arm1", "arm2", "arm3"] as const;

export const ALL_CAMERAS: readonly CameraName[] = [
  "agentview",
  "frontview",
  "robot0_eye_in_hand",
] as const;

export const ALL_PROVIDERS: readonly ProviderName[] = [
  "mock",
  "gemini",
  "groq",
  "mlx_vlm",
] as const;

export const DEFAULT_AVAILABLE_PROVIDERS: AvailableProvidersMap = {
  mock: true,
  gemini: false,
  groq: false,
  mlx_vlm: false,
};

export const PROVIDER_META: Record<
  ProviderName,
  { label: string; shortLabel: string; unavailableHint: string; shortHint: string }
> = {
  mock: {
    label: "Offline Mock",
    shortLabel: "Mock",
    unavailableHint: "Deterministic local planner (always available)",
    shortHint: "Local deterministic",
  },
  gemini: {
    label: "Gemini Live VLM",
    shortLabel: "Gemini",
    unavailableHint: "Set GEMINI_API_KEY in local terminal",
    shortHint: "Set GEMINI_API_KEY",
  },
  groq: {
    label: "Groq",
    shortLabel: "Groq",
    unavailableHint: "Set GROQ_API_KEY in local terminal",
    shortHint: "Set GROQ_API_KEY",
  },
  mlx_vlm: {
    label: "Local MLX VLM",
    shortLabel: "MLX VLM",
    unavailableHint: "Install mlx-vlm on Apple Silicon",
    shortHint: "Install mlx-vlm",
  },
};

export const ALL_TARGETS: readonly TargetObjectName[] = [
  "red_cube",
  "blue_cube",
  "green_cube",
] as const;

export const ALL_DESTINATIONS: readonly DestinationName[] = ["bin", "sort_zone"] as const;

export const ARM_META: Record<
  ArmId,
  { shortLabel: string; code: string; description: string; colorVar: string; hex: string }
> = {
  arm0: {
    shortLabel: "Arm 0",
    code: "no_memory_no_reflect",
    description: "Stateless System-2 planner + primitives",
    colorVar: "var(--chart-arm0)",
    hex: "#0072B2",
  },
  arm1: {
    shortLabel: "Arm 1",
    code: "reflect_only",
    description: "In-episode REFLECT diagnostician (no SQLite memory)",
    colorVar: "var(--chart-arm1)",
    hex: "#E69F00",
  },
  arm2: {
    shortLabel: "Arm 2",
    code: "memory_plus_reflect",
    description: "Episodic sqlite-vec memory + REFLECT",
    colorVar: "var(--chart-arm2)",
    hex: "#009E73",
  },
  arm3: {
    shortLabel: "Arm 3",
    code: "memory_plus_residual_rl",
    description: "Episodic memory + REFLECT + frozen residual RL",
    colorVar: "var(--chart-arm3)",
    hex: "#CC79A7",
  },
};

export const SCENARIO_LABELS: Record<ScenarioName, string> = {
  clean: "Clean Pick & Place",
  blocking_obstacle: "Blocking Obstacle",
  mid_reach_nudge: "Mid-Reach Nudge",
  slippery_grasp: "Slippery Grasp",
  swapped_layout: "Swapped Layout",
  multi_object_clutter: "Multi-Object Clutter",
};

export const CAMERA_LABELS: Record<CameraName, string> = {
  agentview: "Agent View",
  frontview: "Front View",
  robot0_eye_in_hand: "Wrist Cam",
};
