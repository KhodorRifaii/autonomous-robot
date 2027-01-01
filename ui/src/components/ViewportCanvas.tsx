import { Camera, CheckCircle2, Crosshair, Loader2, PictureInPicture2 } from "lucide-react";
import {
  ALL_CAMERAS,
  CAMERA_LABELS,
  type CameraName,
  type StateResponse,
  type Vec3,
} from "../types/studio";

interface ViewportCanvasProps {
  state: StateResponse;
  isLiveMode: boolean;
  isLocked: boolean;
  onSwitchCamera: (camera: CameraName) => void;
  onTogglePipWrist: (enabled: boolean) => void;
}

const CUBE_COLORS: Record<string, { fill: string; stroke: string; label: string }> = {
  red_cube: { fill: "#EF4444", stroke: "#FCA5A5", label: "RED" },
  blue_cube: { fill: "#3B82F6", stroke: "#93C5FD", label: "BLUE" },
  green_cube: { fill: "#10B981", stroke: "#6EE7B7", label: "GREEN" },
};

function mapWorldToSvg(pos: Vec3, camera: CameraName): { x: number; y: number } {
  const [wx, wy, wz] = pos;
  if (camera === "frontview") {
    // Front elevation: X horizontal, Z vertical (table at z=0.804 -> y=340, z=1.12 -> y=90)
    const x = 320 + wx * 920;
    const y = 355 - (wz - 0.78) * 760;
    return { x: Math.max(48, Math.min(592, x)), y: Math.max(54, Math.min(395, y)) };
  }
  if (camera === "robot0_eye_in_hand") {
    // Close-up wrist view centered slightly on workspace
    const x = 320 + wx * 1120;
    const y = 240 - wy * 960;
    return { x: Math.max(42, Math.min(598, x)), y: Math.max(48, Math.min(432, y)) };
  }
  // Default: agentview isometric-tilted tabletop projection
  const x = 320 + wx * 940 - wy * 160;
  const y = 250 - wy * 620 - (wz - 0.804) * 380;
  return { x: Math.max(48, Math.min(592, x)), y: Math.max(56, Math.min(420, y)) };
}

function ProceduralSimCanvas({ state }: { state: StateResponse }) {
  const { camera, scene_state, target_object, destination } = state;
  const objects = scene_state.objects;
  const eePt = mapWorldToSvg(scene_state.robot.ee_xyz, camera);
  const binObj = objects.bin;
  const sortObj = objects.sort_zone;
  const obstacleObj = objects.obstacle;
  const binPt = binObj ? mapWorldToSvg(binObj.pos_xyz, camera) : null;
  const sortPt = sortObj ? mapWorldToSvg(sortObj.pos_xyz, camera) : null;
  const obsPt = obstacleObj ? mapWorldToSvg(obstacleObj.pos_xyz, camera) : null;

  const cubeKeys = ["red_cube", "blue_cube", "green_cube"] as const;

  return (
    <svg
      viewBox="0 0 640 480"
      role="img"
      aria-label={`Procedural Panda tabletop simulation in ${CAMERA_LABELS[camera]} showing cubes, destinations, and end-effector`}
      className="h-full w-full select-none"
      style={{ direction: "ltr" }}
    >
      <title>Panda Manipulation Tabletop Simulation ({CAMERA_LABELS[camera]})</title>
      <desc>
        Interactive top-down/elevation view of the Franka Panda end-effector, three target cubes,
        blocking arch obstacle, bin, and sort zone.
      </desc>

      <defs>
        <pattern id="sim-grid" width="32" height="32" patternUnits="userSpaceOnUse">
          <path
            d="M 32 0 L 0 0 0 32"
            fill="none"
            stroke="#1E2633"
            strokeWidth="0.8"
          />
        </pattern>
      </defs>

      {/* Canvas backdrop */}
      <rect x="0" y="0" width="640" height="480" fill="#0B1017" />
      <rect x="0" y="0" width="640" height="480" fill="url(#sim-grid)" opacity="0.65" />

      {/* Tabletop surface */}
      {camera === "frontview" ? (
        <g>
          <rect x="44" y="344" width="552" height="20" rx="2" fill="#151C28" stroke="#2D3A4F" />
          <line x1="44" y1="344" x2="596" y2="344" stroke="#3D4B61" strokeWidth="1.5" />
          <text
            x="56"
            y="380"
            fill="#8090A8"
            fontSize="10"
            fontFamily="JetBrains Mono, monospace"
          >
            TABLETOP Z = 0.804 m · FRONT ELEVATION
          </text>
        </g>
      ) : (
        <g>
          <rect
            x="56"
            y="72"
            width="528"
            height="336"
            rx="6"
            fill="#121824"
            stroke="#293548"
            strokeWidth="1.5"
          />
          {/* Safe Workspace Boundary */}
          <rect
            x="92"
            y="102"
            width="456"
            height="276"
            rx="4"
            fill="none"
            stroke="#22D3EE"
            strokeOpacity="0.28"
            strokeDasharray="6 4"
            strokeWidth="1"
          />
          <text
            x="100"
            y="368"
            fill="#8090A8"
            fontSize="9.5"
            fontFamily="JetBrains Mono, monospace"
          >
            SAFETYGATE WORKSPACE ENVELOPE
          </text>
        </g>
      )}

      {/* Bin destination */}
      {binPt ? (
        <g transform={`translate(${binPt.x}, ${binPt.y})`}>
          <rect
            x="-44"
            y="-34"
            width="88"
            height="68"
            rx="4"
            fill="#162030"
            stroke={destination === "bin" ? "#22D3EE" : "#3D4B61"}
            strokeWidth={destination === "bin" ? "2" : "1.2"}
          />
          <rect
            x="-36"
            y="-26"
            width="72"
            height="52"
            rx="2"
            fill="#0D141F"
            stroke="#273449"
            strokeDasharray="3 3"
          />
          <text
            x="0"
            y="-40"
            textAnchor="middle"
            fill={destination === "bin" ? "#22D3EE" : "#A3B1C6"}
            fontSize="10"
            fontWeight="600"
            fontFamily="JetBrains Mono, monospace"
          >
            BIN {destination === "bin" ? "★" : ""}
          </text>
        </g>
      ) : null}

      {/* Sort Zone destination */}
      {sortPt ? (
        <g transform={`translate(${sortPt.x}, ${sortPt.y})`}>
          <rect
            x="-44"
            y="-34"
            width="88"
            height="68"
            rx="4"
            fill="#131E22"
            stroke={destination === "sort_zone" ? "#34D399" : "#3D4B61"}
            strokeWidth={destination === "sort_zone" ? "2" : "1.2"}
            strokeDasharray="5 3"
          />
          <text
            x="0"
            y="-40"
            textAnchor="middle"
            fill={destination === "sort_zone" ? "#34D399" : "#A3B1C6"}
            fontSize="10"
            fontWeight="600"
            fontFamily="JetBrains Mono, monospace"
          >
            SORT_ZONE {destination === "sort_zone" ? "★" : ""}
          </text>
        </g>
      ) : null}

      {/* Blocking Arch Obstacle */}
      {obsPt ? (
        <g transform={`translate(${obsPt.x}, ${obsPt.y})`}>
          <rect
            x="-58"
            y="-14"
            width="116"
            height="28"
            rx="3"
            fill="#2B2113"
            stroke="#F59E0B"
            strokeWidth="1.8"
          />
          <line x1="-48" y1="-14" x2="-36" y2="14" stroke="#F59E0B" strokeOpacity="0.45" />
          <line x1="-18" y1="-14" x2="-6" y2="14" stroke="#F59E0B" strokeOpacity="0.45" />
          <line x1="12" y1="-14" x2="24" y2="14" stroke="#F59E0B" strokeOpacity="0.45" />
          <line x1="42" y1="-14" x2="54" y2="14" stroke="#F59E0B" strokeOpacity="0.45" />
          <text
            x="0"
            y="-20"
            textAnchor="middle"
            fill="#FBBF24"
            fontSize="9.5"
            fontWeight="600"
            fontFamily="JetBrains Mono, monospace"
          >
            ARCH OBSTACLE
          </text>
        </g>
      ) : null}

      {/* 3 Color-Coded Cubes */}
      {cubeKeys.map((key) => {
        const obj = objects[key];
        if (!obj) return null;
        const pt = mapWorldToSvg(obj.pos_xyz, camera);
        const palette = CUBE_COLORS[key];
        const isTarget = target_object === key;
        return (
          <g key={key} transform={`translate(${pt.x}, ${pt.y})`}>
            {isTarget ? (
              <circle
                r="24"
                fill="none"
                stroke="#22D3EE"
                strokeWidth="1.2"
                strokeDasharray="4 3"
              />
            ) : null}
            <rect
              x="-15"
              y="-15"
              width="30"
              height="30"
              rx="3"
              fill={palette.fill}
              stroke={palette.stroke}
              strokeWidth="1.8"
            />
            <text
              x="0"
              y="30"
              textAnchor="middle"
              fill="#E6ECF5"
              fontSize="9.5"
              fontWeight="600"
              fontFamily="JetBrains Mono, monospace"
            >
              {palette.label}
            </text>
          </g>
        );
      })}

      {/* Panda Arm Base & Link to End-Effector */}
      <g>
        <line
          x1="320"
          y1={camera === "frontview" ? 64 : 444}
          x2={eePt.x}
          y2={eePt.y}
          stroke="#64748B"
          strokeWidth="6"
          strokeLinecap="round"
        />
        <line
          x1="320"
          y1={camera === "frontview" ? 64 : 444}
          x2={eePt.x}
          y2={eePt.y}
          stroke="#CBD5E1"
          strokeWidth="2"
          strokeLinecap="round"
        />
        {/* End-Effector Parallel Jaw */}
        <g transform={`translate(${eePt.x}, ${eePt.y})`}>
          <circle r="11" fill="#111620" stroke="#22D3EE" strokeWidth="2" />
          <line
            x1={-Math.max(5, scene_state.robot.gripper_width * 180)}
            y1="-8"
            x2={-Math.max(5, scene_state.robot.gripper_width * 180)}
            y2="8"
            stroke="#E6ECF5"
            strokeWidth="2.5"
          />
          <line
            x1={Math.max(5, scene_state.robot.gripper_width * 180)}
            y1="-8"
            x2={Math.max(5, scene_state.robot.gripper_width * 180)}
            y2="8"
            stroke="#E6ECF5"
            strokeWidth="2.5"
          />
          <circle r="3" fill="#22D3EE" />
          <text
            x="16"
            y="-12"
            fill="#22D3EE"
            fontSize="10"
            fontWeight="600"
            fontFamily="JetBrains Mono, monospace"
          >
            EE ({scene_state.robot.ee_xyz[0].toFixed(2)}, {scene_state.robot.ee_xyz[1].toFixed(2)},{" "}
            {scene_state.robot.ee_xyz[2].toFixed(2)})
          </text>
        </g>
      </g>
    </svg>
  );
}

export function ViewportCanvas({
  state,
  isLiveMode,
  isLocked,
  onSwitchCamera,
  onTogglePipWrist,
}: ViewportCanvasProps) {
  const hasFrame = Boolean(state.frame_b64 && state.frame_b64.trim().length > 0);
  const imgSrc = hasFrame
    ? state.frame_b64.startsWith("data:")
      ? state.frame_b64
      : `data:image/jpeg;base64,${state.frame_b64}`
    : "";

  const hasWristFrame = Boolean(
    state.wrist_frame_b64 && state.wrist_frame_b64.trim().length > 0,
  );
  const wristImgSrc = hasWristFrame
    ? state.wrist_frame_b64!.startsWith("data:")
      ? state.wrist_frame_b64!
      : `data:image/jpeg;base64,${state.wrist_frame_b64!}`
    : "";
  const showWristPip =
    isLiveMode &&
    state.pip_wrist &&
    hasWristFrame &&
    state.camera !== "robot0_eye_in_hand";

  return (
    <div className="relative overflow-hidden rounded-md border border-[#1E2633] bg-[#0B1017]">
      {/* 4:3 Aspect Container */}
      <div className="relative aspect-[4/3] w-full">
        {hasFrame ? (
          <img
            src={imgSrc}
            alt={`Live Panda robot camera feed from ${CAMERA_LABELS[state.camera]}`}
            width={640}
            height={480}
            className="h-full w-full object-cover"
          />
        ) : (
          <ProceduralSimCanvas state={state} />
        )}

        {/* Live Floating Wrist-Cam PiP Inset Overlay */}
        {showWristPip ? (
          <button
            type="button"
            disabled={isLocked}
            onClick={() => onSwitchCamera("robot0_eye_in_hand")}
            aria-label="Wrist camera picture-in-picture feed — click to switch main viewport to Wrist Cam"
            title="Click to enlarge Wrist Cam (Eye-in-Hand)"
            className="group absolute bottom-3 end-3 z-10 aspect-[4/3] w-[28%] max-w-[180px] overflow-hidden rounded border-[1.5px] border-[#22D3EE]/80 bg-[#0A0D12] p-0 shadow-[0_8px_24px_rgba(0,0,0,0.65)] transition-colors hover:border-[#67E8F9] disabled:cursor-default"
          >
            <img
              src={wristImgSrc}
              alt="Live eye-in-hand wrist camera feed"
              width={160}
              height={120}
              className="h-full w-full object-cover"
            />
            <span className="pointer-events-none absolute inset-x-0 top-0 flex items-center gap-1 bg-[#0A0D12]/80 px-1.5 py-0.5 text-start backdrop-blur-sm">
              <span
                className="animate-live-dot h-1.5 w-1.5 shrink-0 rounded-full bg-[#22D3EE]"
                aria-hidden="true"
              />
              <span className="font-mono-tech truncate text-[8px] font-semibold tracking-wider text-[#E6ECF5] sm:hidden">
                WRIST CAM
              </span>
              <span className="font-mono-tech hidden truncate text-[8.5px] font-semibold tracking-wider text-[#E6ECF5] sm:inline">
                WRIST CAM · EYE-IN-HAND
              </span>
            </span>
          </button>
        ) : null}

        {/* Unified non-overlapping Top HUD bar */}
        <div className="pointer-events-none absolute inset-x-2.5 top-2.5 flex flex-wrap items-center justify-between gap-1.5">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="font-mono-tech rounded border border-[#1E2633] bg-[#0A0D12]/90 px-2 py-0.5 text-[10px] font-medium text-[#E6ECF5] sm:text-[11px]">
              {isLiveMode && hasFrame ? "CAM LIVE" : "SIM REPLAY"} ·{" "}
              {CAMERA_LABELS[state.camera].toUpperCase()}
            </span>
            <span className="font-mono-tech rounded border border-[#1E2633] bg-[#0A0D12]/90 px-2 py-0.5 text-[10px] text-[#A3B1C6] sm:text-[11px]">
              T{state.trial} · S{state.scene_state.step}
            </span>
            {state.scene_state.robot.holding ? (
              <span className="font-mono-tech rounded border border-[#22D3EE]/50 bg-[#0A0D12]/90 px-2 py-0.5 text-[10px] text-[#22D3EE] sm:text-[11px]">
                HOLDING: {state.scene_state.robot.holding}
              </span>
            ) : null}
          </div>

          <div>
            {state.running ? (
              <span className="font-mono-tech inline-flex items-center gap-1.5 rounded border border-[#22D3EE]/50 bg-[#0A0D12]/90 px-2 py-0.5 text-[10px] font-medium text-[#22D3EE] sm:text-[11px]">
                <Loader2 className="h-3 w-3 animate-spin" aria-hidden="true" />
                EXECUTING…
              </span>
            ) : state.scene_state.goal.success ? (
              <span className="font-mono-tech inline-flex items-center gap-1 rounded border border-[#10B981]/50 bg-[#0A0D12]/90 px-2 py-0.5 text-[10px] font-semibold text-[#34D399] sm:text-[11px]">
                <CheckCircle2 className="h-3 w-3" aria-hidden="true" />
                GOAL REACHED
              </span>
            ) : (
              <span className="font-mono-tech inline-flex items-center gap-1 rounded border border-[#1E2633] bg-[#0A0D12]/90 px-2 py-0.5 text-[10px] text-[#A3B1C6] sm:text-[11px]">
                <Crosshair className="h-3 w-3 text-[#8090A8]" aria-hidden="true" />
                STANDBY
              </span>
            )}
          </div>
        </div>
      </div>

      {/* Camera Switcher Bar */}
      <div className="flex flex-wrap items-center justify-between gap-2 border-t border-[#1E2633] bg-[#111620] px-3 py-2">
        <div className="flex items-center gap-1.5 text-xs text-[#A3B1C6]">
          <Camera className="h-3.5 w-3.5 text-[#22D3EE]" aria-hidden="true" />
          <span className="font-medium">Camera Feed</span>
        </div>
        <div className="flex flex-wrap items-center gap-1" role="group" aria-label="Camera switcher">
          {ALL_CAMERAS.map((cam) => {
            const active = state.camera === cam;
            return (
              <button
                key={cam}
                type="button"
                disabled={isLocked && isLiveMode}
                aria-pressed={active}
                onClick={() => onSwitchCamera(cam)}
                className={`min-h-[36px] rounded border px-2.5 py-1 text-xs font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50 sm:min-h-[34px] ${
                  active
                    ? "border-[#22D3EE]/70 bg-[#161D2A] text-[#22D3EE]"
                    : "border-[#1E2633] bg-[#0A0D12] text-[#A3B1C6] hover:border-[#5A6D8A] hover:text-[#E6ECF5]"
                }`}
              >
                {CAMERA_LABELS[cam]}
              </button>
            );
          })}
          <button
            type="button"
            disabled={(isLocked && isLiveMode) || state.camera === "robot0_eye_in_hand"}
            aria-pressed={state.pip_wrist && state.camera !== "robot0_eye_in_hand"}
            title={
              state.camera === "robot0_eye_in_hand"
                ? "Wrist Cam is already active as main camera"
                : isLiveMode
                  ? "Toggle floating Eye-in-Hand wrist-cam PiP overlay"
                  : "Wrist PiP toggle (live MuJoCo stream only)"
            }
            onClick={() => onTogglePipWrist(!state.pip_wrist)}
            className={`inline-flex min-h-[36px] items-center gap-1 rounded border px-2.5 py-1 text-xs font-medium transition-colors disabled:cursor-not-allowed disabled:opacity-50 sm:min-h-[34px] ${
              state.pip_wrist && state.camera !== "robot0_eye_in_hand"
                ? "border-[#22D3EE]/70 bg-[#22D3EE]/12 text-[#22D3EE]"
                : "border-[#1E2633] bg-[#0A0D12] text-[#A3B1C6] hover:border-[#5A6D8A] hover:text-[#E6ECF5]"
            }`}
          >
            <PictureInPicture2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>Wrist PiP</span>
          </button>
        </div>
      </div>
    </div>
  );
}
