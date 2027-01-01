import { useState, type FormEvent } from "react";
import {
  AlertTriangle,
  Droplets,
  Loader2,
  MoveHorizontal,
  Play,
  RotateCcw,
  ShieldAlert,
  Trash2,
} from "lucide-react";
import { COMMAND_PRESETS } from "../data/demoSimulation";
import {
  ALL_ARMS,
  ALL_DESTINATIONS,
  ALL_SCENARIOS,
  ALL_TARGETS,
  ARM_META,
  SCENARIO_LABELS,
  type ArmId,
  type CameraName,
  type DestinationName,
  type PerturbKind,
  type ScenarioName,
  type StateResponse,
  type TargetObjectName,
} from "../types/studio";
import { BrainXRayLive } from "./BrainXRayBar";
import { ViewportCanvas } from "./ViewportCanvas";

const MISSION_PRESETS: ReadonlyArray<{
  label: string;
  instruction: string;
  target: TargetObjectName;
  destination: DestinationName;
  scenario?: ScenarioName;
}> = [
  {
    label: "Build 3-Cube Tower",
    instruction: "Build a 3-cube tower: clear obstacle, stack blue on red and green on blue",
    scenario: "multi_object_clutter",
    target: "red_cube",
    destination: "bin",
  },
  {
    label: "Sort All Cubes",
    instruction: "Sort all cubes into bin and sort_zone",
    scenario: "multi_object_clutter",
    target: "red_cube",
    destination: "bin",
  },
  ...COMMAND_PRESETS,
];

interface MissionStageProps {
  state: StateResponse;
  isLiveMode: boolean;
  isLocked: boolean;
  onSwitchCamera: (camera: CameraName) => void;
  onTogglePipWrist: (enabled: boolean) => void;
  onSubmitCommand: (instruction: string) => void;
  onResetScene: (overrides?: {
    scenario?: ScenarioName;
    arm?: ArmId;
    target_object?: TargetObjectName;
    destination?: DestinationName;
  }) => void;
  onPerturb: (kind: PerturbKind) => void;
  onResetMemory: () => void;
}

export function MissionStage({
  state,
  isLiveMode,
  isLocked,
  onSwitchCamera,
  onTogglePipWrist,
  onSubmitCommand,
  onResetScene,
  onPerturb,
  onResetMemory,
}: MissionStageProps) {
  const [instruction, setInstruction] = useState<string>(
    "Pick up the red cube and place it in the bin",
  );
  const [confirmClearMem, setConfirmClearMem] = useState<boolean>(false);

  const handleSubmit = (e: FormEvent) => {
    e.preventDefault();
    if (!instruction.trim() || isLocked) return;
    onSubmitCommand(instruction);
  };

  return (
    <section aria-labelledby="mission-stage-heading" className="flex min-w-0 flex-col gap-3">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2
          id="mission-stage-heading"
          className="text-sm font-semibold tracking-wide text-[#E6ECF5]"
        >
          Live Mission Stage
        </h2>
        <span className="font-mono-tech text-xs text-[#8090A8]">
          {ARM_META[state.arm].shortLabel} · {ARM_META[state.arm].code}
        </span>
      </div>

      {/* 4:3 Camera Viewport */}
      <ViewportCanvas
        state={state}
        isLiveMode={isLiveMode}
        isLocked={isLocked}
        onSwitchCamera={onSwitchCamera}
        onTogglePipWrist={onTogglePipWrist}
      />

      {/* Animated Brain X-Ray Closed-Loop Pipeline Strip */}
      <BrainXRayLive state={state} isLiveMode={isLiveMode} />

      {/* Natural-Language Command Bar + Presets */}
      <div className="rounded-md border border-[#1E2633] bg-[#111620] p-3">
        <form onSubmit={handleSubmit} className="flex flex-col gap-2.5">
          <div className="flex items-center justify-between gap-2">
            <label
              htmlFor="mission-command-input"
              className="text-xs font-medium text-[#E6ECF5]"
            >
              Natural-Language Mission Command
            </label>
            <span className="font-mono-tech text-[11px] text-[#8090A8]">
              POST /api/command
            </span>
          </div>

          <div className="flex flex-col gap-2 sm:flex-row">
            <input
              id="mission-command-input"
              name="instruction"
              type="text"
              dir="auto"
              autoComplete="off"
              value={instruction}
              onChange={(e) => setInstruction(e.target.value)}
              disabled={isLocked}
              placeholder="Pick up the red cube and place it in the bin…"
              className="min-h-[44px] min-w-0 flex-1 rounded border border-[#5A6D8A] bg-[#0A0D12] px-3 py-2 text-sm text-[#E6ECF5] placeholder:text-[#8090A8] disabled:cursor-not-allowed disabled:opacity-60"
            />
            <button
              type="submit"
              disabled={isLocked || !instruction.trim()}
              className="inline-flex min-h-[44px] shrink-0 items-center justify-center gap-2 rounded border border-[#10B981]/60 bg-[#10B981]/15 px-4 py-2 text-sm font-semibold text-[#34D399] transition-colors hover:bg-[#10B981]/25 disabled:cursor-not-allowed disabled:opacity-50"
            >
              {isLocked ? (
                <>
                  <Loader2 className="h-4 w-4 animate-spin" aria-hidden="true" />
                  Running…
                </>
              ) : (
                <>
                  <Play className="h-4 w-4" aria-hidden="true" />
                  Execute Plan
                </>
              )}
            </button>
          </div>

          {/* 1-Click Preset Chips */}
          <div className="flex flex-wrap items-center gap-1.5" aria-label="Command presets">
            <span className="text-[11px] font-medium text-[#8090A8]">Presets:</span>
            {MISSION_PRESETS.map((preset) => (
              <button
                key={preset.label}
                type="button"
                disabled={isLocked}
                onClick={() => {
                  setInstruction(preset.instruction);
                  const presetScenario = preset.scenario;
                  if (
                    (presetScenario && presetScenario !== state.scenario) ||
                    preset.target !== state.target_object ||
                    preset.destination !== state.destination
                  ) {
                    onResetScene({
                      ...(presetScenario ? { scenario: presetScenario } : {}),
                      target_object: preset.target,
                      destination: preset.destination,
                    });
                  }
                }}
                className="min-h-[32px] rounded border border-[#1E2633] bg-[#0A0D12] px-2.5 py-1 text-xs text-[#A3B1C6] transition-colors hover:border-[#22D3EE]/50 hover:text-[#E6ECF5] disabled:cursor-not-allowed disabled:opacity-50"
              >
                {preset.label}
              </button>
            ))}
          </div>
        </form>
      </div>

      {/* Mission Configuration Matrix */}
      <div className="rounded-md border border-[#1E2633] bg-[#111620] p-3">
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
          <h3 className="text-xs font-semibold tracking-wide text-[#E6ECF5]">
            Episode Configuration
          </h3>
          <button
            type="button"
            disabled={isLocked}
            onClick={() => onResetScene()}
            className="inline-flex min-h-[36px] items-center gap-1.5 rounded border border-[#5A6D8A] bg-[#161D2A] px-3 py-1.5 text-xs font-medium text-[#E6ECF5] transition-colors hover:border-[#22D3EE]/60 hover:text-[#22D3EE] disabled:cursor-not-allowed disabled:opacity-50"
          >
            <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            Reset Scene
          </button>
        </div>

        <div className="grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
          <div className="flex min-w-0 flex-col gap-1">
            <label htmlFor="select-arm" className="text-[11px] font-medium text-[#A3B1C6]">
              Control Arm
            </label>
            <select
              id="select-arm"
              name="arm"
              disabled={isLocked}
              value={state.arm}
              onChange={(e) => onResetScene({ arm: e.target.value as ArmId })}
              className="min-h-[40px] w-full rounded border border-[#5A6D8A] bg-[#0A0D12] px-2.5 py-1.5 text-xs text-[#E6ECF5] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {ALL_ARMS.map((armId) => (
                <option key={armId} value={armId}>
                  {ARM_META[armId].shortLabel}: {ARM_META[armId].code}
                </option>
              ))}
            </select>
          </div>

          <div className="flex min-w-0 flex-col gap-1">
            <label htmlFor="select-scenario" className="text-[11px] font-medium text-[#A3B1C6]">
              Scenario
            </label>
            <select
              id="select-scenario"
              name="scenario"
              disabled={isLocked}
              value={state.scenario}
              onChange={(e) => {
                const nextScenario = e.target.value as ScenarioName;
                onResetScene(
                  nextScenario !== "multi_object_clutter"
                    ? { scenario: nextScenario, target_object: "red_cube", destination: "bin" }
                    : { scenario: nextScenario },
                );
              }}
              className="min-h-[40px] w-full rounded border border-[#5A6D8A] bg-[#0A0D12] px-2.5 py-1.5 text-xs text-[#E6ECF5] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {ALL_SCENARIOS.map((sc) => (
                <option key={sc} value={sc}>
                  {SCENARIO_LABELS[sc]}
                </option>
              ))}
            </select>
          </div>

          <div className="flex min-w-0 flex-col gap-1">
            <label htmlFor="select-target" className="text-[11px] font-medium text-[#A3B1C6]">
              Target Object
            </label>
            <select
              id="select-target"
              name="target_object"
              disabled={isLocked}
              value={state.target_object}
              onChange={(e) =>
                onResetScene({ target_object: e.target.value as TargetObjectName })
              }
              className="min-h-[40px] w-full rounded border border-[#5A6D8A] bg-[#0A0D12] px-2.5 py-1.5 text-xs text-[#E6ECF5] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {ALL_TARGETS.map((t) => (
                <option key={t} value={t}>
                  {t}
                </option>
              ))}
            </select>
          </div>

          <div className="flex min-w-0 flex-col gap-1">
            <label htmlFor="select-destination" className="text-[11px] font-medium text-[#A3B1C6]">
              Destination
            </label>
            <select
              id="select-destination"
              name="destination"
              disabled={isLocked}
              value={state.destination}
              onChange={(e) =>
                onResetScene({ destination: e.target.value as DestinationName })
              }
              className="min-h-[40px] w-full rounded border border-[#5A6D8A] bg-[#0A0D12] px-2.5 py-1.5 text-xs text-[#E6ECF5] disabled:cursor-not-allowed disabled:opacity-50"
            >
              {ALL_DESTINATIONS.map((d) => (
                <option key={d} value={d}>
                  {d}
                </option>
              ))}
              {state.destination !== "bin" && state.destination !== "sort_zone" ? (
                <option value={state.destination} disabled>
                  Stacked on {state.destination}
                </option>
              ) : null}
            </select>
          </div>
        </div>
      </div>

      {/* Live Perturbation Injection Controls */}
      <div className="rounded-md border border-[#1E2633] bg-[#111620] p-3">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <AlertTriangle className="h-3.5 w-3.5 text-[#FBBF24]" aria-hidden="true" />
            <h3 className="text-xs font-semibold tracking-wide text-[#E6ECF5]">
              Live Perturbation Controls
            </h3>
          </div>
          <span className="font-mono-tech text-[11px] text-[#8090A8]">
            {isLocked ? "Locked during execution (409 guard)" : "Inject disturbance"}
          </span>
        </div>

        <div className="grid grid-cols-2 gap-2 sm:grid-cols-4">
          <button
            type="button"
            disabled={isLocked}
            onClick={() => onPerturb("nudge")}
            className="inline-flex min-h-[40px] items-center justify-center gap-1.5 rounded border border-[#F59E0B]/45 bg-[#F59E0B]/10 px-2.5 py-2 text-xs font-medium text-[#FBBF24] transition-colors hover:bg-[#F59E0B]/20 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <MoveHorizontal className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>Mid-Reach Nudge</span>
          </button>

          <button
            type="button"
            disabled={isLocked}
            onClick={() => onPerturb("slip")}
            className="inline-flex min-h-[40px] items-center justify-center gap-1.5 rounded border border-[#EF4444]/45 bg-[#EF4444]/10 px-2.5 py-2 text-xs font-medium text-[#F87171] transition-colors hover:bg-[#EF4444]/20 disabled:cursor-not-allowed disabled:opacity-50"
          >
            <Droplets className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>Trigger Slip</span>
          </button>

          <button
            type="button"
            disabled={isLocked}
            onClick={() => onPerturb("reset_friction")}
            className="inline-flex min-h-[40px] items-center justify-center gap-1.5 rounded border border-[#5A6D8A] bg-[#0A0D12] px-2.5 py-2 text-xs font-medium text-[#E6ECF5] transition-colors hover:border-[#22D3EE]/50 hover:text-[#22D3EE] disabled:cursor-not-allowed disabled:opacity-50"
          >
            <ShieldAlert className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
            <span>Reset Friction</span>
          </button>

          {confirmClearMem ? (
            <div className="flex items-center gap-1">
              <button
                type="button"
                disabled={isLocked}
                onClick={() => {
                  setConfirmClearMem(false);
                  onResetMemory();
                }}
                className="min-h-[40px] flex-1 rounded border border-[#EF4444]/70 bg-[#EF4444]/20 px-2 py-1 text-xs font-semibold text-[#F87171] transition-colors hover:bg-[#EF4444]/30"
              >
                Confirm
              </button>
              <button
                type="button"
                onClick={() => setConfirmClearMem(false)}
                className="min-h-[40px] rounded border border-[#5A6D8A] bg-[#0A0D12] px-2 py-1 text-xs text-[#A3B1C6] hover:text-[#E6ECF5]"
              >
                Cancel
              </button>
            </div>
          ) : (
            <button
              type="button"
              disabled={isLocked}
              onClick={() => setConfirmClearMem(true)}
              className="inline-flex min-h-[40px] items-center justify-center gap-1.5 rounded border border-[#5A6D8A] bg-[#0A0D12] px-2.5 py-2 text-xs font-medium text-[#A3B1C6] transition-colors hover:border-[#EF4444]/50 hover:text-[#F87171] disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Trash2 className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span>Reset Memory</span>
            </button>
          )}
        </div>
      </div>
    </section>
  );
}
