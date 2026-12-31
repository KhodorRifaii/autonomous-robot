import {
  Activity,
  AlertOctagon,
  Boxes,
  CheckCircle2,
  Cpu,
  Lock,
  ShieldAlert,
  ShieldCheck,
  Sparkles,
  XCircle,
} from "lucide-react";
import { formatSymbolicStep, type StateResponse, type StepRecord } from "../types/studio";

interface TelemetryDockProps {
  state: StateResponse;
}

function formatSkillSummary(skillCall: StepRecord["skill_call"]): string {
  if (typeof skillCall === "string") return skillCall;
  if (!skillCall || typeof skillCall !== "object") return "unknown_skill";
  const name =
    typeof skillCall.skill === "string"
      ? skillCall.skill
      : typeof skillCall.name === "string"
        ? skillCall.name
        : "skill_call";
  const target = typeof skillCall.target === "string" ? skillCall.target : "";
  const dest = typeof skillCall.destination === "string" ? ` → ${skillCall.destination}` : "";
  return target ? `${name}(${target}${dest})` : name;
}

export function TelemetryDock({ state }: TelemetryDockProps) {
  const { safety, scene_graph, steps, retrieved_patches } = state;
  const forceRatio = Math.min(100, Math.max(0, (safety.ee_force_norm / safety.max_force_n) * 100));
  const forceBarColor =
    forceRatio >= 80
      ? "bg-[#EF4444]"
      : forceRatio >= 55
        ? "bg-[#F59E0B]"
        : "bg-[#10B981]";
  const forceTextColor =
    forceRatio >= 80
      ? "text-[#F87171]"
      : forceRatio >= 55
        ? "text-[#FBBF24]"
        : "text-[#34D399]";

  const graphEntries = Object.entries(scene_graph.objects);

  return (
    <aside
      aria-labelledby="telemetry-dock-heading"
      className="flex min-w-0 flex-col gap-3"
    >
      <div className="flex flex-wrap items-center justify-between gap-2">
        <h2
          id="telemetry-dock-heading"
          className="text-sm font-semibold tracking-wide text-[#E6ECF5]"
        >
          Brain & Safety Telemetry Dock
        </h2>
        <span className="font-mono-tech text-xs text-[#8090A8]">
          sim_steps: {state.scene_state.sim_steps}
        </span>
      </div>

      {/* 1. SafetyGate Live Gauges */}
      <div className="rounded-md border border-[#1E2633] bg-[#111620] p-3">
        <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <ShieldCheck className="h-4 w-4 text-[#34D399]" aria-hidden="true" />
            <h3 className="text-xs font-semibold tracking-wide text-[#E6ECF5]">
              SafetyGate Telemetry
            </h3>
          </div>
          <span className="font-mono-tech inline-flex items-center gap-1 rounded border border-[#10B981]/40 bg-[#10B981]/10 px-2 py-0.5 text-[11px] font-medium text-[#34D399]">
            <Lock className="h-3 w-3" aria-hidden="true" />
            Zero Raw Torque Locked
          </span>
        </div>

        {/* EE Force Gauge */}
        <div className="mb-3">
          <div className="mb-1 flex items-center justify-between text-xs">
            <span className="text-[#A3B1C6]">End-Effector Force Norm</span>
            <span className={`font-mono-tech font-semibold ${forceTextColor}`}>
              {safety.ee_force_norm.toFixed(1)} N / {safety.max_force_n.toFixed(1)} N
            </span>
          </div>
          <div
            role="meter"
            aria-label="End-effector force in Newtons"
            aria-valuemin={0}
            aria-valuemax={safety.max_force_n}
            aria-valuenow={Number(safety.ee_force_norm.toFixed(1))}
            className="h-2 w-full overflow-hidden rounded-full bg-[#0A0D12]"
          >
            <div
              className={`h-full transition-[width] duration-200 ${forceBarColor}`}
              style={{ width: `${forceRatio}%` }}
            />
          </div>
        </div>

        {/* 3 Precision Readout Tiles */}
        <div className="grid grid-cols-3 gap-2">
          <div className="min-w-0 rounded border border-[#1E2633] bg-[#0A0D12] p-2">
            <div className="text-[10px] font-medium uppercase tracking-wider text-[#8090A8]">
              Gripper
            </div>
            <div className="font-mono-tech mt-0.5 text-sm font-semibold text-[#E6ECF5]">
              {(safety.gripper_width * 1000).toFixed(1)} mm
            </div>
          </div>

          <div className="min-w-0 rounded border border-[#1E2633] bg-[#0A0D12] p-2">
            <div className="text-[10px] font-medium uppercase tracking-wider text-[#8090A8]">
              Violations
            </div>
            <div
              className={`font-mono-tech mt-0.5 text-sm font-semibold ${
                safety.violations_total === 0 ? "text-[#34D399]" : "text-[#F87171]"
              }`}
            >
              {safety.violations_total}
            </div>
          </div>

          <div className="min-w-0 rounded border border-[#1E2633] bg-[#0A0D12] p-2">
            <div className="text-[10px] font-medium uppercase tracking-wider text-[#8090A8]">
              Holding
            </div>
            <div className="font-mono-tech mt-0.5 truncate text-xs font-semibold text-[#22D3EE]">
              {safety.holding ?? "empty"}
            </div>
          </div>
        </div>

        {/* EE XYZ Coordinates */}
        <div className="mt-2 flex flex-wrap items-center justify-between gap-2 rounded border border-[#1E2633] bg-[#0A0D12] px-2.5 py-1.5 text-xs">
          <span className="text-[#8090A8]">EE Pose (x, y, z)</span>
          <span className="font-mono-tech text-[#E6ECF5]" translate="no">
            ({safety.ee_xyz[0].toFixed(3)}, {safety.ee_xyz[1].toFixed(3)},{" "}
            {safety.ee_xyz[2].toFixed(3)}) m
          </span>
        </div>
      </div>

      {/* 2. Live Scene Graph */}
      <div className="rounded-md border border-[#1E2633] bg-[#111620] p-3">
        <div className="mb-2 flex items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <Boxes className="h-4 w-4 text-[#22D3EE]" aria-hidden="true" />
            <h3 className="text-xs font-semibold tracking-wide text-[#E6ECF5]">
              Live Scene Graph
            </h3>
          </div>
          <span className="font-mono-tech text-[11px] text-[#8090A8]">
            {graphEntries.length} nodes · step {scene_graph.step}
          </span>
        </div>

        <div className="grid grid-cols-1 gap-1.5 sm:grid-cols-2">
          {graphEntries.map(([name, node]) => (
            <div
              key={name}
              className="min-w-0 rounded border border-[#1E2633] bg-[#0A0D12] px-2.5 py-2"
            >
              <div className="flex items-center justify-between gap-2">
                <span className="font-mono-tech truncate text-xs font-semibold text-[#E6ECF5]">
                  {name}
                </span>
                <span className="font-mono-tech shrink-0 text-[10px] text-[#8090A8]">
                  ({node.pos_xyz[0].toFixed(2)}, {node.pos_xyz[1].toFixed(2)},{" "}
                  {node.pos_xyz[2].toFixed(2)})
                </span>
              </div>
              <div className="mt-1.5 flex flex-wrap gap-1">
                {node.relations.length > 0 ? (
                  node.relations.map((rel, relIdx) => {
                    const isWarning =
                      rel.startsWith("blocked_top_by(") ||
                      rel.startsWith("blocking") ||
                      rel.startsWith("occluded");
                    const isGood =
                      rel.startsWith("in(") ||
                      rel.startsWith("holding(") ||
                      rel.startsWith("inside") ||
                      rel === "in_gripper";
                    return (
                      <span
                        key={`${relIdx}-${rel}`}
                        className={`font-mono-tech rounded px-1.5 py-0.5 text-[10px] ${
                          isWarning
                            ? "border border-[#F59E0B]/40 bg-[#F59E0B]/12 text-[#FBBF24]"
                            : isGood
                              ? "border border-[#10B981]/40 bg-[#10B981]/12 text-[#34D399]"
                              : "border border-[#1E2633] bg-[#161D2A] text-[#A3B1C6]"
                        }`}
                      >
                        {rel}
                      </span>
                    );
                  })
                ) : (
                  <span className="font-mono-tech text-[10px] text-[#8090A8]">
                    stationary
                  </span>
                )}
              </div>
            </div>
          ))}
        </div>
      </div>

      {/* 3. Chronological REFLECT Execution Timeline */}
      <div className="rounded-md border border-[#1E2633] bg-[#111620] p-3">
        <div className="mb-2 flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-1.5">
            <Activity className="h-4 w-4 text-[#22D3EE]" aria-hidden="true" />
            <h3 className="text-xs font-semibold tracking-wide text-[#E6ECF5]">
              REFLECT Execution Timeline
            </h3>
          </div>
          {retrieved_patches.length > 0 ? (
            <span className="font-mono-tech inline-flex items-center gap-1 rounded border border-[#22D3EE]/40 bg-[#22D3EE]/10 px-2 py-0.5 text-[10px] font-medium text-[#22D3EE]">
              <Sparkles className="h-3 w-3" aria-hidden="true" />
              Retrieved {retrieved_patches.length} patch
              {retrieved_patches.length > 1 ? "es" : ""}
            </span>
          ) : null}
        </div>

        {steps.length === 0 ? (
          <div className="rounded border border-dashed border-[#1E2633] bg-[#0A0D12] px-3 py-5 text-center">
            <p className="text-xs font-medium text-[#A3B1C6]">
              No skill steps executed in this episode yet.
            </p>
            <p className="mt-1 text-[11px] text-[#8090A8]">
              Submit a natural-language command or preset chip to stream System-2 planning and
              REFLECT diagnosis steps.
            </p>
          </div>
        ) : (
          <ol className="flex flex-col gap-2">
            {steps.map((step, stepIdx) => (
              <li
                key={`${step.step_index}-${step.verifier_signal}-${stepIdx}`}
                className="rounded border border-[#1E2633] bg-[#0A0D12] p-2.5"
              >
                <div className="flex flex-wrap items-center justify-between gap-2">
                  <div className="flex min-w-0 items-center gap-1.5">
                    {step.ok ? (
                      <CheckCircle2
                        className="h-3.5 w-3.5 shrink-0 text-[#34D399]"
                        aria-hidden="true"
                      />
                    ) : (
                      <XCircle
                        className="h-3.5 w-3.5 shrink-0 text-[#F87171]"
                        aria-hidden="true"
                      />
                    )}
                    <span className="font-mono-tech text-xs font-semibold text-[#E6ECF5]">
                      #{step.step_index} {formatSkillSummary(step.skill_call)}
                    </span>
                  </div>

                  <div className="flex flex-wrap items-center gap-1.5">
                    {step.residual_applied ? (
                      <span className="font-mono-tech inline-flex items-center gap-1 rounded border border-[#CC79A7]/50 bg-[#CC79A7]/15 px-1.5 py-0.5 text-[10px] text-[#E8A8CB]">
                        <Cpu className="h-2.5 w-2.5" aria-hidden="true" />
                        Residual RL
                      </span>
                    ) : null}
                    <span
                      className={`font-mono-tech rounded px-1.5 py-0.5 text-[10px] font-medium ${
                        step.ok
                          ? "bg-[#10B981]/12 text-[#34D399]"
                          : "bg-[#EF4444]/15 text-[#F87171]"
                      }`}
                    >
                      {step.verifier_signal}
                    </span>
                    <span className="font-mono-tech text-[10px] text-[#8090A8]">
                      {Math.round(step.duration_ms)} ms
                    </span>
                  </div>
                </div>

                {/* Inline SafetyGate Rejection / Abort Detail */}
                {step.safety_error ? (
                  <div className="mt-2 rounded border border-[#EF4444]/45 bg-[#EF4444]/10 p-2">
                    <div className="flex flex-wrap items-center gap-1.5 text-[11px]">
                      <ShieldAlert
                        className="h-3.5 w-3.5 shrink-0 text-[#F87171]"
                        aria-hidden="true"
                      />
                      <span className="font-mono-tech font-semibold text-[#F87171]">
                        {typeof step.safety_error === "string"
                          ? "SAFETY_ERROR"
                          : step.safety_error.code}
                      </span>
                      {typeof step.safety_error === "object" && step.safety_error.field ? (
                        <span className="font-mono-tech rounded border border-[#EF4444]/30 bg-[#0A0D12] px-1.5 py-0.5 text-[10px] text-[#FCA5A5]">
                          {step.safety_error.field}
                        </span>
                      ) : null}
                    </div>
                    <p className="mt-1 break-words text-xs leading-relaxed text-[#FECACA]">
                      {typeof step.safety_error === "string"
                        ? step.safety_error
                        : step.safety_error.message}
                    </p>
                  </div>
                ) : null}

                {/* Inline FailureDiagnostician Root-Cause Block */}
                {step.diagnosis ? (
                  <div className="mt-2 rounded border border-[#F59E0B]/40 bg-[#F59E0B]/8 p-2">
                    <div className="flex flex-wrap items-center justify-between gap-1 text-[11px]">
                      <span className="inline-flex items-center gap-1 font-semibold text-[#FBBF24]">
                        <AlertOctagon className="h-3.5 w-3.5" aria-hidden="true" />
                        FailureDiagnostician · {step.diagnosis.failure_stage}
                      </span>
                      <span className="font-mono-tech text-[10px] text-[#E6ECF5]">
                        {step.diagnosis.patch_id}
                      </span>
                    </div>
                    <p className="mt-1 text-xs leading-relaxed text-[#E6ECF5]">
                      {step.diagnosis.root_cause}
                    </p>
                    {Array.isArray(step.diagnosis.symbolic_prefix) &&
                    step.diagnosis.symbolic_prefix.length > 0 ? (
                      <div className="mt-1.5 flex flex-wrap gap-1">
                        {step.diagnosis.symbolic_prefix.map((cmd, cmdIdx) => {
                          const label = formatSymbolicStep(cmd);
                          return (
                            <span
                              key={`${cmdIdx}-${label}`}
                              className="font-mono-tech max-w-full break-all rounded border border-[#22D3EE]/35 bg-[#0A0D12] px-1.5 py-0.5 text-[10px] text-[#22D3EE]"
                            >
                              + {label}
                            </span>
                          );
                        })}
                      </div>
                    ) : null}
                  </div>
                ) : null}
              </li>
            ))}
          </ol>
        )}
      </div>
    </aside>
  );
}
