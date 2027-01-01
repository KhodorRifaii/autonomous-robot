import {
  AlertTriangle,
  CheckCircle2,
  ChevronRight,
  Cpu,
  Database,
  Play,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import type {
  ReplayPhase,
  ReplaySyncSnapshot,
  StateResponse,
} from "../types/studio";

export type XRayNodeId =
  | "plan"
  | "execute"
  | "fault"
  | "reflect"
  | "memory"
  | "safety"
  | "verified";

type NodeVisualState = "idle" | "active" | "completed" | "warning" | "skipped";

interface XRayNodeView {
  id: XRayNodeId;
  label: string;
  sublabel: string;
  visual: NodeVisualState;
  accent: "cyan" | "emerald" | "amber" | "crimson";
}

interface XRayReadout {
  stageLabel: string;
  skillCall: string | null;
  diagnosis: string | null;
  timestampLabel: string;
  isViolation: boolean;
  isMemoryHit: boolean;
  isVerified: boolean;
}

const NODE_ICONS: Record<XRayNodeId, typeof Cpu> = {
  plan: Cpu,
  execute: Play,
  fault: AlertTriangle,
  reflect: Sparkles,
  memory: Database,
  safety: ShieldCheck,
  verified: CheckCircle2,
};

function phaseToNodeId(phase: ReplayPhase): XRayNodeId {
  switch (phase) {
    case "PLAN":
      return "plan";
    case "EXECUTE":
      return "execute";
    case "FAIL":
    case "PERTURB":
      return "fault";
    case "REFLECT":
      return "reflect";
    case "MEMORY_HIT":
      return "memory";
    case "SAFETY_OK":
      return "safety";
    case "VERIFIED":
      return "verified";
  }
}

function buildReplayXRay(snapshot: ReplaySyncSnapshot): {
  nodes: XRayNodeView[];
  readout: XRayReadout;
} {
  const { activeEvent, seenEvents, latestDiagnosisEvent, hasMemoryHit, hasPerturbOrFail, hasReflect } =
    snapshot;
  const activeNode = phaseToNodeId(activeEvent.phase);
  const visitedPhases = new Set(seenEvents.map((e) => e.phase));
  const hasSafetyOk = visitedPhases.has("SAFETY_OK");
  const isVerified = activeEvent.phase === "VERIFIED" || visitedPhases.has("VERIFIED");
  const isViolated = activeEvent.violations_total > 0;
  const showFaultAsFail = seenEvents.some((e) => e.phase === "FAIL");
  const showFaultAsPerturb = seenEvents.some((e) => e.phase === "PERTURB");
  let lastFaultSignal: string | null = null;
  for (let i = seenEvents.length - 1; i >= 0; i -= 1) {
    const ev = seenEvents[i];
    if ((ev.phase === "FAIL" || ev.phase === "PERTURB") && ev.verifier_signal !== "ok") {
      lastFaultSignal = ev.verifier_signal;
      break;
    }
  }

  const getVisual = (
    id: XRayNodeId,
    visited: boolean,
    isWarning = false,
  ): NodeVisualState => {
    if (activeNode === id) return isWarning ? "warning" : "active";
    if (visited) return isWarning ? "warning" : "completed";
    if (isVerified && !visited) return "skipped";
    return "idle";
  };

  const nodes: XRayNodeView[] = [
    {
      id: "plan",
      label: "PLAN",
      sublabel: "System-2 VLM",
      visual: getVisual("plan", visitedPhases.has("PLAN")),
      accent: "cyan",
    },
    {
      id: "execute",
      label: "EXECUTE",
      sublabel: "Skill Primitive",
      visual: getVisual("execute", visitedPhases.has("EXECUTE")),
      accent: "cyan",
    },
    {
      id: "fault",
      label: showFaultAsPerturb ? "SHOVE" : "FAIL / SHOVE",
      sublabel: showFaultAsFail
        ? lastFaultSignal ?? "Fault Detected"
        : showFaultAsPerturb
          ? lastFaultSignal ?? "Mid-Reach Nudge"
          : isVerified
            ? "Clean Pass"
            : "Verifier Watch",
      visual: getVisual("fault", hasPerturbOrFail, hasPerturbOrFail),
      accent: showFaultAsFail && !showFaultAsPerturb ? "crimson" : "amber",
    },
    {
      id: "reflect",
      label: "REFLECT",
      sublabel: hasReflect ? "Root-Cause Patch" : isVerified ? "Not Needed" : "Diagnostician",
      visual: getVisual("reflect", hasReflect, activeNode === "reflect"),
      accent: "amber",
    },
    {
      id: "memory",
      label: "MEMORY HIT",
      sublabel: hasMemoryHit ? "Patch Reused" : isVerified ? "Cold Solve" : "sqlite-vec",
      visual: getVisual("memory", hasMemoryHit),
      accent: "cyan",
    },
    {
      id: "safety",
      label: "SAFETY GATE",
      sublabel: isViolated
        ? `${activeEvent.violations_total} Violation${activeEvent.violations_total === 1 ? "" : "s"}`
        : `${activeEvent.safety_force_n.toFixed(1)} N · 0 Viol.`,
      visual: isViolated
        ? "warning"
        : activeNode === "safety"
          ? "active"
          : hasSafetyOk || isVerified
            ? "completed"
            : "idle",
      accent: isViolated ? "crimson" : "emerald",
    },
    {
      id: "verified",
      label: "VERIFIED",
      sublabel: isVerified ? "Goal Confirmed" : "Pending",
      visual: activeNode === "verified" ? "active" : isVerified ? "completed" : "idle",
      accent: "emerald",
    },
  ];

  const diagnosisText =
    activeEvent.reflect_diagnosis ??
    (latestDiagnosisEvent &&
    (activeEvent.phase === "EXECUTE" ||
      activeEvent.phase === "SAFETY_OK" ||
      activeEvent.phase === "MEMORY_HIT" ||
      activeEvent.phase === "REFLECT")
      ? latestDiagnosisEvent.reflect_diagnosis
      : null);

  return {
    nodes,
    readout: {
      stageLabel: activeEvent.stage_label,
      skillCall: activeEvent.skill_call,
      diagnosis: diagnosisText,
      timestampLabel: `t = ${snapshot.currentTime.toFixed(2)}s / ${snapshot.bundle.duration_s.toFixed(2)}s`,
      isViolation: isViolated,
      isMemoryHit: activeEvent.memory_hit || activeEvent.phase === "MEMORY_HIT",
      isVerified,
    },
  };
}

function buildLiveXRay(state: StateResponse): {
  nodes: XRayNodeView[];
  readout: XRayReadout;
} {
  const { steps, last_diagnosis, retrieved_patches, safety, running, scene_state } = state;
  const lastStep = steps.length > 0 ? steps[steps.length - 1] : null;
  const hasFailure = steps.some((s) => !s.ok);
  const hasDiagnosis = Boolean(last_diagnosis || steps.some((s) => s.diagnosis !== null));
  const hasMemoryHit = retrieved_patches.length > 0;
  const isVerified = scene_state.goal.success;
  const isViolated = safety.violations_total > 0;

  let activeNode: XRayNodeId = "plan";
  if (isVerified) {
    activeNode = "verified";
  } else if (running) {
    activeNode = "execute";
  } else if (lastStep && !lastStep.ok) {
    activeNode = lastStep.diagnosis ? "reflect" : "fault";
  } else if (hasMemoryHit && steps.length === 0) {
    activeNode = "memory";
  } else if (lastStep?.ok) {
    activeNode = "safety";
  }

  const getVisual = (id: XRayNodeId, visited: boolean, warn = false): NodeVisualState => {
    if (activeNode === id) return warn ? "warning" : "active";
    if (visited) return warn ? "warning" : "completed";
    if (isVerified && !visited) return "skipped";
    return "idle";
  };

  const skillLabel = (() => {
    if (!lastStep) return null;
    if (typeof lastStep.skill_call === "string") return lastStep.skill_call;
    const sc = lastStep.skill_call;
    if (!sc || typeof sc !== "object") return null;
    const name = typeof sc.skill === "string" ? sc.skill : "skill_call";
    const target = typeof sc.target === "string" ? sc.target : "";
    const destVal = typeof sc.destination === "string" ? sc.destination : "";
    const args = target ? (destVal ? `${target} → ${destVal}` : target) : destVal;
    return args ? `${name}(${args})` : name;
  })();

  const nodes: XRayNodeView[] = [
    {
      id: "plan",
      label: "PLAN",
      sublabel: state.provider === "mock" ? "Offline Mock" : state.provider.toUpperCase(),
      visual: getVisual("plan", steps.length > 0 || running),
      accent: "cyan",
    },
    {
      id: "execute",
      label: "EXECUTE",
      sublabel: steps.length > 0 ? `${steps.length} step${steps.length === 1 ? "" : "s"}` : "Ready",
      visual: getVisual("execute", steps.length > 0),
      accent: "cyan",
    },
    {
      id: "fault",
      label: "FAIL / SHOVE",
      sublabel: hasFailure ? "Fault Caught" : "Clear",
      visual: getVisual("fault", hasFailure, hasFailure),
      accent: hasFailure ? "crimson" : "amber",
    },
    {
      id: "reflect",
      label: "REFLECT",
      sublabel: hasDiagnosis ? "Patch Drafted" : "Diagnostician",
      visual: getVisual("reflect", hasDiagnosis, activeNode === "reflect"),
      accent: "amber",
    },
    {
      id: "memory",
      label: "MEMORY HIT",
      sublabel: hasMemoryHit ? `${retrieved_patches.length} patch${retrieved_patches.length === 1 ? "" : "es"}` : "sqlite-vec",
      visual: getVisual("memory", hasMemoryHit),
      accent: "cyan",
    },
    {
      id: "safety",
      label: "SAFETY GATE",
      sublabel: isViolated
        ? `${safety.violations_total} Viol.`
        : `${safety.ee_force_norm.toFixed(1)} N · 0 Viol.`,
      visual: isViolated ? "warning" : steps.length > 0 || isVerified ? "completed" : "idle",
      accent: isViolated ? "crimson" : "emerald",
    },
    {
      id: "verified",
      label: "VERIFIED",
      sublabel: isVerified ? "Goal Confirmed" : running ? "Running…" : "Standby",
      visual: isVerified ? "active" : "idle",
      accent: "emerald",
    },
  ];

  return {
    nodes,
    readout: {
      stageLabel: isVerified
        ? "Episode Verified · Goal Reached"
        : running
          ? "Executing Closed-Loop Plan…"
          : lastStep
            ? `Step #${lastStep.step_index} · ${lastStep.verifier_signal}`
            : `Trial ${state.trial} · Ready for Command`,
      skillCall: skillLabel,
      diagnosis: last_diagnosis ? last_diagnosis.root_cause : null,
      timestampLabel: `sim_steps ${scene_state.sim_steps}`,
      isViolation: isViolated,
      isMemoryHit: hasMemoryHit,
      isVerified,
    },
  };
}

function getNodeClasses(visual: NodeVisualState, accent: XRayNodeView["accent"]): string {
  if (visual === "active" || visual === "warning") {
    if (accent === "crimson") {
      return "border-[#EF4444]/80 bg-[#EF4444]/14 text-[#FCA5A5]";
    }
    if (accent === "amber") {
      return "border-[#F59E0B]/80 bg-[#F59E0B]/14 text-[#FCD34D]";
    }
    if (accent === "emerald") {
      return "border-[#10B981]/80 bg-[#10B981]/14 text-[#6EE7B7]";
    }
    return "border-[#22D3EE]/80 bg-[#22D3EE]/14 text-[#67E8F9]";
  }
  if (visual === "completed") {
    if (accent === "emerald") {
      return "border-[#10B981]/45 bg-[#10B981]/8 text-[#E6ECF5]";
    }
    if (accent === "amber") {
      return "border-[#F59E0B]/45 bg-[#F59E0B]/8 text-[#E6ECF5]";
    }
    if (accent === "crimson") {
      return "border-[#EF4444]/45 bg-[#EF4444]/8 text-[#E6ECF5]";
    }
    return "border-[#22D3EE]/40 bg-[#22D3EE]/8 text-[#E6ECF5]";
  }
  if (visual === "skipped") {
    return "border-[#1E2633] bg-[#0A0D12]/70 text-[#8090A8]";
  }
  return "border-[#1E2633] bg-[#0A0D12] text-[#A3B1C6]";
}

function getDotClasses(visual: NodeVisualState, accent: XRayNodeView["accent"]): string {
  const pulse = visual === "active" || visual === "warning" ? "animate-live-dot" : "";
  if (visual === "idle" || visual === "skipped") {
    return "bg-[#3B4A62]";
  }
  if (accent === "crimson") return `bg-[#F87171] ${pulse}`;
  if (accent === "amber") return `bg-[#FBBF24] ${pulse}`;
  if (accent === "emerald") return `bg-[#34D399] ${pulse}`;
  return `bg-[#22D3EE] ${pulse}`;
}

function BrainXRayStrip({
  nodes,
  readout,
  badgeLabel,
}: {
  nodes: XRayNodeView[];
  readout: XRayReadout;
  badgeLabel: string;
}) {
  return (
    <section
      aria-label="Brain X-Ray closed-loop architecture telemetry"
      className="min-w-0 rounded-md border border-[#1E2633] bg-[#111620] p-3"
    >
      <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
        <div className="flex min-w-0 items-center gap-2">
          <span className="font-mono-tech text-[11px] font-semibold tracking-wider text-[#22D3EE]">
            BRAIN X-RAY
          </span>
          <span className="truncate text-[11px] text-[#A3B1C6]">{badgeLabel}</span>
        </div>
        <span className="font-mono-tech shrink-0 text-[11px] text-[#8090A8]">
          {readout.timestampLabel}
        </span>
      </div>

      {/* Horizontal closed-loop pipeline (2 cols phone, 4 tablet, 7 desktop) */}
      <ol className="grid min-w-0 grid-cols-2 gap-1.5 sm:grid-cols-4 xl:grid-cols-7">
        {nodes.map((node, idx) => {
          const Icon = NODE_ICONS[node.id];
          const isCurrent = node.visual === "active" || node.visual === "warning";
          return (
            <li
              key={node.id}
              aria-current={isCurrent ? "step" : undefined}
              className="relative flex min-w-0 items-center"
            >
              <div
                className={`flex h-full min-w-0 flex-1 flex-col justify-between gap-1 rounded border px-2 py-1.5 transition-colors duration-200 ${getNodeClasses(node.visual, node.accent)}`}
              >
                <div className="flex min-w-0 items-center justify-between gap-1">
                  <div className="flex min-w-0 items-center gap-1">
                    <span
                      className={`h-1.5 w-1.5 shrink-0 rounded-full ${getDotClasses(node.visual, node.accent)}`}
                      aria-hidden="true"
                    />
                    <span className="font-mono-tech truncate text-[10px] font-semibold tracking-wide">
                      {node.label}
                    </span>
                  </div>
                  <Icon className="h-3 w-3 shrink-0 opacity-85" aria-hidden="true" />
                </div>
                <span className="font-mono-tech truncate text-[10px] text-[#A3B1C6]">
                  {node.sublabel}
                </span>
              </div>
              {idx < nodes.length - 1 ? (
                <ChevronRight
                  className="mx-0.5 hidden h-3 w-3 shrink-0 text-[#5A6D8A] xl:block"
                  aria-hidden="true"
                />
              ) : null}
            </li>
          );
        })}
      </ol>

      {/* Active step + diagnosis readout */}
      <div className="mt-2.5 flex min-w-0 flex-col gap-1.5 rounded border border-[#1E2633] bg-[#0A0D12] px-2.5 py-2">
        <div className="flex min-w-0 flex-wrap items-center justify-between gap-2">
          <span className="min-w-0 break-words text-xs font-medium text-[#E6ECF5]">
            {readout.stageLabel}
          </span>
          {readout.skillCall ? (
            <code
              className="font-mono-tech max-w-full break-all rounded border border-[#22D3EE]/30 bg-[#111620] px-1.5 py-0.5 text-[11px] text-[#22D3EE]"
              translate="no"
            >
              {readout.skillCall}
            </code>
          ) : null}
        </div>
        {readout.diagnosis ? (
          <p className="min-w-0 break-words border-s-2 border-[#F59E0B] ps-2 text-xs leading-relaxed text-[#FCD34D]">
            {readout.diagnosis}
          </p>
        ) : null}
      </div>
    </section>
  );
}

export function BrainXRayReplay({ snapshot }: { snapshot: ReplaySyncSnapshot }) {
  const { nodes, readout } = buildReplayXRay(snapshot);
  return (
    <BrainXRayStrip
      nodes={nodes}
      readout={readout}
      badgeLabel={`${snapshot.bundle.id} · ${snapshot.bundle.arm}`}
    />
  );
}

export function BrainXRayLive({
  state,
  isLiveMode,
}: {
  state: StateResponse;
  isLiveMode: boolean;
}) {
  const { nodes, readout } = buildLiveXRay(state);
  return (
    <BrainXRayStrip
      nodes={nodes}
      readout={readout}
      badgeLabel={`${isLiveMode ? "Live Loop" : "2D Sandbox"} · ${state.arm}`}
    />
  );
}
