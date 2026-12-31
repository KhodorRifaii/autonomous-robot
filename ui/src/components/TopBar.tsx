import { BarChart3, Cpu, Database, Radio, ShieldCheck, WifiOff } from "lucide-react";
import type { ConnectionMode, StudioView, WsStatus } from "../hooks/useStudioController";

interface TopBarProps {
  activeView: StudioView;
  onSelectView: (view: StudioView) => void;
  mode: ConnectionMode;
  wsStatus: WsStatus;
  memoryCount: number;
  safetyViolations: number;
  backendVersion?: string;
}

const NAV_ITEMS: ReadonlyArray<{
  id: StudioView;
  label: string;
  shortLabel: string;
  icon: typeof Cpu;
}> = [
  { id: "mission", label: "Mission Stage", shortLabel: "Mission", icon: Cpu },
  { id: "memory", label: "Memory Bank", shortLabel: "Memory", icon: Database },
  { id: "ablation", label: "Ablation Lab", shortLabel: "Ablation", icon: BarChart3 },
];

export function TopBar({
  activeView,
  onSelectView,
  mode,
  wsStatus,
  memoryCount,
  safetyViolations,
  backendVersion,
}: TopBarProps) {
  return (
    <header className="sticky top-0 z-40 border-b border-[#1E2633] bg-[#0A0D12]/95 backdrop-blur-sm">
      <div className="mx-auto flex max-w-[1600px] flex-wrap items-center justify-between gap-2 px-3 py-2 sm:px-5">
        {/* Identity */}
        <div className="flex min-w-0 items-center gap-2.5">
          <div
            className="flex h-8 w-8 shrink-0 items-center justify-center rounded border border-[#1E2633] bg-[#111620] text-[#22D3EE]"
            aria-hidden="true"
          >
            <Cpu className="h-4 w-4" />
          </div>
          <div className="min-w-0">
            <h1 className="truncate text-sm font-semibold tracking-wide text-[#E6ECF5] sm:text-[15px]">
              Panda Mission Control
            </h1>
            <p className="font-mono-tech truncate text-[11px] text-[#8090A8]">
              System-2 VLM · SafetyGate · sqlite-vec
              {backendVersion ? ` · v${backendVersion}` : ""}
            </p>
          </div>
        </div>

        {/* Unmistakable Connection Mode Badge */}
        <div className="flex flex-wrap items-center gap-2">
          {mode === "live" ? (
            <div
              className="flex items-center gap-1.5 rounded border border-[#10B981]/40 bg-[#10B981]/10 px-2.5 py-1 text-xs font-medium text-[#34D399]"
              title="Connected to local FastAPI server"
            >
              <Radio
                className={`h-3.5 w-3.5 shrink-0 ${wsStatus === "connected" ? "animate-telemetry-pulse" : ""}`}
                aria-hidden="true"
              />
              <span className="font-mono-tech">
                LIVE TELEMETRY ·{" "}
                {wsStatus === "connected"
                  ? "WS OPEN"
                  : wsStatus === "reconnecting"
                    ? "WS RECONNECTING…"
                    : "REST"}
              </span>
            </div>
          ) : mode === "connecting" ? (
            <div className="flex items-center gap-1.5 rounded border border-[#22D3EE]/40 bg-[#22D3EE]/10 px-2.5 py-1 text-xs font-medium text-[#22D3EE]">
              <Radio className="h-3.5 w-3.5 shrink-0 animate-telemetry-pulse" aria-hidden="true" />
              <span className="font-mono-tech">PROBING · 127.0.0.1:8765…</span>
            </div>
          ) : (
            <div
              className="flex items-center gap-1.5 rounded border border-[#F59E0B]/50 bg-[#F59E0B]/12 px-2.5 py-1 text-xs font-semibold text-[#FBBF24]"
              title="FastAPI backend unreachable; interactive simulation replay is active"
            >
              <WifiOff className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
              <span className="font-mono-tech">
                DEMO REPLAY · Backend Offline (127.0.0.1:8765)
              </span>
            </div>
          )}

          {/* Safety Lock Indicator */}
          <div className="hidden items-center gap-1.5 rounded border border-[#1E2633] bg-[#111620] px-2 py-1 text-[11px] xl:flex">
            <ShieldCheck
              className={`h-3.5 w-3.5 shrink-0 ${
                safetyViolations === 0 ? "text-[#34D399]" : "text-[#F87171]"
              }`}
              aria-hidden="true"
            />
            <span className="font-mono-tech text-[#A3B1C6]">
              <span className={safetyViolations === 0 ? "text-[#34D399]" : "text-[#F87171]"}>
                {safetyViolations === 0 ? "0 VIOLATIONS" : `${safetyViolations} VIOLATIONS`}
              </span>
            </span>
          </div>
        </div>

        {/* Navigation Tabs */}
        <nav aria-label="Studio views" className="flex w-full items-center gap-1 sm:w-auto">
          {NAV_ITEMS.map((item) => {
            const Icon = item.icon;
            const isActive = activeView === item.id;
            return (
              <button
                key={item.id}
                type="button"
                aria-current={isActive ? "page" : undefined}
                onClick={() => onSelectView(item.id)}
                className={`flex min-h-[44px] flex-1 items-center justify-center gap-1.5 rounded border px-2 py-2 text-[11px] font-medium transition-colors sm:min-h-[36px] sm:flex-none sm:px-3 sm:py-1.5 sm:text-xs ${
                  isActive
                    ? "border-[#22D3EE]/60 bg-[#161D2A] text-[#E6ECF5]"
                    : "border-transparent bg-transparent text-[#A3B1C6] hover:border-[#1E2633] hover:bg-[#111620] hover:text-[#E6ECF5]"
                }`}
              >
                <Icon
                  className={`h-3.5 w-3.5 shrink-0 ${isActive ? "text-[#22D3EE]" : "text-[#8090A8]"}`}
                  aria-hidden="true"
                />
                <span className="sm:hidden">{item.shortLabel}</span>
                <span className="hidden sm:inline">{item.label}</span>
                {item.id === "memory" ? (
                  <span className="font-mono-tech ms-0.5 rounded bg-[#0A0D12] px-1.5 py-0.5 text-[10px] text-[#22D3EE]">
                    {memoryCount}
                  </span>
                ) : null}
              </button>
            );
          })}
        </nav>
      </div>
    </header>
  );
}
