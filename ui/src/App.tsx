import { useCallback, useState } from "react";
import { AlertCircle, Cpu, Film, Terminal, X } from "lucide-react";
import { AblationLabPanel } from "./components/AblationLabPanel";
import { BrainXRayLive, BrainXRayReplay } from "./components/BrainXRayBar";
import { MemoryBankPanel } from "./components/MemoryBankPanel";
import { MissionStage } from "./components/MissionStage";
import { ReplayTheater } from "./components/ReplayTheater";
import { TelemetryDock } from "./components/TelemetryDock";
import { TopBar } from "./components/TopBar";
import { useStudioController } from "./hooks/useStudioController";
import type { ReplaySyncSnapshot } from "./types/studio";

export function App() {
  const studio = useStudioController();
  const [replaySync, setReplaySync] = useState<ReplaySyncSnapshot | null>(null);
  const handleReplaySync = useCallback((snap: ReplaySyncSnapshot | null) => {
    setReplaySync(snap);
  }, []);

  const isReplayStage =
    studio.activeView === "mission" && studio.missionSubMode === "replays";

  return (
    <div className="min-h-dvh bg-[#0A0D12] text-[#E6ECF5]">
      <a href="#main-content" className="skip-link">
        Skip to main content
      </a>

      <TopBar
        activeView={studio.activeView}
        onSelectView={studio.setActiveView}
        mode={studio.mode}
        wsStatus={studio.wsStatus}
        memoryCount={studio.memoryPatches.length}
        safetyViolations={
          isReplayStage && replaySync
            ? replaySync.activeEvent.violations_total
            : studio.studioState.safety.violations_total
        }
        backendVersion={studio.health?.version}
        provider={studio.studioState.provider}
        availableProviders={studio.availableProviders}
        isLocked={studio.isLocked}
        onSwitchProvider={studio.switchProvider}
      />

      <main
        id="main-content"
        className="mx-auto flex w-full max-w-[1600px] flex-col gap-3 px-3 py-3 sm:px-5 sm:py-4"
      >
        {/* Single atomic live status bar */}
        <div
          role="status"
          aria-live="polite"
          aria-atomic="true"
          className="flex min-w-0 items-center justify-between gap-2 rounded border border-[#1E2633] bg-[#111620] px-3 py-1.5 text-xs"
        >
          <div className="flex min-w-0 items-center gap-2">
            <Terminal className="h-3.5 w-3.5 shrink-0 text-[#22D3EE]" aria-hidden="true" />
            <span className="font-mono-tech truncate text-[#A3B1C6]">
              {studio.statusMessage}
            </span>
          </div>
          <span className="font-mono-tech hidden shrink-0 text-[11px] text-[#8090A8] sm:inline">
            seed {studio.studioState.seed} · {studio.studioState.scenario}
          </span>
        </div>

        {/* Inline HTTP 409 / 500 / WS Error Banner */}
        {studio.errorBanner ? (
          <div
            role="alert"
            className="flex items-start justify-between gap-3 rounded border border-[#EF4444]/60 bg-[#EF4444]/12 px-3.5 py-2.5 text-xs text-[#F87171]"
          >
            <div className="flex min-w-0 items-start gap-2">
              <AlertCircle className="mt-0.5 h-4 w-4 shrink-0" aria-hidden="true" />
              <p className="min-w-0 break-words leading-relaxed">{studio.errorBanner}</p>
            </div>
            <button
              type="button"
              aria-label="Dismiss error alert"
              onClick={studio.dismissError}
              className="flex h-7 w-7 shrink-0 items-center justify-center rounded border border-[#EF4444]/40 text-[#F87171] hover:bg-[#EF4444]/20"
            >
              <X className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        ) : null}

        {/* Active View */}
        {studio.activeView === "mission" ? (
          <div className="flex min-w-0 flex-col gap-3">
            {/* Stage Mode Switcher: Real HD Replays vs Live Sim / Interactive Sandbox */}
            <div className="flex flex-wrap items-center justify-between gap-2 rounded-md border border-[#1E2633] bg-[#111620] px-3 py-2">
              <div className="min-w-0">
                <h2 className="text-xs font-semibold tracking-wide text-[#E6ECF5] sm:text-sm">
                  {studio.missionSubMode === "replays"
                    ? "Flagship HD MuJoCo Replay Theater"
                    : studio.mode === "live"
                      ? "Live MuJoCo Closed-Loop Stage"
                      : "Interactive 2D Manipulation Sandbox"}
                </h2>
                <p className="truncate text-[11px] text-[#8090A8]">
                  {studio.missionSubMode === "replays"
                    ? "Real 640×480 physics recordings synchronized live with Brain X-Ray & SafetyGate telemetry."
                    : studio.mode === "live"
                      ? "Streaming live Franka Panda control, Eye-in-Hand PiP, and System-2 VLM reasoning."
                      : "Client-side SVG sandbox simulating System-2 planning, REFLECT diagnosis, and memory reuse."}
                </p>
              </div>
              <div
                role="group"
                aria-label="Mission stage display mode"
                className="flex w-full items-center gap-1 rounded border border-[#1E2633] bg-[#0A0D12] p-0.5 sm:w-auto"
              >
                <button
                  type="button"
                  aria-pressed={studio.missionSubMode === "replays"}
                  onClick={() => studio.setMissionSubMode("replays")}
                  className={`inline-flex min-h-[44px] flex-1 items-center justify-center gap-1.5 rounded px-3 py-1.5 text-xs font-medium transition-colors sm:min-h-[34px] sm:flex-none ${
                    studio.missionSubMode === "replays"
                      ? "bg-[#22D3EE]/15 text-[#22D3EE]"
                      : "text-[#A3B1C6] hover:text-[#E6ECF5]"
                  }`}
                >
                  <Film className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span>{studio.mode === "live" ? "Watch HD Replays" : "HD Replays"}</span>
                </button>
                <button
                  type="button"
                  aria-pressed={studio.missionSubMode === "interactive"}
                  onClick={() => studio.setMissionSubMode("interactive")}
                  className={`inline-flex min-h-[44px] flex-1 items-center justify-center gap-1.5 rounded px-3 py-1.5 text-xs font-medium transition-colors sm:min-h-[34px] sm:flex-none ${
                    studio.missionSubMode === "interactive"
                      ? "bg-[#10B981]/15 text-[#34D399]"
                      : "text-[#A3B1C6] hover:text-[#E6ECF5]"
                  }`}
                >
                  <Cpu className="h-3.5 w-3.5 shrink-0" aria-hidden="true" />
                  <span>{studio.mode === "live" ? "Live MuJoCo Sim" : "2D Sandbox"}</span>
                </button>
              </div>
            </div>

            {studio.mode === "connecting" && !studio.hasExplicitStage ? (
              <div
                role="status"
                aria-live="polite"
                className="flex min-h-[160px] flex-col items-center justify-center gap-2 rounded-md border border-[#1E2633] bg-[#111620] px-4 py-8 text-center"
              >
                <span className="font-mono-tech text-xs font-medium text-[#22D3EE]">
                  Probing local FastAPI backend on 127.0.0.1:8765…
                </span>
                <span className="text-[11px] text-[#8090A8]">
                  Connecting live MuJoCo stream if available, or opening HD public replays automatically.
                </span>
              </div>
            ) : studio.missionSubMode === "replays" ? (
              <>
                {replaySync ? <BrainXRayReplay snapshot={replaySync} /> : null}
                <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
                  <div className="min-w-0 lg:col-span-7">
                    <ReplayTheater onSyncChange={handleReplaySync} />
                  </div>
                  <div className="min-w-0 lg:col-span-5">
                    <TelemetryDock
                      state={studio.studioState}
                      replaySync={replaySync}
                      onOpenMemory={() => studio.setActiveView("memory")}
                    />
                  </div>
                </div>
              </>
            ) : (
              <>
                <BrainXRayLive
                  state={studio.studioState}
                  isLiveMode={studio.mode === "live"}
                />
                <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
                  <div className="min-w-0 lg:col-span-7">
                    <MissionStage
                      state={studio.studioState}
                      isLiveMode={studio.mode === "live"}
                      isLocked={studio.isLocked}
                      onSwitchCamera={studio.switchCamera}
                      onTogglePipWrist={studio.togglePipWrist}
                      onSubmitCommand={studio.submitCommand}
                      onResetScene={studio.resetScene}
                      onPerturb={studio.triggerPerturb}
                      onResetMemory={studio.resetMemory}
                    />
                  </div>
                  <div className="min-w-0 lg:col-span-5">
                    <TelemetryDock
                      state={studio.studioState}
                      onOpenMemory={() => studio.setActiveView("memory")}
                    />
                  </div>
                </div>
              </>
            )}
          </div>
        ) : studio.activeView === "memory" ? (
          <MemoryBankPanel
            patches={studio.memoryPatches}
            query={studio.memoryQuery}
            loading={studio.memoryLoading}
            isLocked={studio.isLocked}
            onQueryChange={studio.updateMemoryQuery}
            onResetMemory={studio.resetMemory}
          />
        ) : (
          <AblationLabPanel
            ablation={studio.ablation}
            running={studio.ablationRunning}
            isLocked={studio.isLocked}
            onRunBenchmark={studio.runAblationBenchmark}
          />
        )}
      </main>
    </div>
  );
}

export default App;
