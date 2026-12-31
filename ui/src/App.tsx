import { AlertCircle, Terminal, X } from "lucide-react";
import { AblationLabPanel } from "./components/AblationLabPanel";
import { MemoryBankPanel } from "./components/MemoryBankPanel";
import { MissionStage } from "./components/MissionStage";
import { TelemetryDock } from "./components/TelemetryDock";
import { TopBar } from "./components/TopBar";
import { useStudioController } from "./hooks/useStudioController";

export function App() {
  const studio = useStudioController();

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
        safetyViolations={studio.studioState.safety.violations_total}
        backendVersion={studio.health?.version}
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
          <div className="grid grid-cols-1 gap-4 lg:grid-cols-12">
            <div className="min-w-0 lg:col-span-7">
              <MissionStage
                state={studio.studioState}
                isLiveMode={studio.mode === "live"}
                isLocked={studio.isLocked}
                onSwitchCamera={studio.switchCamera}
                onSubmitCommand={studio.submitCommand}
                onResetScene={studio.resetScene}
                onPerturb={studio.triggerPerturb}
                onResetMemory={studio.resetMemory}
              />
            </div>
            <div className="min-w-0 lg:col-span-5">
              <TelemetryDock state={studio.studioState} />
            </div>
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
