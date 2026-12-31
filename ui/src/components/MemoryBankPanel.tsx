import { useState } from "react";
import { Database, Loader2, Search, Trash2, Wrench } from "lucide-react";
import { formatSymbolicStep, type MemoryItem } from "../types/studio";

interface MemoryBankPanelProps {
  patches: MemoryItem[];
  query: string;
  loading: boolean;
  isLocked: boolean;
  onQueryChange: (q: string) => void;
  onResetMemory: () => void;
}

const dateFormatter = new Intl.DateTimeFormat("en-US", {
  month: "short",
  day: "numeric",
  hour: "2-digit",
  minute: "2-digit",
});

function formatTimestamp(iso: string): string {
  const parsed = new Date(iso);
  if (Number.isNaN(parsed.getTime())) return iso;
  return dateFormatter.format(parsed);
}

export function MemoryBankPanel({
  patches,
  query,
  loading,
  isLocked,
  onQueryChange,
  onResetMemory,
}: MemoryBankPanelProps) {
  const [confirmReset, setConfirmReset] = useState<boolean>(false);

  return (
    <section aria-labelledby="memory-bank-heading" className="flex flex-col gap-4">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2
            id="memory-bank-heading"
            className="text-base font-semibold tracking-wide text-[#E6ECF5]"
          >
            Episodic Memory Bank (sqlite-vec)
          </h2>
          <p className="mt-0.5 text-xs text-[#A3B1C6]">
            Structured failure-recovery patches retrieved by semantic & scenario similarity on
            Trial 2+ episodes.
          </p>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <span className="font-mono-tech rounded border border-[#1E2633] bg-[#111620] px-2.5 py-1.5 text-xs text-[#22D3EE]">
            {patches.length} {patches.length === 1 ? "patch" : "patches"}
          </span>

          {confirmReset ? (
            <div className="flex items-center gap-1.5">
              <button
                type="button"
                disabled={isLocked || loading}
                onClick={() => {
                  setConfirmReset(false);
                  onResetMemory();
                }}
                className="min-h-[38px] rounded border border-[#EF4444]/70 bg-[#EF4444]/20 px-3 py-1.5 text-xs font-semibold text-[#F87171] hover:bg-[#EF4444]/30"
              >
                Confirm Wipe
              </button>
              <button
                type="button"
                onClick={() => setConfirmReset(false)}
                className="min-h-[38px] rounded border border-[#5A6D8A] bg-[#111620] px-3 py-1.5 text-xs text-[#A3B1C6] hover:text-[#E6ECF5]"
              >
                Cancel
              </button>
            </div>
          ) : (
            <button
              type="button"
              disabled={isLocked || loading}
              onClick={() => setConfirmReset(true)}
              className="inline-flex min-h-[38px] items-center gap-1.5 rounded border border-[#5A6D8A] bg-[#111620] px-3 py-1.5 text-xs font-medium text-[#A3B1C6] transition-colors hover:border-[#EF4444]/60 hover:text-[#F87171] disabled:cursor-not-allowed disabled:opacity-50"
            >
              <Trash2 className="h-3.5 w-3.5" aria-hidden="true" />
              Reset Memory
            </button>
          )}
        </div>
      </div>

      {/* Search Bar */}
      <div className="rounded-md border border-[#1E2633] bg-[#111620] p-3">
        <label htmlFor="memory-search-input" className="mb-1.5 block text-xs font-medium text-[#A3B1C6]">
          Search Episodic Patches (scenario, verifier signal, patch ID, or root cause)
        </label>
        <div className="relative flex items-center">
          <Search
            className="pointer-events-none absolute start-3 h-4 w-4 text-[#8090A8]"
            aria-hidden="true"
          />
          <input
            id="memory-search-input"
            name="memory_query"
            type="search"
            autoComplete="off"
            spellCheck={false}
            value={query}
            onChange={(e) => onQueryChange(e.target.value)}
            placeholder="Filter by blocked_by_obstacle, slippery_grasp, patch_id…"
            className="min-h-[44px] w-full rounded border border-[#5A6D8A] bg-[#0A0D12] pe-3 ps-9 text-sm text-[#E6ECF5] placeholder:text-[#8090A8]"
          />
        </div>
      </div>

      {/* Content Area */}
      {loading ? (
        <div className="flex items-center justify-center gap-2 rounded-md border border-[#1E2633] bg-[#111620] py-12 text-xs text-[#A3B1C6]">
          <Loader2 className="h-4 w-4 animate-spin text-[#22D3EE]" aria-hidden="true" />
          Querying sqlite-vec episodic memory…
        </div>
      ) : patches.length === 0 ? (
        <div className="rounded-md border border-dashed border-[#1E2633] bg-[#111620] px-5 py-10 text-center">
          <Database className="mx-auto h-7 w-7 text-[#8090A8]" aria-hidden="true" />
          <h3 className="mt-3 text-sm font-semibold text-[#E6ECF5]">
            {query.trim() ? "No matching episodic patches" : "Episodic memory bank is empty"}
          </h3>
          <p className="mx-auto mt-1.5 max-w-lg text-xs leading-relaxed text-[#A3B1C6]">
            {query.trim()
              ? `No patches matched "${query.trim()}". Clear the filter to inspect all stored recovery patches.`
              : "Before a Trial 1 failure occurs on Arm 2 or Arm 3, sqlite-vec holds 0 patches. Run a challenging scenario (such as Blocking Obstacle or Slippery Grasp) in Mission Stage to watch FailureDiagnostician write a reusable patch."}
          </p>
        </div>
      ) : (
        <div className="grid grid-cols-1 gap-3 lg:grid-cols-2">
          {patches.map((patch) => {
            const reusePct = Math.round(Math.max(0, Math.min(1, patch.success_rate_on_reuse)) * 100);
            const paramEntries = Object.entries(patch.param_delta ?? {});
            return (
              <article
                key={`${patch.episode_id}-${patch.patch_id}`}
                className="flex min-w-0 flex-col justify-between gap-3 rounded-md border border-[#1E2633] bg-[#111620] p-3.5"
              >
                <div className="flex flex-col gap-2">
                  {/* Header row */}
                  <div className="flex flex-wrap items-start justify-between gap-2">
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5">
                        <Wrench className="h-3.5 w-3.5 shrink-0 text-[#22D3EE]" aria-hidden="true" />
                        <h3 className="font-mono-tech truncate text-xs font-semibold text-[#E6ECF5]">
                          {patch.patch_id}
                        </h3>
                      </div>
                      <div className="mt-1 flex flex-wrap items-center gap-1.5">
                        <span className="font-mono-tech rounded border border-[#1E2633] bg-[#0A0D12] px-1.5 py-0.5 text-[10px] text-[#A3B1C6]">
                          {patch.scenario}
                        </span>
                        <span className="font-mono-tech rounded border border-[#F59E0B]/40 bg-[#F59E0B]/10 px-1.5 py-0.5 text-[10px] text-[#FBBF24]">
                          {patch.verifier_signal}
                        </span>
                        <span className="font-mono-tech rounded border border-[#1E2633] bg-[#0A0D12] px-1.5 py-0.5 text-[10px] text-[#8090A8]">
                          {patch.patch_type}
                        </span>
                      </div>
                    </div>

                    <div className="text-end">
                      <div className="font-mono-tech text-xs font-semibold text-[#34D399]">
                        {patch.uses} {patch.uses === 1 ? "use" : "uses"}
                      </div>
                      <div className="font-mono-tech text-[10px] text-[#8090A8]">
                        {formatTimestamp(patch.updated_at)}
                      </div>
                    </div>
                  </div>

                  {/* Root cause */}
                  <p className="text-xs leading-relaxed text-[#E6ECF5]">{patch.root_cause}</p>

                  {/* Parameter Delta chips */}
                  {paramEntries.length > 0 ? (
                    <div className="flex flex-wrap gap-1.5">
                      {paramEntries.map(([k, v]) => (
                        <span
                          key={k}
                          className="font-mono-tech rounded border border-[#22D3EE]/30 bg-[#0A0D12] px-2 py-0.5 text-[11px] text-[#22D3EE]"
                        >
                          {k}: {String(v)}
                        </span>
                      ))}
                    </div>
                  ) : null}

                  {/* Symbolic prefix */}
                  {Array.isArray(patch.symbolic_prefix) && patch.symbolic_prefix.length > 0 ? (
                    <div className="rounded border border-[#1E2633] bg-[#0A0D12] p-2">
                      <div className="text-[10px] font-medium uppercase tracking-wider text-[#8090A8]">
                        Symbolic Prefix
                      </div>
                      <div className="mt-1 flex flex-wrap gap-1.5">
                        {patch.symbolic_prefix.map((sym, symIdx) => {
                          const label = formatSymbolicStep(sym);
                          return (
                            <code
                              key={`${symIdx}-${label}`}
                              className="font-mono-tech max-w-full break-all rounded bg-[#161D2A] px-1.5 py-0.5 text-[11px] text-[#34D399]"
                            >
                              {label}
                            </code>
                          );
                        })}
                      </div>
                    </div>
                  ) : null}
                </div>

                {/* Reuse Success Rate Bar */}
                <div>
                  <div className="mb-1 flex items-center justify-between text-[11px]">
                    <span className="text-[#A3B1C6]">Success Rate on Reuse</span>
                    <span className="font-mono-tech font-semibold text-[#34D399]">
                      {reusePct}%
                    </span>
                  </div>
                  <div
                    role="meter"
                    aria-label={`Success rate on reuse for ${patch.patch_id}`}
                    aria-valuemin={0}
                    aria-valuemax={100}
                    aria-valuenow={reusePct}
                    className="h-1.5 w-full overflow-hidden rounded-full bg-[#0A0D12]"
                  >
                    <div
                      className="h-full bg-[#10B981]"
                      style={{ width: `${reusePct}%` }}
                    />
                  </div>
                </div>
              </article>
            );
          })}
        </div>
      )}
    </section>
  );
}
