import { useState } from "react";
import { BarChart3, ExternalLink, Loader2, Play, ShieldCheck } from "lucide-react";
import {
  ALL_ARMS,
  ARM_META,
  SCENARIO_LABELS,
  type AblationResponse,
  type AblationSummary,
  type ArmId,
  type ScenarioName,
} from "../types/studio";

interface AblationLabPanelProps {
  ablation: AblationResponse;
  running: boolean;
  isLocked: boolean;
  onRunBenchmark: () => void;
}

type ChartMetric = "success_rate" | "avg_steps";

function formatPct(value: number | null | undefined): string {
  if (value === null || value === undefined || Number.isNaN(value)) return "—";
  return `${Math.round(value * 100)}%`;
}

function formatScenarioShort(scenario: string): string {
  if (scenario === "OVERALL") return "OVERALL";
  if (scenario in SCENARIO_LABELS) {
    return SCENARIO_LABELS[scenario as ScenarioName]
      .replace("Pick & Place", "")
      .replace("Blocking ", "Blocking\n")
      .replace("Mid-Reach ", "Mid-Reach\n")
      .replace("Slippery ", "Slippery\n")
      .replace("Swapped ", "Swapped\n")
      .replace("Multi-Object ", "Clutter")
      .trim();
  }
  return scenario;
}

function GroupedBarChart({
  summary,
  metric,
}: {
  summary: AblationSummary;
  metric: ChartMetric;
}) {
  const categories = [...summary.scenarios, "OVERALL"];
  const maxVal = metric === "success_rate" ? 100 : 8;
  const chartW = Math.max(660, categories.length * 108 + 70);
  const chartH = 264;
  const padL = 46;
  const padR = 16;
  const padT = 26;
  const padB = 46;
  const plotW = chartW - padL - padR;
  const plotH = chartH - padT - padB;
  const groupW = plotW / categories.length;
  const barW = Math.min(18, Math.max(11, (groupW - 18) / 4));
  const yTicks = metric === "success_rate" ? [0, 25, 50, 75, 100] : [0, 2, 4, 6, 8];

  return (
    <div className="overflow-x-auto rounded border border-[#1E2633] bg-[#0A0D12] p-2">
      <svg
        viewBox={`0 0 ${chartW} ${chartH}`}
        className="h-auto min-w-[600px] w-full"
        role="img"
        aria-label={
          metric === "success_rate"
            ? "Grouped bar chart of success rate percentage by scenario across Arms 0 through 3"
            : "Grouped bar chart of average steps by scenario across Arms 0 through 3"
        }
        style={{ direction: "ltr" }}
      >
        <title>
          {metric === "success_rate"
            ? "4-Arm Success Rate (%) Across Scenarios and Overall"
            : "4-Arm Average Steps Across Scenarios and Overall"}
        </title>

        {/* Horizontal gridlines + Y ticks */}
        {yTicks.map((tick) => {
          const y = padT + plotH - (tick / maxVal) * plotH;
          return (
            <g key={tick}>
              <line
                x1={padL}
                y1={y}
                x2={chartW - padR}
                y2={y}
                stroke="#1E2633"
                strokeWidth="1"
              />
              <text
                x={padL - 8}
                y={y + 3.5}
                textAnchor="end"
                fill="#8090A8"
                fontSize="10"
                fontFamily="JetBrains Mono, monospace"
              >
                {metric === "success_rate" ? `${tick}%` : tick}
              </text>
            </g>
          );
        })}

        {/* Category Groups */}
        {categories.map((cat, catIdx) => {
          const entry = cat === "OVERALL" ? summary.overall : summary.per_scenario[cat];
          if (!entry) return null;
          const groupStartX = padL + catIdx * groupW;
          const barsTotalW = barW * 4 + 3 * 3;
          const offsetStart = groupStartX + (groupW - barsTotalW) / 2;

          return (
            <g key={cat}>
              {cat === "OVERALL" ? (
                <rect
                  x={groupStartX + 3}
                  y={padT - 6}
                  width={groupW - 6}
                  height={plotH + 10}
                  rx="3"
                  fill="#161D2A"
                  opacity="0.55"
                />
              ) : null}

              {ALL_ARMS.map((armId, armIdx) => {
                const m = entry[armId];
                const rawVal =
                  metric === "success_rate"
                    ? Math.round((m?.success_rate ?? 0) * 100)
                    : Number((m?.avg_steps ?? 0).toFixed(1));
                const clamped = Math.min(maxVal, Math.max(0, rawVal));
                const h = (clamped / maxVal) * plotH;
                const x = offsetStart + armIdx * (barW + 3);
                const y = padT + plotH - h;

                return (
                  <g key={armId}>
                    <rect
                      x={x}
                      y={y}
                      width={barW}
                      height={Math.max(2, h)}
                      rx="1.5"
                      fill={ARM_META[armId].hex}
                    />
                    <text
                      x={x + barW / 2}
                      y={Math.max(12, y - 4)}
                      textAnchor="middle"
                      fill="#E6ECF5"
                      fontSize="8.5"
                      fontFamily="JetBrains Mono, monospace"
                    >
                      {metric === "success_rate" ? `${rawVal}` : rawVal.toFixed(1)}
                    </text>
                  </g>
                );
              })}

              {/* X-axis category label */}
              <text
                x={groupStartX + groupW / 2}
                y={chartH - 18}
                textAnchor="middle"
                fill={cat === "OVERALL" ? "#22D3EE" : "#A3B1C6"}
                fontSize="9.5"
                fontWeight={cat === "OVERALL" ? "700" : "500"}
                fontFamily="JetBrains Mono, monospace"
              >
                {formatScenarioShort(cat).replace("\n", " ")}
              </text>
            </g>
          );
        })}
      </svg>
    </div>
  );
}

export function AblationLabPanel({
  ablation,
  running,
  isLocked,
  onRunBenchmark,
}: AblationLabPanelProps) {
  const [metric, setMetric] = useState<ChartMetric>("success_rate");
  const summary = ablation.summary;

  return (
    <section aria-labelledby="ablation-lab-heading" className="flex flex-col gap-4">
      {/* Header */}
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2
            id="ablation-lab-heading"
            className="text-base font-semibold tracking-wide text-[#E6ECF5]"
          >
            4-Arm Controlled Ablation Lab
          </h2>
          <p className="mt-0.5 text-xs text-[#A3B1C6]">
            {summary?.benchmark_scope ??
              "Matched held-out seeds across Arm 0 (stateless) through Arm 3 (memory + REFLECT + residual RL)."}
          </p>
        </div>

        <button
          type="button"
          disabled={running || isLocked}
          onClick={onRunBenchmark}
          className="inline-flex min-h-[40px] items-center gap-2 rounded border border-[#22D3EE]/60 bg-[#22D3EE]/12 px-3.5 py-2 text-xs font-semibold text-[#22D3EE] transition-colors hover:bg-[#22D3EE]/22 disabled:cursor-not-allowed disabled:opacity-50"
        >
          {running ? (
            <>
              <Loader2 className="h-3.5 w-3.5 animate-spin" aria-hidden="true" />
              Running 4-Arm Benchmark…
            </>
          ) : (
            <>
              <Play className="h-3.5 w-3.5" aria-hidden="true" />
              Run 4-Arm Benchmark
            </>
          )}
        </button>
      </div>

      {!summary ? (
        <div className="rounded-md border border-dashed border-[#1E2633] bg-[#111620] px-5 py-10 text-center">
          <BarChart3 className="mx-auto h-7 w-7 text-[#8090A8]" aria-hidden="true" />
          <h3 className="mt-3 text-sm font-semibold text-[#E6ECF5]">
            No ablation summary available yet
          </h3>
          <p className="mt-1 text-xs text-[#A3B1C6]">
            Trigger &ldquo;Run 4-Arm Benchmark&rdquo; to generate controlled metrics across all 4
            arms.
          </p>
        </div>
      ) : (
        <>
          {/* 1. 4-Arm KPI Strip */}
          <div className="grid grid-cols-1 gap-3 sm:grid-cols-2 xl:grid-cols-4">
            {ALL_ARMS.map((armId: ArmId) => {
              const m = summary.overall[armId];
              const meta = ARM_META[armId];
              return (
                <article
                  key={armId}
                  className="flex min-w-0 flex-col gap-2.5 rounded-md border border-[#1E2633] bg-[#111620] p-3.5"
                >
                  <div className="flex items-center justify-between gap-2">
                    <div className="flex min-w-0 items-center gap-2">
                      <span
                        className="h-3 w-3 shrink-0 rounded-xs"
                        style={{ backgroundColor: meta.hex }}
                        aria-hidden="true"
                      />
                      <span className="truncate text-xs font-semibold text-[#E6ECF5]">
                        {meta.shortLabel} · {meta.code}
                      </span>
                    </div>
                  </div>

                  <p className="text-[11px] text-[#A3B1C6]">{meta.description}</p>

                  <div className="grid grid-cols-2 gap-2 border-t border-[#1E2633] pt-2">
                    <div>
                      <div className="text-[10px] uppercase tracking-wider text-[#8090A8]">
                        Overall Success
                      </div>
                      <div className="font-mono-tech mt-0.5 text-lg font-bold text-[#E6ECF5]">
                        {formatPct(m?.success_rate)}
                      </div>
                    </div>

                    <div>
                      <div className="text-[10px] uppercase tracking-wider text-[#8090A8]">
                        Trial 2+ 1st-Try
                      </div>
                      <div className="font-mono-tech mt-0.5 text-lg font-bold text-[#34D399]">
                        {formatPct(m?.trial2plus_first_try_rate)}
                      </div>
                    </div>

                    <div>
                      <div className="text-[10px] uppercase tracking-wider text-[#8090A8]">
                        Avg Steps
                      </div>
                      <div className="font-mono-tech mt-0.5 text-sm font-semibold text-[#A3B1C6]">
                        {m ? m.avg_steps.toFixed(2) : "—"}
                      </div>
                    </div>

                    <div>
                      <div className="text-[10px] uppercase tracking-wider text-[#8090A8]">
                        Safety Violations
                      </div>
                      <div className="font-mono-tech mt-0.5 inline-flex items-center gap-1 text-sm font-semibold text-[#34D399]">
                        <ShieldCheck className="h-3.5 w-3.5" aria-hidden="true" />
                        {m?.safety_violations ?? 0}
                      </div>
                    </div>
                  </div>
                </article>
              );
            })}
          </div>

          {/* 2. Okabe-Ito Grouped Bar SVG Chart + Legend */}
          <div className="rounded-md border border-[#1E2633] bg-[#111620] p-3.5">
            <div className="mb-3 flex flex-wrap items-center justify-between gap-2">
              <div>
                <h3 className="text-xs font-semibold tracking-wide text-[#E6ECF5]">
                  Scenario-by-Scenario Comparison (Okabe-Ito Colorblind-Safe Palette)
                </h3>
                <p className="text-[11px] text-[#8090A8]">
                  Direct value labels shown above every bar; full numeric table below.
                </p>
              </div>

              <div className="flex items-center gap-1" role="group" aria-label="Chart metric selector">
                <button
                  type="button"
                  aria-pressed={metric === "success_rate"}
                  onClick={() => setMetric("success_rate")}
                  className={`min-h-[34px] rounded border px-2.5 py-1 text-xs font-medium transition-colors ${
                    metric === "success_rate"
                      ? "border-[#22D3EE]/70 bg-[#161D2A] text-[#22D3EE]"
                      : "border-[#1E2633] bg-[#0A0D12] text-[#A3B1C6] hover:text-[#E6ECF5]"
                  }`}
                >
                  Success Rate (%)
                </button>
                <button
                  type="button"
                  aria-pressed={metric === "avg_steps"}
                  onClick={() => setMetric("avg_steps")}
                  className={`min-h-[34px] rounded border px-2.5 py-1 text-xs font-medium transition-colors ${
                    metric === "avg_steps"
                      ? "border-[#22D3EE]/70 bg-[#161D2A] text-[#22D3EE]"
                      : "border-[#1E2633] bg-[#0A0D12] text-[#A3B1C6] hover:text-[#E6ECF5]"
                  }`}
                >
                  Avg Steps
                </button>
              </div>
            </div>

            {/* Explicit Legend */}
            <div className="mb-2.5 flex flex-wrap items-center gap-3 text-xs">
              {ALL_ARMS.map((armId) => (
                <div key={armId} className="flex items-center gap-1.5">
                  <span
                    className="h-2.5 w-2.5 rounded-xs"
                    style={{ backgroundColor: ARM_META[armId].hex }}
                    aria-hidden="true"
                  />
                  <span className="font-mono-tech text-[11px] text-[#E6ECF5]">
                    {ARM_META[armId].shortLabel} ({ARM_META[armId].code})
                  </span>
                </div>
              ))}
            </div>

            <GroupedBarChart summary={summary} metric={metric} />
          </div>

          {/* 3. Trial 1 vs Trial 2+ Cross-Trial Memory Comparison */}
          <div className="rounded-md border border-[#1E2633] bg-[#111620] p-3.5">
            <h3 className="text-xs font-semibold tracking-wide text-[#E6ECF5]">
              Trial 1 vs Trial 2+ First-Try Comparison (Memory Reuse Proof)
            </h3>
            <p className="mt-0.5 text-[11px] text-[#A3B1C6]">
              Arm 1 recovers in-episode via REFLECT but repeats Trial 1 mistakes on Trial 2+. Arms
              2 &amp; 3 retrieve patches from sqlite-vec and succeed on the first try.
            </p>

            <div className="mt-3 grid grid-cols-1 gap-2.5 sm:grid-cols-2 lg:grid-cols-4">
              {ALL_ARMS.map((armId) => {
                const m = summary.overall[armId];
                const overallPct = Math.round((m?.success_rate ?? 0) * 100);
                const trial2Pct = Math.round((m?.trial2plus_first_try_rate ?? 0) * 100);
                return (
                  <div
                    key={armId}
                    className="rounded border border-[#1E2633] bg-[#0A0D12] p-2.5"
                  >
                    <div className="flex items-center justify-between text-xs">
                      <span className="font-semibold text-[#E6ECF5]">
                        {ARM_META[armId].shortLabel}
                      </span>
                      <span className="font-mono-tech text-[11px] text-[#8090A8]">
                        {m?.first_try_success_trial2_plus ?? 0}/{m?.trial2_plus_count ?? 0} T2+
                      </span>
                    </div>

                    <div className="mt-2 space-y-1.5">
                      <div>
                        <div className="flex justify-between text-[10px] text-[#A3B1C6]">
                          <span>All Trials Success</span>
                          <span className="font-mono-tech text-[#E6ECF5]">{overallPct}%</span>
                        </div>
                        <div className="mt-0.5 h-1.5 w-full rounded-full bg-[#161D2A]">
                          <div
                            className="h-full rounded-full"
                            style={{
                              width: `${overallPct}%`,
                              backgroundColor: ARM_META[armId].hex,
                            }}
                          />
                        </div>
                      </div>

                      <div>
                        <div className="flex justify-between text-[10px] text-[#A3B1C6]">
                          <span>Trial 2+ 1st-Try</span>
                          <span className="font-mono-tech text-[#34D399]">{trial2Pct}%</span>
                        </div>
                        <div className="mt-0.5 h-1.5 w-full rounded-full bg-[#161D2A]">
                          <div
                            className="h-full rounded-full bg-[#10B981]"
                            style={{ width: `${trial2Pct}%` }}
                          />
                        </div>
                      </div>
                    </div>
                  </div>
                );
              })}
            </div>
          </div>

          {/* 4. Accessible Data Table + Artifact Links */}
          <div className="rounded-md border border-[#1E2633] bg-[#111620] p-3.5">
            <div className="mb-2.5 flex flex-wrap items-center justify-between gap-2">
              <h3 className="text-xs font-semibold tracking-wide text-[#E6ECF5]">
                Complete Ablation Metrics Table
              </h3>

              <div className="flex flex-wrap items-center gap-2">
                {ablation.artifact_urls.summary_json ? (
                  <a
                    href={ablation.artifact_urls.summary_json}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 rounded border border-[#1E2633] bg-[#0A0D12] px-2 py-1 text-[11px] text-[#22D3EE] hover:border-[#22D3EE]/50"
                  >
                    summary.json
                    <ExternalLink className="h-3 w-3" aria-hidden="true" />
                  </a>
                ) : null}
                {ablation.artifact_urls.metrics_csv ? (
                  <a
                    href={ablation.artifact_urls.metrics_csv}
                    target="_blank"
                    rel="noreferrer"
                    className="inline-flex items-center gap-1 rounded border border-[#1E2633] bg-[#0A0D12] px-2 py-1 text-[11px] text-[#22D3EE] hover:border-[#22D3EE]/50"
                  >
                    metrics.csv
                    <ExternalLink className="h-3 w-3" aria-hidden="true" />
                  </a>
                ) : null}
              </div>
            </div>

            <div className="overflow-x-auto">
              <table className="w-full min-w-[600px] border-collapse text-xs">
                <thead>
                  <tr className="border-b border-[#1E2633] text-[#A3B1C6]">
                    <th scope="col" className="py-2 pe-3 text-start font-medium">
                      Scenario
                    </th>
                    {ALL_ARMS.map((armId) => (
                      <th
                        key={armId}
                        scope="col"
                        className="px-2 py-2 text-end font-mono-tech font-medium"
                      >
                        {ARM_META[armId].shortLabel} (Succ / Steps)
                      </th>
                    ))}
                  </tr>
                </thead>
                <tbody className="divide-y divide-[#1E2633]/70">
                  {summary.scenarios.map((sc) => {
                    const row = summary.per_scenario[sc];
                    if (!row) return null;
                    return (
                      <tr key={sc} className="hover:bg-[#161D2A]/60">
                        <th scope="row" className="py-2 pe-3 text-start font-medium text-[#E6ECF5]">
                          {sc in SCENARIO_LABELS
                            ? SCENARIO_LABELS[sc as ScenarioName]
                            : sc}
                        </th>
                        {ALL_ARMS.map((armId) => (
                          <td
                            key={armId}
                            className="font-mono-tech px-2 py-2 text-end text-[#E6ECF5]"
                          >
                            {formatPct(row[armId]?.success_rate)}{" "}
                            <span className="text-[#8090A8]">
                              / {row[armId]?.avg_steps.toFixed(1)}
                            </span>
                          </td>
                        ))}
                      </tr>
                    );
                  })}
                  <tr className="border-t-2 border-[#5A6D8A] bg-[#0A0D12] font-semibold">
                    <th scope="row" className="py-2.5 pe-3 text-start text-[#22D3EE]">
                      OVERALL
                    </th>
                    {ALL_ARMS.map((armId) => (
                      <td
                        key={armId}
                        className="font-mono-tech px-2 py-2.5 text-end text-[#E6ECF5]"
                      >
                        {formatPct(summary.overall[armId]?.success_rate)}{" "}
                        <span className="text-[#A3B1C6]">
                          / {summary.overall[armId]?.avg_steps.toFixed(2)}
                        </span>
                      </td>
                    ))}
                  </tr>
                </tbody>
              </table>
            </div>
          </div>
        </>
      )}
    </section>
  );
}
