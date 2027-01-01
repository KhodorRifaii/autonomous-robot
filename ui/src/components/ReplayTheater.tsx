import { useCallback, useEffect, useRef, useState } from "react";
import {
  AlertCircle,
  CheckCircle2,
  Film,
  Pause,
  Play,
  RotateCcw,
  ShieldCheck,
  Sparkles,
} from "lucide-react";
import type { ReplayBundle, ReplaySyncSnapshot } from "../types/studio";

interface ReplayCatalogEntry {
  id: string;
  title: string;
  shortLabel: string;
  tag: string;
  jsonUrl: string;
  fallbackVideoUrl: string;
  highlight: string;
}

const FLAGSHIP_REPLAYS: readonly ReplayCatalogEntry[] = [
  {
    id: "reflect_split",
    title: "Baseline FAIL vs REFLECT",
    shortLabel: "A/B Split Proof",
    tag: "0%→100%",
    jsonUrl: "./replays/reflect_split.json",
    fallbackVideoUrl: "./replays/reflect_split.mp4",
    highlight: "1 Memory Hit · 4→3 steps",
  },
  {
    id: "tower",
    title: "3-Cube Vertical Tower",
    shortLabel: "3-Cube Tower",
    tag: "7 Steps",
    jsonUrl: "./replays/tower.json",
    fallbackVideoUrl: "./replays/tower.mp4",
    highlight: "Arch cleared · 0 violations",
  },
  {
    id: "shove_recovery",
    title: "Mid-Reach Shove Recovery",
    shortLabel: "Shove Recovery",
    tag: "7.1 cm",
    jsonUrl: "./replays/shove_recovery.json",
    fallbackVideoUrl: "./replays/shove_recovery.mp4",
    highlight: "Re-localized mid-reach",
  },
];

const OPTIONAL_VLM_ENTRY: ReplayCatalogEntry = {
  id: "vlm_live",
  title: "Live Gemini VLM",
  shortLabel: "Gemini VLM",
  tag: "Live Brain",
  jsonUrl: "./replays/vlm_live.json",
  fallbackVideoUrl: "./replays/vlm_live.mp4",
  highlight: "Recorded multimodal run",
};

const SAFE_VIDEO_FILE_RE = /^[A-Za-z0-9][A-Za-z0-9._-]{0,127}\.mp4$/;

// Module-level cached probe so tab/view switches never re-fetch a 404
let cachedVlmProbePromise: Promise<ReplayBundle | null> | null = null;

function probeOptionalVlmOnce(): Promise<ReplayBundle | null> {
  if (cachedVlmProbePromise) return cachedVlmProbePromise;
  cachedVlmProbePromise = (async () => {
    try {
      const res = await fetch(OPTIONAL_VLM_ENTRY.jsonUrl);
      if (!res.ok) return null;
      const ct = res.headers.get("content-type") ?? "";
      if (!ct.includes("application/json")) return null;
      const parsed = (await res.json()) as ReplayBundle;
      if (
        parsed &&
        Array.isArray(parsed.timeline) &&
        typeof parsed.video_file === "string" &&
        SAFE_VIDEO_FILE_RE.test(parsed.video_file)
      ) {
        return parsed;
      }
      return null;
    } catch {
      return null;
    }
  })();
  return cachedVlmProbePromise;
}

function resolveVideoSrc(bundle: ReplayBundle | null, fallbackUrl: string): string {
  if (bundle?.video_file && SAFE_VIDEO_FILE_RE.test(bundle.video_file)) {
    return `./replays/${bundle.video_file}`;
  }
  return fallbackUrl;
}

export function buildReplaySnapshot(
  bundle: ReplayBundle,
  currentTime: number,
  isPlaying: boolean,
): ReplaySyncSnapshot {
  const safeTimeline = bundle.timeline;
  let activeIdx = 0;
  for (let i = 0; i < safeTimeline.length; i += 1) {
    if (safeTimeline[i].t_s <= currentTime + 0.005) {
      activeIdx = i;
    } else {
      break;
    }
  }
  const activeEvent = safeTimeline[activeIdx] ?? {
    t_s: 0,
    step_index: 0,
    stage_label: "Replay Loaded",
    phase: "PLAN" as const,
    skill_call: "standby()",
    verifier_signal: "ok",
    memory_hit: false,
    reflect_diagnosis: null,
    safety_force_n: 5.0,
    violations_total: 0,
  };
  const seenEvents = safeTimeline.slice(0, activeIdx + 1);
  let latestDiagnosisEvent: ReplaySyncSnapshot["latestDiagnosisEvent"] = null;
  let hasMemoryHit = false;
  let hasPerturbOrFail = false;
  let hasReflect = false;
  for (const ev of seenEvents) {
    if (ev.reflect_diagnosis) latestDiagnosisEvent = ev;
    if (ev.memory_hit || ev.phase === "MEMORY_HIT") hasMemoryHit = true;
    if (ev.phase === "FAIL" || ev.phase === "PERTURB") hasPerturbOrFail = true;
    if (ev.phase === "REFLECT") hasReflect = true;
  }

  return {
    bundle,
    currentTime,
    activeIdx,
    activeEvent,
    seenEvents,
    latestDiagnosisEvent,
    hasMemoryHit,
    hasPerturbOrFail,
    hasReflect,
    isPlaying,
  };
}

function readInitialReplayId(): string {
  try {
    const param = new URLSearchParams(window.location.search).get("replay");
    if (
      param &&
      (param === OPTIONAL_VLM_ENTRY.id || FLAGSHIP_REPLAYS.some((r) => r.id === param))
    ) {
      return param;
    }
  } catch {
    // ignore URL errors
  }
  return "reflect_split";
}

function usePrefersReducedMotion(): boolean {
  const [reduced, setReduced] = useState<boolean>(() => {
    if (typeof window === "undefined") return false;
    return window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  });

  useEffect(() => {
    if (typeof window === "undefined") return;
    const mq = window.matchMedia("(prefers-reduced-motion: reduce)");
    const onChange = (e: MediaQueryListEvent) => setReduced(e.matches);
    mq.addEventListener("change", onChange);
    return () => mq.removeEventListener("change", onChange);
  }, []);

  return reduced;
}

interface ReplayTheaterProps {
  onSyncChange: (snapshot: ReplaySyncSnapshot | null) => void;
}

export function ReplayTheater({ onSyncChange }: ReplayTheaterProps) {
  const prefersReducedMotion = usePrefersReducedMotion();
  const [catalog, setCatalog] = useState<ReplayCatalogEntry[]>([...FLAGSHIP_REPLAYS]);
  const [selectedId, setSelectedId] = useState<string>(readInitialReplayId);
  const [bundleCache, setBundleCache] = useState<Record<string, ReplayBundle>>({});
  const [loading, setLoading] = useState<boolean>(true);
  const [bundleError, setBundleError] = useState<string | null>(null);
  const [videoError, setVideoError] = useState<boolean>(false);
  const [isPlaying, setIsPlaying] = useState<boolean>(false);
  const [retryCount, setRetryCount] = useState<number>(0);

  const videoRef = useRef<HTMLVideoElement | null>(null);
  const currentEntry = catalog.find((c) => c.id === selectedId) ?? catalog[0];
  const activeBundle = bundleCache[currentEntry.id] ?? null;
  const videoSrc = resolveVideoSrc(activeBundle, currentEntry.fallbackVideoUrl);

  // Quietly probe optional live VLM replay bundle once per page load
  useEffect(() => {
    let cancelled = false;

    void probeOptionalVlmOnce().then((parsed) => {
      if (cancelled) return;
      if (parsed) {
        setBundleCache((prev) => ({ ...prev, [OPTIONAL_VLM_ENTRY.id]: parsed }));
        setCatalog((prev) =>
          prev.some((entry) => entry.id === OPTIONAL_VLM_ENTRY.id)
            ? prev
            : [
                ...prev,
                {
                  ...OPTIONAL_VLM_ENTRY,
                  title: parsed.title || OPTIONAL_VLM_ENTRY.title,
                },
              ],
        );
      } else {
        setSelectedId((prev) => (prev === OPTIONAL_VLM_ENTRY.id ? "reflect_split" : prev));
      }
    });

    return () => {
      cancelled = true;
    };
  }, []);

  // Load selected replay JSON bundle
  useEffect(() => {
    let cancelled = false;
    const ac = new AbortController();
    const cached = bundleCache[currentEntry.id];

    if (cached) {
      setLoading(false);
      setBundleError(null);
      setVideoError(false);
      onSyncChange(buildReplaySnapshot(cached, 0, !prefersReducedMotion));
      return () => {
        cancelled = true;
        ac.abort();
      };
    }

    onSyncChange(null);
    setLoading(true);
    setBundleError(null);
    setVideoError(false);

    async function loadBundle() {
      try {
        const res = await fetch(currentEntry.jsonUrl, { signal: ac.signal });
        if (!res.ok) {
          throw new Error(`Replay metadata returned HTTP ${res.status}`);
        }
        const data = (await res.json()) as ReplayBundle;
        if (!data || !Array.isArray(data.timeline)) {
          throw new Error("Invalid replay timeline schema");
        }
        if (!cancelled) {
          setBundleCache((prev) => ({ ...prev, [currentEntry.id]: data }));
          setLoading(false);
          onSyncChange(buildReplaySnapshot(data, 0, !prefersReducedMotion));
        }
      } catch (err) {
        if (cancelled || ac.signal.aborted) return;
        setLoading(false);
        setBundleError(
          err instanceof Error ? err.message : "Could not load recorded replay metadata.",
        );
        onSyncChange(null);
      }
    }

    void loadBundle();
    return () => {
      cancelled = true;
      ac.abort();
    };
    // bundleCache intentionally checked per selectedId change / retryCount
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [currentEntry.id, currentEntry.jsonUrl, retryCount]);

  // Honor reduced motion when switching clips or toggling OS setting
  useEffect(() => {
    const vid = videoRef.current;
    if (!vid) return;
    if (prefersReducedMotion) {
      vid.pause();
      setIsPlaying(false);
    } else {
      const attempt = vid.play();
      if (attempt && typeof attempt.catch === "function") {
        attempt.catch(() => {
          setIsPlaying(false);
        });
      }
    }
  }, [prefersReducedMotion, videoSrc]);

  // Cleanup replay sync on unmount
  useEffect(() => {
    return () => {
      onSyncChange(null);
    };
  }, [onSyncChange]);

  const emitSync = useCallback(
    (timeS: number, playing: boolean) => {
      if (!activeBundle) return;
      onSyncChange(buildReplaySnapshot(activeBundle, timeS, playing));
    },
    [activeBundle, onSyncChange],
  );

  const handleSelectReplay = (id: string) => {
    if (id === selectedId) return;
    setSelectedId(id);
    setVideoError(false);
    try {
      const url = new URL(window.location.href);
      url.searchParams.set("replay", id);
      window.history.replaceState({}, "", url.toString());
    } catch {
      // ignore history errors
    }
  };

  const handleTogglePlay = () => {
    const vid = videoRef.current;
    if (!vid) return;
    if (vid.paused) {
      void vid.play().catch(() => setIsPlaying(false));
    } else {
      vid.pause();
    }
  };

  const handleRestart = () => {
    const vid = videoRef.current;
    if (!vid) return;
    vid.currentTime = 0;
    emitSync(0, !vid.paused);
    if (!prefersReducedMotion && vid.paused) {
      void vid.play().catch(() => setIsPlaying(false));
    }
  };

  return (
    <div className="flex min-w-0 flex-col gap-3">
      {/* 1-Click Flagship Showcase Selector Cards */}
      <div
        role="group"
        aria-label="Flagship MuJoCo replay recordings"
        className={`grid min-w-0 grid-cols-1 gap-2 ${
          catalog.length >= 4 ? "sm:grid-cols-2 xl:grid-cols-4" : "sm:grid-cols-3"
        }`}
      >
        {catalog.map((item) => {
          const isSelected = item.id === currentEntry.id;
          return (
            <button
              key={item.id}
              type="button"
              aria-pressed={isSelected}
              onClick={() => handleSelectReplay(item.id)}
              className={`flex min-h-[56px] min-w-0 flex-col items-start justify-between gap-1 rounded-md border p-2.5 text-start transition-colors ${
                isSelected
                  ? "border-[#22D3EE]/80 bg-[#161D2A] text-[#E6ECF5]"
                  : "border-[#1E2633] bg-[#111620] text-[#A3B1C6] hover:border-[#5A6D8A] hover:text-[#E6ECF5]"
              }`}
            >
              <div className="flex w-full min-w-0 items-center justify-between gap-1.5">
                <span className="min-w-0 text-xs font-semibold leading-tight">{item.title}</span>
                <span
                  className={`font-mono-tech shrink-0 rounded px-1.5 py-0.5 text-[10px] font-semibold ${
                    isSelected
                      ? "bg-[#22D3EE]/15 text-[#22D3EE]"
                      : "bg-[#0A0D12] text-[#A3B1C6]"
                  }`}
                >
                  {item.tag}
                </span>
              </div>
              <span className="font-mono-tech text-[10px] text-[#8090A8]">
                {item.highlight}
              </span>
            </button>
          );
        })}
      </div>

      {/* Real HD MuJoCo Video Stage */}
      <div className="overflow-hidden rounded-md border border-[#1E2633] bg-[#0B1017]">
        {/* Crisp top telemetry chrome bar ABOVE video — zero overlap with baked-in video headers */}
        <div className="flex flex-wrap items-center justify-between gap-1.5 border-b border-[#1E2633] bg-[#111620] px-3 py-1.5">
          <div className="flex flex-wrap items-center gap-1.5">
            <span className="font-mono-tech inline-flex items-center gap-1.5 rounded border border-[#22D3EE]/45 bg-[#22D3EE]/10 px-2 py-0.5 text-[10px] font-medium text-[#22D3EE]">
              <Film className="h-3 w-3 shrink-0" aria-hidden="true" />
              HD MUJOCO REPLAY
            </span>
            {activeBundle ? (
              <span className="font-mono-tech rounded border border-[#1E2633] bg-[#0A0D12] px-2 py-0.5 text-[10px] text-[#A3B1C6]">
                {activeBundle.fps} fps · {activeBundle.duration_s.toFixed(1)}s
              </span>
            ) : null}
          </div>

          {activeBundle ? (
            <span
              className={`font-mono-tech inline-flex items-center gap-1 rounded border px-2 py-0.5 text-[10px] font-semibold ${
                activeBundle.task_success && activeBundle.violations_total === 0
                  ? "border-[#10B981]/45 bg-[#10B981]/10 text-[#34D399]"
                  : "border-[#F59E0B]/45 bg-[#F59E0B]/10 text-[#FBBF24]"
              }`}
            >
              {activeBundle.task_success && activeBundle.violations_total === 0 ? (
                <>
                  <CheckCircle2 className="h-3 w-3 shrink-0" aria-hidden="true" />
                  RUN RESULT: PASS · 0 VIOL.
                </>
              ) : (
                <>
                  <ShieldCheck className="h-3 w-3 shrink-0" aria-hidden="true" />
                  {activeBundle.violations_total} VIOL.
                </>
              )}
            </span>
          ) : null}
        </div>

        <div className="relative aspect-[4/3] w-full bg-[#0A0D12]">
          {videoError ? (
            <div className="flex h-full w-full flex-col items-center justify-center gap-3 px-6 text-center">
              <AlertCircle className="h-8 w-8 text-[#FBBF24]" aria-hidden="true" />
              <div className="max-w-sm">
                <p className="text-sm font-semibold text-[#E6ECF5]">
                  Replay video stream unavailable
                </p>
                <p className="mt-1 text-xs leading-relaxed text-[#A3B1C6]">
                  Could not load <code className="font-mono-tech text-[#22D3EE]">{videoSrc}</code>.
                  Check that the MP4 asset is present in <code className="font-mono-tech">replays/</code>.
                </p>
              </div>
              <button
                type="button"
                onClick={() => {
                  setVideoError(false);
                  setRetryCount((n) => n + 1);
                }}
                className="inline-flex min-h-[44px] items-center gap-1.5 rounded border border-[#5A6D8A] bg-[#161D2A] px-3 py-1.5 text-xs font-medium text-[#E6ECF5] hover:border-[#22D3EE] sm:min-h-[36px]"
              >
                <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
                Retry Video
              </button>
            </div>
          ) : (
            <video
              key={videoSrc}
              ref={videoRef}
              src={videoSrc}
              autoPlay={!prefersReducedMotion}
              muted
              loop
              playsInline
              controls
              preload="auto"
              width={640}
              height={480}
              aria-label={`${currentEntry.title} — recorded HD MuJoCo simulation`}
              className="h-full w-full bg-[#0A0D12] object-contain"
              onLoadedMetadata={(e) => {
                emitSync(e.currentTarget.currentTime, !e.currentTarget.paused);
              }}
              onTimeUpdate={(e) => {
                emitSync(e.currentTarget.currentTime, !e.currentTarget.paused);
              }}
              onSeeked={(e) => {
                emitSync(e.currentTarget.currentTime, !e.currentTarget.paused);
              }}
              onPlay={(e) => {
                setIsPlaying(true);
                emitSync(e.currentTarget.currentTime, true);
              }}
              onPause={(e) => {
                setIsPlaying(false);
                emitSync(e.currentTarget.currentTime, false);
              }}
              onError={() => setVideoError(true)}
            />
          )}
        </div>

        {/* Metadata & Playback Strip */}
        <div className="flex flex-wrap items-center justify-between gap-2.5 border-t border-[#1E2633] bg-[#111620] px-3 py-2.5">
          <div className="min-w-0 flex-1">
            <div className="flex flex-wrap items-center gap-2">
              <h3 className="text-xs font-semibold text-[#E6ECF5] sm:text-sm">
                {activeBundle?.title ?? currentEntry.title}
              </h3>
              {activeBundle?.id === "reflect_split" ? (
                <span className="font-mono-tech inline-flex items-center gap-1 rounded border border-[#22D3EE]/35 bg-[#22D3EE]/10 px-1.5 py-0.5 text-[10px] text-[#22D3EE]">
                  <Sparkles className="h-2.5 w-2.5" aria-hidden="true" />
                  Split-Screen Proof
                </span>
              ) : null}
            </div>
            <p className="mt-0.5 break-words text-xs leading-relaxed text-[#A3B1C6]">
              {activeBundle?.subtitle ??
                (loading
                  ? "Loading synchronized timeline telemetry…"
                  : bundleError ?? "Recorded MuJoCo physics episode with synchronized HUD.")}
            </p>
          </div>

          <div className="flex shrink-0 items-center gap-1.5">
            <button
              type="button"
              onClick={handleTogglePlay}
              disabled={videoError}
              className="inline-flex min-h-[44px] items-center gap-1.5 rounded border border-[#22D3EE]/60 bg-[#22D3EE]/12 px-3 py-1.5 text-xs font-semibold text-[#22D3EE] transition-colors hover:bg-[#22D3EE]/22 disabled:cursor-not-allowed disabled:opacity-50 sm:min-h-[38px]"
            >
              {isPlaying ? (
                <>
                  <Pause className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Pause</span>
                </>
              ) : (
                <>
                  <Play className="h-3.5 w-3.5" aria-hidden="true" />
                  <span>Play</span>
                </>
              )}
            </button>
            <button
              type="button"
              onClick={handleRestart}
              disabled={videoError}
              aria-label="Restart replay from 0 seconds"
              className="inline-flex min-h-[44px] min-w-[44px] items-center justify-center rounded border border-[#5A6D8A] bg-[#0A0D12] px-2.5 py-1.5 text-xs text-[#E6ECF5] transition-colors hover:border-[#22D3EE]/60 hover:text-[#22D3EE] disabled:cursor-not-allowed disabled:opacity-50 sm:min-h-[38px] sm:min-w-[38px]"
            >
              <RotateCcw className="h-3.5 w-3.5" aria-hidden="true" />
            </button>
          </div>
        </div>

        {prefersReducedMotion ? (
          <div className="border-t border-[#1E2633] bg-[#0A0D12] px-3 py-1.5 text-[11px] text-[#A3B1C6]">
            Autoplay paused because reduced motion is enabled. Press Play or scrub the video timeline to inspect frames.
          </div>
        ) : null}

        {bundleError ? (
          <div
            role="alert"
            className="flex flex-wrap items-center justify-between gap-2 border-t border-[#F59E0B]/40 bg-[#F59E0B]/10 px-3 py-2 text-xs text-[#FCD34D]"
          >
            <span>Timeline sync unavailable: {bundleError}</span>
            <button
              type="button"
              onClick={() => setRetryCount((n) => n + 1)}
              className="min-h-[34px] rounded border border-[#F59E0B]/50 bg-[#0A0D12] px-2.5 py-1 text-xs font-medium text-[#FCD34D] hover:bg-[#F59E0B]/20"
            >
              Retry Metadata
            </button>
          </div>
        ) : null}
      </div>
    </div>
  );
}
