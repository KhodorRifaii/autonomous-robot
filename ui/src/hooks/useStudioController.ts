import { useCallback, useEffect, useRef, useState } from "react";
import {
  applyDemoPerturbation,
  buildDemoExecutionPlan,
  createDemoState,
  DEMO_ABLATION_SUMMARY,
  deriveSceneGraph,
} from "../data/demoSimulation";
import {
  ApiError,
  getLiveWebSocketUrl,
  parseLiveWsMessage,
  studioApi,
} from "../services/studioClient";
import type {
  AblationResponse,
  ArmId,
  CameraName,
  DestinationName,
  HealthResponse,
  MemoryItem,
  PerturbKind,
  ScenarioName,
  SceneObjectState,
  StateResponse,
  TargetObjectName,
  Vec3,
} from "../types/studio";

export type StudioView = "mission" | "memory" | "ablation";
export type ConnectionMode = "connecting" | "live" | "demo";
export type WsStatus = "disconnected" | "connecting" | "connected" | "reconnecting";

function readInitialView(): StudioView {
  try {
    const param = new URLSearchParams(window.location.search).get("view");
    if (param === "memory" || param === "ablation" || param === "mission") {
      return param;
    }
  } catch {
    // ignore URL read errors
  }
  return "mission";
}

export function useStudioController() {
  const [activeView, setActiveViewState] = useState<StudioView>(readInitialView);
  const [mode, setMode] = useState<ConnectionMode>("connecting");
  const [wsStatus, setWsStatus] = useState<WsStatus>("disconnected");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [studioState, setStudioState] = useState<StateResponse>(() => createDemoState());
  const [busy, setBusy] = useState<boolean>(false);
  const [errorBanner, setErrorBanner] = useState<string | null>(null);
  const [statusMessage, setStatusMessage] = useState<string>("Probing FastAPI telemetry server…");

  // Memory bank state
  const [memoryPatches, setMemoryPatches] = useState<MemoryItem[]>([]);
  const [memoryQuery, setMemoryQuery] = useState<string>("");
  const [memoryLoading, setMemoryLoading] = useState<boolean>(false);

  // Ablation lab state
  const [ablation, setAblation] = useState<AblationResponse>({
    available: true,
    summary: DEMO_ABLATION_SUMMARY,
    artifact_urls: {},
  });
  const [ablationRunning, setAblationRunning] = useState<boolean>(false);

  // Demo-mode local memory bank (starts empty before Trial 1 failure so empty state is real)
  const demoMemoryRef = useRef<MemoryItem[]>([]);
  const demoTimersRef = useRef<number[]>([]);
  const modeRef = useRef<ConnectionMode>(mode);
  const wsRef = useRef<WebSocket | null>(null);
  const wsRetryRef = useRef<number>(0);
  const wsReconnectTimerRef = useRef<number | null>(null);
  const unmountedRef = useRef<boolean>(false);

  useEffect(() => {
    modeRef.current = mode;
  }, [mode]);

  const clearDemoTimers = useCallback(() => {
    for (const id of demoTimersRef.current) {
      window.clearTimeout(id);
    }
    demoTimersRef.current = [];
  }, []);

  const setActiveView = useCallback((next: StudioView) => {
    setActiveViewState(next);
    try {
      const url = new URL(window.location.href);
      url.searchParams.set("view", next);
      window.history.replaceState({}, "", url.toString());
    } catch {
      // ignore history errors
    }
  }, []);

  const filterDemoMemory = useCallback((q: string): MemoryItem[] => {
    const trimmed = q.trim().toLowerCase();
    const list = demoMemoryRef.current;
    if (!trimmed) return [...list];
    return list.filter(
      (item) =>
        item.scenario.toLowerCase().includes(trimmed) ||
        item.patch_id.toLowerCase().includes(trimmed) ||
        item.verifier_signal.toLowerCase().includes(trimmed) ||
        item.root_cause.toLowerCase().includes(trimmed),
    );
  }, []);

  const refreshMemory = useCallback(
    async (queryOverride?: string) => {
      const q = queryOverride !== undefined ? queryOverride : memoryQuery;
      if (mode !== "live") {
        setMemoryPatches(filterDemoMemory(q));
        return;
      }
      setMemoryLoading(true);
      try {
        const res = await studioApi.memory(q);
        if (!unmountedRef.current) {
          setMemoryPatches(res.patches);
        }
      } catch (err) {
        if (!unmountedRef.current) {
          const msg = err instanceof ApiError ? err.detail : "Failed to query episodic memory.";
          setErrorBanner(msg);
        }
      } finally {
        if (!unmountedRef.current) {
          setMemoryLoading(false);
        }
      }
    },
    [filterDemoMemory, memoryQuery, mode],
  );

  const connectWebSocket = useCallback(() => {
    if (unmountedRef.current) return;
    if (
      wsRef.current &&
      (wsRef.current.readyState === WebSocket.OPEN ||
        wsRef.current.readyState === WebSocket.CONNECTING)
    ) {
      return;
    }

    setWsStatus(wsRetryRef.current === 0 ? "connecting" : "reconnecting");
    let socket: WebSocket;
    try {
      socket = new WebSocket(getLiveWebSocketUrl());
    } catch {
      setWsStatus("disconnected");
      return;
    }

    wsRef.current = socket;

    socket.onopen = () => {
      if (unmountedRef.current) return;
      wsRetryRef.current = 0;
      setWsStatus("connected");
      modeRef.current = "live";
      setMode("live");
      setStatusMessage("Connected to live FastAPI telemetry stream.");
    };

    socket.onmessage = (event) => {
      if (unmountedRef.current || typeof event.data !== "string") return;
      const msg = parseLiveWsMessage(event.data);
      if (!msg) return;

      if (msg.type === "state") {
        setStudioState(msg.payload);
        setBusy(msg.payload.running);
      } else if (msg.type === "step") {
        setStudioState((prev) => ({
          ...prev,
          steps: [...prev.steps, msg.payload],
          last_diagnosis: msg.payload.diagnosis ?? prev.last_diagnosis,
        }));
      } else if (msg.type === "frame") {
        const frameB64 = typeof msg.payload === "string" ? msg.payload : msg.payload.frame_b64;
        if (frameB64) {
          setStudioState((prev) => ({ ...prev, frame_b64: frameB64 }));
        }
      } else if (msg.type === "done") {
        if (msg.payload.state) {
          setStudioState(msg.payload.state);
        }
        setBusy(false);
        setStatusMessage(
          msg.payload.task_success
            ? "Mission completed successfully."
            : "Mission finished without goal completion.",
        );
      } else if (msg.type === "error") {
        const detail =
          typeof msg.payload === "string"
            ? msg.payload
            : msg.payload.detail ?? msg.payload.message ?? "Live stream reported an error.";
        setErrorBanner(detail);
        setBusy(false);
      }
    };

    socket.onclose = () => {
      if (unmountedRef.current) return;
      wsRef.current = null;
      const attempt = wsRetryRef.current;
      wsRetryRef.current = Math.min(attempt + 1, 5);
      const delayMs = Math.min(1000 * 2 ** attempt, 15000);
      setWsStatus("reconnecting");
      if (wsReconnectTimerRef.current !== null) {
        window.clearTimeout(wsReconnectTimerRef.current);
      }
      wsReconnectTimerRef.current = window.setTimeout(() => {
        wsReconnectTimerRef.current = null;
        if (!unmountedRef.current && modeRef.current === "live") {
          connectWebSocket();
        }
      }, delayMs);
    };

    socket.onerror = () => {
      // onclose handles reconnect backoff cleanly
    };
  }, []);

  // Initial backend probe on mount
  useEffect(() => {
    unmountedRef.current = false;
    const ac = new AbortController();

    async function probeBackend() {
      try {
        const healthData = await studioApi.health(ac.signal);
        if (unmountedRef.current) return;
        setHealth(healthData);
        modeRef.current = "live";
        setMode("live");
        setBusy(healthData.busy);

        const [stateRes, memRes, ablRes] = await Promise.allSettled([
          studioApi.state(ac.signal),
          studioApi.memory("", ac.signal),
          studioApi.ablation(ac.signal),
        ]);

        if (unmountedRef.current) return;
        if (stateRes.status === "fulfilled") {
          setStudioState(stateRes.value);
          setBusy(stateRes.value.running);
        }
        if (memRes.status === "fulfilled") {
          setMemoryPatches(memRes.value.patches);
        }
        if (ablRes.status === "fulfilled") {
          setAblation(ablRes.value);
        }
        setStatusMessage(`Connected to FastAPI backend v${healthData.version}.`);
        connectWebSocket();
      } catch {
        if (unmountedRef.current || ac.signal.aborted) return;
        modeRef.current = "demo";
        setMode("demo");
        setWsStatus("disconnected");
        setStudioState(createDemoState({ scenario: "blocking_obstacle", arm: "arm2" }));
        setMemoryPatches([]);
        setAblation({
          available: true,
          summary: DEMO_ABLATION_SUMMARY,
          artifact_urls: {},
        });
        setStatusMessage(
          "Backend offline on 127.0.0.1:8765. Interactive Demo Replay Mode is active.",
        );
      }
    }

    void probeBackend();

    return () => {
      unmountedRef.current = true;
      ac.abort();
      clearDemoTimers();
      if (wsReconnectTimerRef.current !== null) {
        window.clearTimeout(wsReconnectTimerRef.current);
      }
      if (wsRef.current) {
        wsRef.current.close();
        wsRef.current = null;
      }
    };
  }, [clearDemoTimers, connectWebSocket]);

  const isLocked = busy || studioState.running;

  const resetScene = useCallback(
    async (overrides?: {
      scenario?: ScenarioName;
      arm?: ArmId;
      camera?: CameraName;
      seed?: number;
      target_object?: TargetObjectName;
      destination?: DestinationName;
    }) => {
      if (isLocked) return;
      setErrorBanner(null);

      const nextScenario = overrides?.scenario ?? studioState.scenario;
      const nextArm = overrides?.arm ?? studioState.arm;
      const nextCamera = overrides?.camera ?? studioState.camera;
      const isSingleObjectScenario = nextScenario !== "multi_object_clutter";
      const nextTarget = isSingleObjectScenario
        ? "red_cube"
        : (overrides?.target_object ?? studioState.target_object);
      const fallbackDest: DestinationName =
        studioState.destination === "sort_zone" ? "sort_zone" : "bin";
      const nextDest: DestinationName = isSingleObjectScenario
        ? "bin"
        : (overrides?.destination ?? fallbackDest);
      const nextSeed = overrides?.seed ?? studioState.seed;

      if (mode === "live") {
        setBusy(true);
        try {
          const updated = await studioApi.reset({
            scenario: nextScenario,
            arm: nextArm,
            camera: nextCamera,
            seed: nextSeed,
            target_object: nextTarget,
            destination: nextDest,
          });
          setStudioState(updated);
          setStatusMessage(`Scene reset: ${nextScenario} (${nextArm}).`);
        } catch (err) {
          setErrorBanner(
            err instanceof ApiError
              ? `${err.status === 409 ? "Controller busy (409): " : ""}${err.detail}`
              : "Failed to reset scene.",
          );
        } finally {
          setBusy(false);
        }
        return;
      }

      clearDemoTimers();
      const matchingPatches =
        nextArm === "arm2" || nextArm === "arm3"
          ? demoMemoryRef.current.filter((p) => p.scenario === nextScenario)
          : [];
      const nextTrial =
        nextScenario === studioState.scenario && studioState.steps.length > 0
          ? studioState.trial + 1
          : 1;

      setStudioState(
        createDemoState({
          scenario: nextScenario,
          arm: nextArm,
          camera: nextCamera,
          seed: nextSeed,
          trial: nextTrial,
          target_object: nextTarget,
          destination: nextDest,
          retrieved_patches: matchingPatches,
        }),
      );
      setStatusMessage(
        `Demo scene ready: ${nextScenario} · ${nextArm} · Trial ${nextTrial}.`,
      );
    },
    [clearDemoTimers, isLocked, mode, studioState],
  );

  const switchCamera = useCallback(
    async (camera: CameraName) => {
      if (studioState.camera === camera) return;
      if (mode === "live" && !isLocked) {
        await resetScene({ camera });
      } else {
        setStudioState((prev) => ({ ...prev, camera }));
        setStatusMessage(`Camera switched to ${camera}.`);
      }
    },
    [isLocked, mode, resetScene, studioState.camera],
  );

  const submitCommand = useCallback(
    async (instruction: string) => {
      const cleaned = instruction.trim();
      if (!cleaned || isLocked) return;
      setErrorBanner(null);

      if (mode === "live") {
        setBusy(true);
        setStatusMessage(`Executing command: ${cleaned}`);
        try {
          const res = await studioApi.command({
            instruction: cleaned,
            arm: studioState.arm,
            scenario: studioState.scenario,
            max_steps: 10,
          });
          setStudioState(res.state);
          await refreshMemory();
          setStatusMessage(
            res.state.scene_state.goal.success
              ? "Command succeeded — goal reached."
              : "Command finished — inspect REFLECT timeline.",
          );
        } catch (err) {
          setErrorBanner(
            err instanceof ApiError
              ? err.status === 409
                ? `409 Conflict: ${err.detail}. Wait for the active episode to finish.`
                : `HTTP ${err.status}: ${err.detail}`
              : "Command failed to reach FastAPI backend.",
          );
        } finally {
          setBusy(false);
        }
        return;
      }

      // Interactive Demo Replay Mode execution
      clearDemoTimers();
      const baseState: StateResponse = {
        ...studioState,
        running: true,
        steps: [],
        last_diagnosis: null,
        scene_state: {
          ...studioState.scene_state,
          goal: {
            ...studioState.scene_state.goal,
            instruction: cleaned,
            success: false,
          },
        },
      };

      const { frames, retrieved } = buildDemoExecutionPlan(
        baseState,
        cleaned,
        demoMemoryRef.current,
      );

      setBusy(true);
      setStudioState({ ...baseState, retrieved_patches: retrieved });
      setStatusMessage(
        retrieved.length > 0
          ? `Demo Replay: Retrieved patch ${retrieved[0].patch_id} from episodic memory.`
          : `Demo Replay: Running ${studioState.arm} on ${studioState.scenario}…`,
      );

      const prefersReducedMotion =
        typeof window !== "undefined" &&
        window.matchMedia("(prefers-reduced-motion: reduce)").matches;
      const stepDelay = prefersReducedMotion ? 120 : 620;

      frames.forEach((frame, index) => {
        const timerId = window.setTimeout(() => {
          if (unmountedRef.current) return;

          if (frame.newPatch) {
            const existsIdx = demoMemoryRef.current.findIndex(
              (m) => m.patch_id === frame.newPatch!.patch_id,
            );
            if (existsIdx >= 0) {
              const existing = demoMemoryRef.current[existsIdx];
              demoMemoryRef.current[existsIdx] = {
                ...existing,
                uses: existing.uses + 1,
                updated_at: new Date().toISOString(),
              };
            } else {
              demoMemoryRef.current = [frame.newPatch, ...demoMemoryRef.current];
            }
            setMemoryPatches(filterDemoMemory(memoryQuery));
          } else if (retrieved.length > 0 && index === frames.length - 1 && frame.taskSuccess) {
            const patchId = retrieved[0].patch_id;
            demoMemoryRef.current = demoMemoryRef.current.map((m) =>
              m.patch_id === patchId
                ? { ...m, uses: m.uses + 1, updated_at: new Date().toISOString() }
                : m,
            );
            setMemoryPatches(filterDemoMemory(memoryQuery));
          }

          setStudioState((prev) => {
            const nextObjects: Record<string, SceneObjectState> = {};
            for (const [k, v] of Object.entries(prev.scene_state.objects)) {
              nextObjects[k] = {
                ...v,
                pos_xyz: [...v.pos_xyz] as Vec3,
                contact_with: [...v.contact_with],
              };
            }

            if (frame.moveObstacleTo && nextObjects.obstacle) {
              nextObjects.obstacle.pos_xyz = [...frame.moveObstacleTo];
            }
            if (frame.moveTargetTo && nextObjects[prev.target_object]) {
              nextObjects[prev.target_object].pos_xyz = [...frame.moveTargetTo];
              nextObjects[prev.target_object].in_gripper =
                frame.holding === prev.target_object;
            }

            const nextStepNum = prev.scene_state.step + 1;
            const isLast = index === frames.length - 1;
            const nextScene = {
              ...prev.scene_state,
              step: nextStepNum,
              sim_steps: prev.scene_state.sim_steps + frame.step.steps_taken,
              objects: nextObjects,
              robot: {
                ...prev.scene_state.robot,
                ee_xyz: [...frame.ee_xyz] as Vec3,
                gripper_width: frame.gripper_width,
                holding: frame.holding,
                ee_force_norm: frame.ee_force_norm,
              },
              goal: {
                ...prev.scene_state.goal,
                success: Boolean(frame.taskSuccess),
              },
            };

            return {
              ...prev,
              running: !isLast,
              scene_state: nextScene,
              scene_graph: deriveSceneGraph(
                nextScene,
                prev.target_object,
                prev.destination === "sort_zone" ? "sort_zone" : "bin",
              ),
              safety: {
                ...prev.safety,
                ee_force_norm: frame.ee_force_norm,
                gripper_width: frame.gripper_width,
                holding: frame.holding,
                ee_xyz: [...frame.ee_xyz] as Vec3,
              },
              steps: [...prev.steps, frame.step],
              last_diagnosis: frame.step.diagnosis ?? prev.last_diagnosis,
            };
          });

          if (index === frames.length - 1) {
            setBusy(false);
            setStatusMessage(
              frame.taskSuccess
                ? "Demo Replay: Goal reached with 0 safety violations."
                : "Demo Replay: Episode ended in failure — inspect REFLECT diagnosis.",
            );
          }
        }, stepDelay * (index + 1));

        demoTimersRef.current.push(timerId);
      });
    },
    [clearDemoTimers, filterDemoMemory, isLocked, memoryQuery, mode, refreshMemory, studioState],
  );

  const triggerPerturb = useCallback(
    async (kind: PerturbKind) => {
      if (isLocked) return;
      setErrorBanner(null);

      if (mode === "live") {
        setBusy(true);
        try {
          const res = await studioApi.perturb({ kind });
          setStudioState(res.state);
          setStatusMessage(res.detail);
        } catch (err) {
          setErrorBanner(
            err instanceof ApiError
              ? `HTTP ${err.status}: ${err.detail}`
              : `Perturbation "${kind}" failed.`,
          );
        } finally {
          setBusy(false);
        }
        return;
      }

      const { state: next, detail } = applyDemoPerturbation(studioState, kind);
      setStudioState(next);
      setStatusMessage(detail);
    },
    [isLocked, mode, studioState],
  );

  const resetMemory = useCallback(async () => {
    if (isLocked) return;
    setErrorBanner(null);

    if (mode === "live") {
      setMemoryLoading(true);
      try {
        const res = await studioApi.resetMemory();
        setMemoryPatches([]);
        setStudioState((prev) => ({ ...prev, retrieved_patches: [] }));
        setStatusMessage(`Cleared ${res.cleared} episodic memory patches.`);
      } catch (err) {
        setErrorBanner(
          err instanceof ApiError ? err.detail : "Failed to reset episodic memory.",
        );
      } finally {
        setMemoryLoading(false);
      }
      return;
    }

    const cleared = demoMemoryRef.current.length;
    demoMemoryRef.current = [];
    setMemoryPatches([]);
    setStudioState((prev) => ({ ...prev, retrieved_patches: [], trial: 1 }));
    setStatusMessage(`Demo Replay: Cleared ${cleared} episodic memory patches.`);
  }, [isLocked, mode]);

  const updateMemoryQuery = useCallback(
    (q: string) => {
      setMemoryQuery(q);
      if (mode !== "live") {
        setMemoryPatches(filterDemoMemory(q));
      }
    },
    [filterDemoMemory, mode],
  );

  // Debounced live memory search
  useEffect(() => {
    if (mode !== "live") return;
    const handle = window.setTimeout(() => {
      void refreshMemory(memoryQuery);
    }, 220);
    return () => window.clearTimeout(handle);
  }, [memoryQuery, mode, refreshMemory]);

  const runAblationBenchmark = useCallback(async () => {
    if (ablationRunning || isLocked) return;
    setErrorBanner(null);
    setAblationRunning(true);

    if (mode === "live") {
      setStatusMessage("Running 4-arm ablation benchmark on FastAPI backend…");
      try {
        const res = await studioApi.runAblation();
        setAblation(res);
        setStatusMessage("4-arm ablation benchmark finished.");
      } catch (err) {
        setErrorBanner(
          err instanceof ApiError
            ? `HTTP ${err.status}: ${err.detail}`
            : "Failed to run 4-arm ablation benchmark.",
        );
      } finally {
        setAblationRunning(false);
      }
      return;
    }

    setStatusMessage("Demo Replay: Recomputing 4-arm ablation summary…");
    const timerId = window.setTimeout(() => {
      demoTimersRef.current = demoTimersRef.current.filter((id) => id !== timerId);
      if (!unmountedRef.current) {
        setAblation({
          available: true,
          summary: DEMO_ABLATION_SUMMARY,
          artifact_urls: {},
        });
        setAblationRunning(false);
        setStatusMessage("Demo Replay: 4-arm benchmark summary refreshed.");
      }
    }, 450);
    demoTimersRef.current.push(timerId);
  }, [ablationRunning, isLocked, mode]);

  return {
    activeView,
    setActiveView,
    mode,
    wsStatus,
    health,
    studioState,
    isLocked,
    errorBanner,
    dismissError: () => setErrorBanner(null),
    statusMessage,
    memoryPatches,
    memoryQuery,
    memoryLoading,
    updateMemoryQuery,
    refreshMemory,
    resetMemory,
    ablation,
    ablationRunning,
    runAblationBenchmark,
    resetScene,
    switchCamera,
    submitCommand,
    triggerPerturb,
  };
}
