import type {
  AblationResponse,
  CommandRequest,
  CommandResponse,
  HealthResponse,
  LiveWsMessage,
  MemoryQueryResponse,
  MemoryResetResponse,
  PerturbRequest,
  PerturbResponse,
  ResetRequest,
  StateResponse,
} from "../types/studio";

export class ApiError extends Error {
  readonly status: number;
  readonly detail: string;

  constructor(status: number, detail: string) {
    super(detail);
    this.name = "ApiError";
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(path, {
    ...init,
    headers: {
      "Content-Type": "application/json",
      ...(init?.headers ?? {}),
    },
  });

  if (!response.ok) {
    let detail = `HTTP ${response.status} ${response.statusText}`;
    try {
      const body = (await response.json()) as { detail?: string; error?: string; message?: string };
      if (typeof body.detail === "string" && body.detail.trim()) {
        detail = body.detail;
      } else if (typeof body.error === "string" && body.error.trim()) {
        detail = body.error;
      } else if (typeof body.message === "string" && body.message.trim()) {
        detail = body.message;
      }
    } catch {
      // keep HTTP status fallback
    }
    throw new ApiError(response.status, detail);
  }

  return (await response.json()) as T;
}

export const studioApi = {
  health(signal?: AbortSignal): Promise<HealthResponse> {
    return requestJson<HealthResponse>("/api/health", { method: "GET", signal });
  },

  state(signal?: AbortSignal): Promise<StateResponse> {
    return requestJson<StateResponse>("/api/state", { method: "GET", signal });
  },

  reset(payload: ResetRequest): Promise<StateResponse> {
    return requestJson<StateResponse>("/api/reset", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  command(payload: CommandRequest): Promise<CommandResponse> {
    return requestJson<CommandResponse>("/api/command", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  perturb(payload: PerturbRequest): Promise<PerturbResponse> {
    return requestJson<PerturbResponse>("/api/perturb", {
      method: "POST",
      body: JSON.stringify(payload),
    });
  },

  memory(query: string, signal?: AbortSignal): Promise<MemoryQueryResponse> {
    const qs = query.trim() ? `?q=${encodeURIComponent(query.trim())}` : "";
    return requestJson<MemoryQueryResponse>(`/api/memory${qs}`, {
      method: "GET",
      signal,
    });
  },

  resetMemory(): Promise<MemoryResetResponse> {
    return requestJson<MemoryResetResponse>("/api/memory/reset", {
      method: "POST",
      body: JSON.stringify({}),
    });
  },

  ablation(signal?: AbortSignal): Promise<AblationResponse> {
    return requestJson<AblationResponse>("/api/ablation", { method: "GET", signal });
  },

  runAblation(): Promise<AblationResponse> {
    return requestJson<AblationResponse>("/api/ablation/run", {
      method: "POST",
      body: JSON.stringify({}),
    });
  },
};

export function getLiveWebSocketUrl(): string {
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws/live`;
}

export function parseLiveWsMessage(raw: string): LiveWsMessage | null {
  try {
    const parsed = JSON.parse(raw) as LiveWsMessage;
    if (parsed && typeof parsed === "object" && "type" in parsed) {
      return parsed;
    }
    return null;
  } catch {
    return null;
  }
}
