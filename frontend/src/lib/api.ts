import { readCV, readHealth, readMatches } from "./contracts";
import type { CVData, Health, MatchRequest, MatchResponse } from "./types";

export const API_URL = (import.meta.env?.VITE_API_URL?.trim() || "http://localhost:8000").replace(
  /\/+$/,
  "",
);

export interface ValidationField {
  path: string;
  message: string;
}

export class ApiError extends Error {
  readonly status: number;
  readonly code: string;
  readonly fields: ValidationField[];
  readonly retryAfter: number | null;

  constructor(
    message: string,
    status: number,
    code = "HTTP_ERROR",
    fields: ValidationField[] = [],
    retryAfter: number | null = null,
  ) {
    super(message);
    this.name = "ApiError";
    this.status = status;
    this.code = code;
    this.fields = fields;
    this.retryAfter = retryAfter;
  }
}

async function request<T>(path: string, init: RequestInit = {}, timeoutMs = 150_000): Promise<T> {
  const timeout = AbortSignal.timeout(timeoutMs);
  const signal = init.signal ? AbortSignal.any([init.signal, timeout]) : timeout;
  let response: Response;
  try {
    response = await fetch(`${API_URL}${path}`, { ...init, signal });
  } catch (error) {
    if (init.signal?.aborted) throw error;
    throw new ApiError(
      timeout.aborted
        ? "The request timed out. Please try again."
        : "Cannot reach the backend. Check your connection and try again.",
      0,
      timeout.aborted ? "TIMEOUT" : "NETWORK_ERROR",
    );
  }

  const body = await response.json().catch(() => null);
  if (!response.ok) {
    const retryHeader = response.headers.get("Retry-After");
    const retryAfter = retryHeader && /^\d+$/.test(retryHeader) ? Number(retryHeader) : null;
    throw new ApiError(
      body?.error?.message ??
        (typeof body?.detail === "string" ? body.detail : `Server error (${response.status}).`),
      response.status,
      body?.error?.code,
      Array.isArray(body?.error?.fields) ? body.error.fields : [],
      retryAfter,
    );
  }
  if (body === null)
    throw new ApiError(
      "The backend returned an unreadable response.",
      response.status,
      "INVALID_RESPONSE",
    );
  return body as T;
}

export async function parseCV(file: File, signal?: AbortSignal): Promise<CVData> {
  const formData = new FormData();
  formData.append("file", file);
  return readCV(await request("/parse-cv", { method: "POST", body: formData, signal }));
}

export async function matchJobs(
  body: MatchRequest,
  topN: number,
  signal?: AbortSignal,
): Promise<MatchResponse> {
  return readMatches(
    await request(`/match-jobs?top=${topN}`, {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify(body),
      signal,
    }),
  );
}

export async function checkHealth(signal?: AbortSignal): Promise<Health> {
  return readHealth(await request("/health", { signal }, 10_000));
}

export function errorMessage(error: unknown): string {
  if (!(error instanceof Error)) return "The request could not be completed. Please try again.";
  if (!(error instanceof ApiError)) return error.message;
  const fields = error.fields
    .map(({ path, message }) => `${path.replace(/^body\./, "")}: ${message}`)
    .join("; ");
  const retry = error.retryAfter !== null ? ` Try again in ${error.retryAfter} seconds.` : "";
  return `${error.message}${fields ? ` ${fields}` : ""}${retry}`;
}
