import { readCV, readHealth, readMatches } from "./contracts";
import type {
  CVData,
  Health,
  JobDetail,
  MatchAdvice,
  MatchRequest,
  MatchResponse,
  SavedJobRecord,
  SavedJobStatus,
} from "./types";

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
  // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- JSON body is typed by the caller's endpoint contract.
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

export function fetchJobDetail(jobId: string, signal?: AbortSignal): Promise<JobDetail> {
  return request(`/jobs/${encodeURIComponent(jobId)}`, { signal }, 15_000);
}

export function fetchMatchAdvice(
  cv: CVData,
  jobId: string,
  language: "en" | "bn",
  signal?: AbortSignal,
): Promise<MatchAdvice> {
  return request(
    "/advise-match",
    {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ cv, job_id: jobId, language }),
      signal,
    },
    60_000,
  );
}

export function fetchSavedJobs(token: string, signal?: AbortSignal): Promise<SavedJobRecord[]> {
  return request(
    "/me/saved-jobs",
    { headers: { Authorization: `Bearer ${token}` }, signal },
    15_000,
  );
}

export function upsertSavedJobRemote(
  token: string,
  record: Omit<SavedJobRecord, "updated_at">,
): Promise<SavedJobRecord> {
  return request(
    "/me/saved-jobs",
    {
      method: "POST",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
      body: JSON.stringify(record),
    },
    15_000,
  );
}

export function patchSavedJobRemote(
  token: string,
  jobId: string,
  patch: { status?: SavedJobStatus; notes?: string },
): Promise<SavedJobRecord> {
  return request(
    `/me/saved-jobs/${encodeURIComponent(jobId)}`,
    {
      method: "PATCH",
      headers: { "Content-Type": "application/json", Authorization: `Bearer ${token}` },
      body: JSON.stringify(patch),
    },
    15_000,
  );
}

export async function deleteSavedJobRemote(token: string, jobId: string): Promise<void> {
  const response = await fetch(`${API_URL}/me/saved-jobs/${encodeURIComponent(jobId)}`, {
    method: "DELETE",
    headers: { Authorization: `Bearer ${token}` },
  });
  if (!response.ok && response.status !== 204) {
    throw new ApiError("Could not delete saved job.", response.status);
  }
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
