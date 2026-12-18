import type { CVData, Health, MatchResponse } from "./types";

const ALLOWED_SCORE_VERSIONS = new Set(["rules-v1", "rules-v2", "ltr-v2"]);

export function isRecord(value: unknown): value is Record<string, unknown> {
  return typeof value === "object" && value !== null && !Array.isArray(value);
}

const strings = (value: unknown): value is string[] =>
  Array.isArray(value) && value.every((item) => typeof item === "string");
const finite = (value: unknown): value is number =>
  typeof value === "number" && Number.isFinite(value);
const hasStrings = (value: Record<string, unknown>, keys: string[]) =>
  keys.every((key) => typeof value[key] === "string");
const hasLists = (value: Record<string, unknown>, keys: string[]) =>
  keys.every((key) => strings(value[key]));

function invalidResponse(): never {
  throw new Error(
    "The service returned an unexpected response. Check that the frontend and backend versions match.",
  );
}

export function readCV(value: unknown): CVData {
  if (
    !isRecord(value) ||
    !hasStrings(value, ["name", "email", "location", "summary"]) ||
    !hasLists(value, ["phone", "skills", "languages", "certifications", "references"])
  )
    invalidResponse();
  if (
    !Array.isArray(value.experience) ||
    !value.experience.every(
      (entry) =>
        isRecord(entry) &&
        hasStrings(entry, ["type", "title", "company", "start_date", "end_date", "description"]) &&
        typeof entry.type === "string" &&
        ["job", "internship", "freelance", "project"].includes(entry.type) &&
        strings(entry.tech),
    )
  )
    invalidResponse();
  if (
    !Array.isArray(value.education) ||
    !value.education.every(
      (entry) => isRecord(entry) && hasStrings(entry, ["degree", "institution", "year"]),
    )
  )
    invalidResponse();
  // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- Validated against the wire contract above.
  return value as unknown as CVData;
}

export function readMatches(value: unknown): MatchResponse {
  if (
    !isRecord(value) ||
    !Array.isArray(value.matches) ||
    !strings(value.warnings) ||
    !hasStrings(value, ["snapshot_version", "score_version"]) ||
    typeof value.score_version !== "string" ||
    !ALLOWED_SCORE_VERSIONS.has(value.score_version)
  )
    invalidResponse();
  if (
    ![value.total_indexed, value.total_eligible, value.candidates_ranked].every(
      (count) => finite(count) && Number.isInteger(count) && count >= 0,
    )
  )
    invalidResponse();
  for (const match of value.matches) {
    if (
      !isRecord(match) ||
      !hasStrings(match, [
        "job_id",
        "job_title",
        "company",
        "location",
        "salary_range",
        "deadline",
      ]) ||
      !hasLists(match, ["matched_skills", "missing_skills", "uncertainties", "requirement_gaps"]) ||
      !finite(match.final_score) ||
      match.final_score < 0 ||
      match.final_score > 100 ||
      !isRecord(match.breakdown)
    )
      invalidResponse();
    if (
      !Object.values(match.breakdown).every(
        (score) => score === null || (finite(score) && score >= 0 && score <= 100),
      )
    )
      invalidResponse();
  }
  // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- Validated against the wire contract above.
  return value as unknown as MatchResponse;
}

export function readHealth(value: unknown): Health {
  if (
    !isRecord(value) ||
    ![value.ready, value.model_loaded, value.parser_configured].every(
      (item) => typeof item === "boolean",
    ) ||
    !finite(value.jobs_indexed) ||
    !isRecord(value.snapshot) ||
    typeof value.snapshot.available !== "boolean" ||
    typeof value.snapshot.fresh !== "boolean"
  )
    invalidResponse();
  // oxlint-disable-next-line typescript/no-unsafe-type-assertion -- Validated against the wire contract above.
  return value as unknown as Health;
}
