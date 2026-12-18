import type { CVData, MatchRequest } from "./types";

export const MAX_UPLOAD_BYTES = 10 * 1024 * 1024;

export function validateFile(file: File): string | null {
  if (!/\.(pdf|docx|png|jpe?g|webp)$/i.test(file.name))
    return "Only PDF, DOCX, PNG, JPG, and WebP files are supported.";
  if (file.size === 0) return "The uploaded file is empty.";
  if (file.size > MAX_UPLOAD_BYTES) return "The CV exceeds the 10 MiB upload limit.";
  return null;
}

export function splitList(value: string): string[] {
  return value
    .split(",")
    .map((item) => item.trim())
    .filter(Boolean);
}

export function validateMatchRequest(
  { cv, preferences }: MatchRequest,
  topN: number,
): string | null {
  if (!Number.isInteger(topN) || topN < 1 || topN > 100) return "Return between 1 and 100 results.";
  if (
    preferences.locations.length > 10 ||
    preferences.locations.some((location) => location.length > 200)
  )
    return "Enter up to 10 locations, each no longer than 200 characters.";
  const salary = preferences.minimum_salary;
  if (salary !== null && (!Number.isInteger(salary) || salary < 0 || salary > 10_000_000))
    return "Minimum salary must be a whole BDT amount between 0 and 10,000,000.";
  if ([cv.name, cv.email, cv.location].some((text) => text.length > 200))
    return "Name, email and location must each be no longer than 200 characters.";
  if (cv.summary.length > 2000) return "The summary must be no longer than 2,000 characters.";
  if (cv.skills.length > 100 || cv.skills.some((skill) => skill.length > 200))
    return "Enter up to 100 skills, each no longer than 200 characters.";
  if (!hasProfileEvidence(cv))
    return "Add skills, experience, education or a summary before matching.";
  return null;
}

function hasProfileEvidence(cv: CVData): boolean {
  return Boolean(
    cv.summary.trim() ||
    cv.skills.some((skill) => skill.trim()) ||
    cv.experience.some(
      (entry) =>
        entry.title.trim() || entry.company.trim() || entry.description.trim() || entry.tech.length,
    ) ||
    cv.education.some((entry) => entry.degree.trim()),
  );
}
