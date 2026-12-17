import type { JobMatch, SortBy } from "./types";

export function sortMatches(matches: JobMatch[], sortBy: SortBy): JobMatch[] {
  const key = { skill: "skill_match", exp: "experience_match", edu: "education_match" };
  return [...matches].sort((a, b) => {
    const left = sortBy === "score" ? a.final_score : a.breakdown[key[sortBy]];
    const right = sortBy === "score" ? b.final_score : b.breakdown[key[sortBy]];
    if (left == null && right == null) return b.final_score - a.final_score;
    if (left == null) return 1;
    if (right == null) return -1;
    return right - left || b.final_score - a.final_score;
  });
}

export function formatDeadline(value: string): string {
  const date = new Date(`${value}T12:00:00Z`);
  return Number.isNaN(date.getTime())
    ? value
    : new Intl.DateTimeFormat("en-GB", {
        day: "numeric",
        month: "short",
        year: "numeric",
        timeZone: "UTC",
      }).format(date);
}

function escapeCsvCell(value: string): string {
  const safe = /[",\r\n]/.test(value) ? `"${value.replace(/"/g, '""')}"` : value;
  return safe;
}

export function buildMatchesCsv(matches: JobMatch[]): string {
  const header = [
    "Rank",
    "Job ID",
    "Job Title",
    "Company",
    "Location",
    "Salary Range",
    "Deadline",
    "Score (%)",
    "Matched Skills",
    "Missing Skills",
    "Requirement Gaps",
  ];
  const rows = matches.map((job, i) => [
    String(i + 1),
    job.job_id,
    job.job_title,
    job.company,
    job.location,
    job.salary_range,
    job.deadline,
    job.final_score.toFixed(1),
    job.matched_skills.join("; "),
    job.missing_skills.join("; "),
    job.requirement_gaps.join("; "),
  ]);
  return "\uFEFF" + [header, ...rows].map((row) => row.map(escapeCsvCell).join(",")).join("\n");
}
