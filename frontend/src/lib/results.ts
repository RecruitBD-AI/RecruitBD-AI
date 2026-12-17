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
