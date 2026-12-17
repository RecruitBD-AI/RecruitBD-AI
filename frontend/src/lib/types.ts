// Wire types mirror backend/schemas.py and the v2 FastAPI responses.
export interface CVData {
  name: string;
  email: string;
  phone: string[];
  location: string;
  summary: string;
  skills: string[];
  experience: ExperienceEntry[];
  education: EducationEntry[];
  languages: string[];
  certifications: string[];
  references: string[];
}

export interface ExperienceEntry {
  type: "job" | "internship" | "freelance" | "project";
  title: string;
  company: string;
  start_date: string;
  end_date: string;
  description: string;
  tech: string[];
}

export interface EducationEntry {
  degree: string;
  institution: string;
  year: string;
}

export interface Preferences {
  locations: string[];
  workplace: "any" | "remote" | "office" | "hybrid";
  minimum_salary: number | null;
  exclude_confirmed_requirement_gaps: boolean;
}

export interface MatchRequest {
  cv: CVData;
  preferences: Preferences;
}

export interface JobMatch {
  job_id: string;
  job_title: string;
  company: string;
  location: string;
  salary_range: string;
  deadline: string;
  final_score: number;
  breakdown: Record<string, number | null>;
  matched_skills: string[];
  missing_skills: string[];
  uncertainties: string[];
  requirement_gaps: string[];
}

export interface MatchResponse {
  matches: JobMatch[];
  total_indexed: number;
  total_eligible: number;
  candidates_ranked: number;
  snapshot_version: string;
  score_version: "rules-v1" | "rules-v2" | "ltr-v2";
  warnings: string[];
}

export interface Health {
  status: "ok" | "degraded";
  ready: boolean;
  model_loaded: boolean;
  jobs_indexed: number;
  parser_configured: boolean;
  provider_reachable: "not_checked";
  snapshot: {
    available: boolean;
    fresh: boolean;
    jobs_indexed: number;
    version: string | null;
    age_hours?: number;
  };
}

export type SortBy = "score" | "skill" | "exp" | "edu";
export const VIEWS = ["upload", "parse", "profile", "match", "results"] as const;
export type AppView = (typeof VIEWS)[number];
