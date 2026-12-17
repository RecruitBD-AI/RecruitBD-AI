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
  reranker_loaded?: boolean;
  jobs_indexed: number;
  parser_configured: boolean;
  parser_mode?: string | null;
  local_ocr_available?: boolean;
  advisor_configured?: boolean;
  advisor_mode?: string | null;
  accounts_enabled?: boolean;
  provider_reachable: "not_checked";
  snapshot: {
    available: boolean;
    fresh: boolean;
    jobs_indexed: number;
    version: string | null;
    age_hours?: number;
  };
}

export interface JobDetail {
  job_id: string;
  job_title: string;
  company: string;
  location: string;
  salary_range: string;
  salary_min: number | null;
  salary_max: number | null;
  deadline: string;
  description: string;
  skills: string[];
  required_years: number | null;
  degree_level: number | null;
  degree_fields: string[];
  education_requirements: string;
  workplace: "remote" | "office" | "hybrid" | "unknown";
  nature: string;
  sector?: string;
  seniority?: "intern" | "junior" | "mid" | "senior" | "lead" | "unknown";
}

export interface MatchAdvice {
  job_id: string;
  language: "en" | "bn";
  fit_summary: string;
  strengths: string[];
  cv_improvements: string[];
  skill_roadmap: string[];
  disclaimer: string;
}

export type SavedJobStatus = "saved" | "applied" | "interviewing" | "offer" | "rejected";

export interface SavedJobRecord {
  job_id: string;
  job_title: string;
  company: string;
  location: string;
  salary_range: string;
  deadline: string | null;
  match_score: number | null;
  status: SavedJobStatus;
  notes: string;
  updated_at?: string | null;
}

export type SortBy = "score" | "skill" | "exp" | "edu";
export const VIEWS = ["upload", "parse", "profile", "match", "results", "tracker"] as const;
export type AppView = (typeof VIEWS)[number];
