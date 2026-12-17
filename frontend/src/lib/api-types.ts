// Generated from docs/backend/openapi.json. Do not edit by hand.

export type AdviceRequest = {
  "cv": CV;
  "job_id": string;
  "language": "en" | "bn";
};

export type Body_parse_cv_parse_cv_post = {
  "file": string;
};

export type CV = {
  "name": string;
  "email": string;
  "phone": Array<string>;
  "location": string;
  "summary": string;
  "skills": Array<string>;
  "experience": Array<Experience>;
  "education": Array<Education>;
  "languages": Array<string>;
  "certifications": Array<string>;
  "references": Array<string>;
};

export type Education = {
  "degree": string;
  "institution": string;
  "year": string;
};

export type Experience = {
  "type": "job" | "internship" | "freelance" | "project";
  "title": string;
  "company": string;
  "start_date": string;
  "end_date": string;
  "description": string;
  "tech": Array<string>;
};

export type HTTPValidationError = {
  "detail": Array<ValidationError>;
};

export type Job = {
  "job_id": string;
  "job_title": string;
  "company": string;
  "location": string;
  "salary_range": string;
  "salary_min": number | null;
  "salary_max": number | null;
  "deadline": string;
  "description": string;
  "skills": Array<string>;
  "required_years": number | null;
  "degree_level": number | null;
  "degree_fields": Array<string>;
  "education_requirements": string;
  "workplace": "remote" | "office" | "hybrid" | "unknown";
  "nature": string;
  "sector": string;
  "seniority": "intern" | "junior" | "mid" | "senior" | "lead" | "unknown";
};

export type Match = {
  "job_id": string;
  "job_title": string;
  "company": string;
  "location": string;
  "salary_range": string;
  "deadline": string;
  "final_score": number;
  "breakdown": Record<string, number | null>;
  "matched_skills": Array<string>;
  "missing_skills": Array<string>;
  "uncertainties": Array<string>;
  "requirement_gaps": Array<string>;
};

export type MatchAdvice = {
  "job_id": string;
  "language": "en" | "bn";
  "fit_summary": string;
  "strengths": Array<string>;
  "cv_improvements": Array<string>;
  "skill_roadmap": Array<string>;
  "disclaimer": string;
};

export type MatchRequest = {
  "cv": CV;
  "preferences": Preferences;
};

export type MatchResponse = {
  "matches": Array<Match>;
  "total_indexed": number;
  "total_eligible": number;
  "candidates_ranked": number;
  "snapshot_version": string;
  "score_version": "rules-v1" | "rules-v2" | "ltr-v2";
  "warnings": Array<string>;
};

export type Preferences = {
  "locations": Array<string>;
  "workplace": "any" | "remote" | "office" | "hybrid";
  "minimum_salary": number | null;
  "exclude_confirmed_requirement_gaps": boolean;
};

export type SaveJobRequest = {
  "job_id": string;
  "job_title": string;
  "company": string;
  "location": string;
  "salary_range": string;
  "deadline": string | null;
  "match_score": number | null;
  "status": "saved" | "applied" | "interviewing" | "offer" | "rejected";
  "notes": string;
};

export type SavedJobRecord = {
  "job_id": string;
  "job_title": string;
  "company": string;
  "location": string;
  "salary_range": string;
  "deadline": string | null;
  "match_score": number | null;
  "status": "saved" | "applied" | "interviewing" | "offer" | "rejected";
  "notes": string;
  "updated_at": string | null;
};

export type SavedProfilePayload = {
  "cv": CV;
  "preferences": Preferences;
};

export type SavedProfileResponse = {
  "cv": CV;
  "preferences": Preferences;
  "updated_at": string | null;
};

export type UpdateSavedJobRequest = {
  "status": "saved" | "applied" | "interviewing" | "offer" | "rejected" | null;
  "notes": string | null;
};

export type ValidationError = {
  "loc": Array<string | number>;
  "msg": string;
  "type": string;
  "input": unknown;
  "ctx": Record<string, unknown>;
};
