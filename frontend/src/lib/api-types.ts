// Generated from docs/backend/openapi.json. Do not edit by hand.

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

export type ValidationError = {
  "loc": Array<string | number>;
  "msg": string;
  "type": string;
  "input": unknown;
  "ctx": Record<string, unknown>;
};
