import type { CVData, JobMatch, MatchResponse, Preferences } from "./types";

export const DEMO_CV: CVData = {
  name: "Atif Chowdhury",
  email: "atif.chy@email.com",
  phone: ["+8801700000000"],
  location: "Dhaka, Bangladesh",
  summary:
    "Software engineer experienced in Python, React and machine learning. Builds backend systems and intelligent data pipelines.",
  skills: [
    "Python",
    "React",
    "FastAPI",
    "PostgreSQL",
    "Docker",
    "Machine Learning",
    "Git",
    "JavaScript",
  ],
  experience: [
    {
      type: "job",
      title: "Software Engineer",
      company: "TechCorp BD",
      start_date: "2022-01",
      end_date: "Present",
      description: "Built Python/FastAPI services and React dashboards.",
      tech: ["Python", "FastAPI", "React"],
    },
  ],
  education: [
    { degree: "B.Sc. Computer Science & Engineering", institution: "BUET", year: "2021" },
  ],
  languages: ["English", "Bengali"],
  certifications: ["AWS Cloud Practitioner"],
  references: [],
};

const DEMO_LISTINGS: {
  job: JobMatch;
  workplace: Preferences["workplace"];
  salaryMax: number | null;
}[] = [
  {
    workplace: "office",
    salaryMax: 120000,
    job: {
      job_id: "demo-101",
      job_title: "Senior Python Developer",
      company: "DataBridge Ltd",
      location: "Dhaka",
      salary_range: "BDT 80,000 – 120,000",
      deadline: "2026-12-31",
      final_score: 87.4,
      breakdown: {
        skill_match: 90,
        experience_match: 100,
        education_match: 100,
        semantic_match: 82,
        keyword_match: 79,
        location_match: 100,
      },
      matched_skills: ["python", "fastapi", "postgresql"],
      missing_skills: ["kubernetes"],
      uncertainties: ["Missing skills mean no evidence in this profile, not proof of inability."],
      requirement_gaps: [],
    },
  },
  {
    workplace: "hybrid",
    salaryMax: 100000,
    job: {
      job_id: "demo-102",
      job_title: "Backend Engineer (FastAPI)",
      company: "FinTech Solutions",
      location: "Dhaka",
      salary_range: "BDT 70,000 – 100,000",
      deadline: "2026-12-31",
      final_score: 83.1,
      breakdown: {
        skill_match: 88,
        experience_match: null,
        education_match: 100,
        semantic_match: 78,
        keyword_match: 72,
        location_match: 100,
      },
      matched_skills: ["python", "fastapi", "docker"],
      missing_skills: [],
      uncertainties: ["The listing's required experience is unknown."],
      requirement_gaps: [],
    },
  },
  {
    workplace: "remote",
    salaryMax: null,
    job: {
      job_id: "demo-103",
      job_title: "ML Engineer",
      company: "AI Ventures BD",
      location: "Remote",
      salary_range: "Negotiable",
      deadline: "2026-12-31",
      final_score: 79.6,
      breakdown: {
        skill_match: 82,
        experience_match: 65,
        education_match: null,
        semantic_match: 74,
        keyword_match: 68,
        location_match: null,
      },
      matched_skills: ["python", "machine learning"],
      missing_skills: ["pytorch"],
      uncertainties: ["Missing skills mean no evidence in this profile, not proof of inability."],
      requirement_gaps: ["Listing requests 6 years; profile shows about 4 employment years."],
    },
  },
  {
    workplace: "remote",
    salaryMax: 90000,
    job: {
      job_id: "demo-104",
      job_title: "Full Stack Developer",
      company: "DevHouse",
      location: "Remote",
      salary_range: "BDT 60,000 – 90,000",
      deadline: "2026-12-31",
      final_score: 74.2,
      breakdown: {
        skill_match: 76,
        experience_match: 100,
        education_match: null,
        semantic_match: 68,
        keyword_match: 65,
        location_match: null,
      },
      matched_skills: ["react", "javascript"],
      missing_skills: ["node.js"],
      uncertainties: ["Missing skills mean no evidence in this profile, not proof of inability."],
      requirement_gaps: [],
    },
  },
];

export function demoMatchResponse(preferences: Preferences, topN: number): MatchResponse {
  const eligible = DEMO_LISTINGS.filter(
    ({ workplace, salaryMax }) =>
      (preferences.workplace === "any" || preferences.workplace === workplace) &&
      (preferences.minimum_salary === null ||
        salaryMax === null ||
        salaryMax >= preferences.minimum_salary) &&
      (preferences.locations.length === 0 ||
        workplace === "remote" ||
        preferences.locations.some((location) => /dhaka/i.test(location))),
  );
  const matches = eligible
    .filter(
      ({ job }) =>
        !preferences.exclude_confirmed_requirement_gaps || job.requirement_gaps.length === 0,
    )
    .map(({ job, salaryMax }) => ({
      ...structuredClone(job),
      uncertainties: [
        ...job.uncertainties,
        ...(preferences.minimum_salary !== null && salaryMax === null
          ? ["Salary compatibility is unknown."]
          : []),
      ],
    }));
  return {
    matches: matches.slice(0, topN),
    total_indexed: DEMO_LISTINGS.length,
    total_eligible: eligible.length,
    candidates_ranked: eligible.length,
    snapshot_version: "demo",
    score_version: "rules-v2",
    warnings: [
      "Demo results are illustrative, use a fixed sample profile, and are not live job listings. Location filtering in this demo recognizes Dhaka only.",
    ],
  };
}
