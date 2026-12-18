import { afterEach, describe, expect, test } from "bun:test";

import { ApiError, API_URL, errorMessage, matchJobs, parseCV } from "../src/lib/api";
import { DEMO_CV, demoMatchResponse } from "../src/lib/demo";
import { buildMatchesCsv, formatDeadline, sortMatches } from "../src/lib/results";
import { useRecruitmentStore } from "../src/lib/store";
import { MAX_UPLOAD_BYTES, validateFile, validateMatchRequest } from "../src/lib/validation";

const originalFetch = globalThis.fetch;
type FetchHandler = (input: string | URL | Request, init?: RequestInit) => Promise<Response>;

function mockFetch(handler: FetchHandler) {
  globalThis.fetch = Object.assign(handler, { preconnect: originalFetch.preconnect });
}

async function rejectionOf(promise: Promise<unknown>): Promise<unknown> {
  try {
    await promise;
  } catch (error) {
    return error;
  }
  throw new Error("Expected the request to reject.");
}

const preferences = {
  locations: [],
  workplace: "any" as const,
  minimum_salary: null,
  exclude_confirmed_requirement_gaps: false,
};
afterEach(() => {
  globalThis.fetch = originalFetch;
  useRecruitmentStore.getState().restart();
});

describe("v2 API contract", () => {
  test("uploads the file as multipart without forcing a content type", async () => {
    const file = new File(["sample"], "sample.pdf", { type: "application/pdf" });
    let uploaded = false;
    mockFetch(async (url, options) => {
      expect(url).toBe(`${API_URL}/parse-cv`);
      expect(options?.headers).toBeUndefined();
      const body = options?.body;
      expect(body).toBeInstanceOf(FormData);
      if (!(body instanceof FormData)) throw new Error("Expected a FormData body.");
      const uploadedFile = body.get("file");
      expect(uploadedFile).toBeInstanceOf(File);
      if (!(uploadedFile instanceof File)) throw new Error("Expected a File upload.");
      expect(uploadedFile.name).toBe("sample.pdf");
      expect(options?.signal).toBeInstanceOf(AbortSignal);
      uploaded = true;
      return Response.json(DEMO_CV);
    });
    expect((await parseCV(file)).experience[0].start_date).toBe("2022-01");
    expect(uploaded).toBe(true);
  });

  test("posts cv/preferences envelope and retains counts, warnings and null components", async () => {
    const response = demoMatchResponse(preferences, 10);
    mockFetch(async (url, options) => {
      expect(url).toBe(`${API_URL}/match-jobs?top=100`);
      const body = options?.body;
      if (typeof body !== "string") throw new Error("Expected a JSON string body.");
      expect(JSON.parse(body)).toEqual({ cv: DEMO_CV, preferences });
      return Response.json(response);
    });
    const result = await matchJobs({ cv: DEMO_CV, preferences }, 100);
    expect(result.total_indexed).toBe(4);
    expect(result.warnings.length).toBeGreaterThan(0);
    expect(result.matches[1].breakdown.experience_match).toBeNull();
  });

  test("shows backend validation fields", async () => {
    mockFetch(async () =>
      Response.json(
        {
          error: {
            code: "VALIDATION_ERROR",
            message: "Check the submitted profile.",
            fields: [
              {
                path: "body.preferences.minimum_salary",
                message: "Input should be greater than or equal to 0",
              },
            ],
          },
        },
        { status: 422 },
      ),
    );
    try {
      await matchJobs({ cv: DEMO_CV, preferences }, 10);
      throw new Error("Expected validation failure");
    } catch (error) {
      expect(error).toBeInstanceOf(ApiError);
      expect(errorMessage(error)).toContain("preferences.minimum_salary: Input should");
    }
  });

  test.each([429, 503, 504])("preserves error messages and Retry-After for %s", async (status) => {
    mockFetch(async () =>
      Response.json(
        { error: { code: "BUSY", message: "Please try again later." } },
        { status, headers: { "Retry-After": "5" } },
      ),
    );
    const error = await rejectionOf(matchJobs({ cv: DEMO_CV, preferences }, 10));
    expect(error).toBeInstanceOf(ApiError);
    expect(errorMessage(error)).toContain("Please try again later.");
    expect(errorMessage(new ApiError("Busy.", status, "BUSY", [], 5))).toBe(
      "Busy. Try again in 5 seconds.",
    );
  });

  test("surfaces a useful non-JSON server failure", async () => {
    mockFetch(async () => new Response("Bad gateway", { status: 502 }));
    const error = await rejectionOf(matchJobs({ cv: DEMO_CV, preferences }, 10));
    expect(errorMessage(error)).toContain("Server error (502)");
  });

  test("passes cancellation to fetch", async () => {
    const controller = new AbortController();
    mockFetch(async (_url, options) => {
      controller.abort();
      expect(options?.signal?.aborted).toBe(true);
      throw new DOMException("Cancelled", "AbortError");
    });
    const error = await rejectionOf(parseCV(new File(["sample"], "cv.pdf"), controller.signal));
    expect(error).toBeInstanceOf(DOMException);
    expect(errorMessage(error)).toContain("Cancelled");
  });
});

describe("client validation and state", () => {
  test("rejects unsupported, empty and oversized uploads and accepts images", () => {
    expect(validateFile(new File(["x"], "cv.txt"))).toContain("PDF, DOCX, PNG, JPG, and WebP");
    expect(validateFile(new File([], "cv.pdf"))).toContain("empty");
    expect(validateFile(new File([new Uint8Array(MAX_UPLOAD_BYTES + 1)], "cv.docx"))).toContain(
      "10 MiB",
    );
    expect(validateFile(new File(["x"], "CV.PDF"))).toBeNull();
    expect(validateFile(new File(["x"], "scan.png"))).toBeNull();
    expect(validateFile(new File(["x"], "photo.jpeg"))).toBeNull();
    expect(validateFile(new File(["x"], "resume.webp"))).toBeNull();
  });

  test("enforces backend top, location and salary limits", () => {
    expect(validateMatchRequest({ cv: DEMO_CV, preferences }, 101)).toContain("100");
    expect(
      validateMatchRequest(
        { cv: DEMO_CV, preferences: { ...preferences, minimum_salary: 1.5 } },
        10,
      ),
    ).toContain("whole BDT");
    expect(
      validateMatchRequest(
        { cv: DEMO_CV, preferences: { ...preferences, locations: Array(11).fill("Dhaka") } },
        10,
      ),
    ).toContain("10 locations");
  });

  test("copies a draft and clears CV, file, demo and preferences on restart", () => {
    const originalSession = useRecruitmentStore.getState().session;
    useRecruitmentStore.getState().selectDemo();
    useRecruitmentStore.getState().acceptProfile(DEMO_CV);
    useRecruitmentStore.getState().updateProfile({ name: "Changed" });
    expect(DEMO_CV.name).toBe("Atif Chowdhury");
    useRecruitmentStore.getState().setPreferences({ workplace: "remote" });
    useRecruitmentStore.getState().restart();
    const state = useRecruitmentStore.getState();
    expect(state.cvDraft).toBeNull();
    expect(state.file).toBeNull();
    expect(state.isDemo).toBe(false);
    expect(state.preferences).toEqual(preferences);
    expect(state.session).toBeGreaterThan(originalSession);
  });

  test("new files invalidate earlier profiles and sessions", () => {
    useRecruitmentStore.getState().acceptProfile(DEMO_CV);
    const session = useRecruitmentStore.getState().session;
    useRecruitmentStore.getState().setFile(new File(["x"], "cv.pdf"));
    expect(useRecruitmentStore.getState().cvDraft).toBeNull();
    expect(useRecruitmentStore.getState().session).toBeGreaterThan(session);
  });

  test("experience and education CRUD updates draft and increments revision", () => {
    useRecruitmentStore.getState().startManualProfile();
    const rev0 = useRecruitmentStore.getState().revision;
    useRecruitmentStore.getState().addExperience();
    useRecruitmentStore.getState().updateExperience(0, { title: "Backend Engineer" });
    useRecruitmentStore.getState().addEducation();
    useRecruitmentStore.getState().updateEducation(0, { degree: "BSc CSE" });
    const state = useRecruitmentStore.getState();
    expect(state.cvDraft?.experience[0].title).toBe("Backend Engineer");
    expect(state.cvDraft?.education[0].degree).toBe("BSc CSE");
    expect(state.experienceIds).toHaveLength(1);
    expect(state.educationIds).toHaveLength(1);
    expect(state.revision).toBeGreaterThan(rev0);
    useRecruitmentStore.getState().removeExperience(0);
    useRecruitmentStore.getState().removeEducation(0);
    expect(useRecruitmentStore.getState().cvDraft?.experience).toHaveLength(0);
    expect(useRecruitmentStore.getState().cvDraft?.education).toHaveLength(0);
  });

  test("supports adding project entries and validates company-only project evidence", () => {
    useRecruitmentStore.getState().startManualProfile();
    useRecruitmentStore.getState().addExperience();
    useRecruitmentStore.getState().addExperience("project");
    useRecruitmentStore.getState().updateExperience(1, { company: "EchoGPT" });

    const draft = useRecruitmentStore.getState().cvDraft;
    expect(draft?.experience[0].type).toBe("job");
    expect(draft?.experience[1].type).toBe("project");

    useRecruitmentStore.getState().removeExperience(0);
    const projectOnlyCv = useRecruitmentStore.getState().cvDraft;
    expect(projectOnlyCv).not.toBeNull();
    if (!projectOnlyCv) throw new Error("Expected cvDraft to be defined.");
    expect(validateMatchRequest({ cv: projectOnlyCv, preferences }, 10)).toBeNull();
  });
});

describe("results", () => {
  test("keeps unknown components after known zero scores without mutating input", () => {
    const jobs = demoMatchResponse(preferences, 10).matches;
    jobs[0].breakdown.experience_match = 0;
    const sorted = sortMatches(jobs, "exp");
    expect(sorted.at(-1)?.job_id).toBe("demo-102");
    expect(sorted.at(-2)?.job_id).toBe("demo-101");
    expect(jobs[0].job_id).toBe("demo-101");
  });

  test("demo supports preference filtering and an empty response", () => {
    const response = demoMatchResponse(
      { ...preferences, workplace: "remote", exclude_confirmed_requirement_gaps: true },
      1,
    );
    expect(response.matches.map((job) => job.job_id)).toEqual(["demo-104"]);
    expect(response.total_eligible).toBe(2);
    expect(
      demoMatchResponse({ ...preferences, workplace: "office", minimum_salary: 200000 }, 10)
        .matches,
    ).toEqual([]);
  });

  test("formats ISO deadlines without shifting the calendar day", () => {
    expect(formatDeadline("2026-12-31")).toBe("31 Dec 2026");
  });

  test("exports UTF-8 BOM CSV and manages compare and saved tracker state", () => {
    const matches = demoMatchResponse(preferences, 4).matches;
    const csv = buildMatchesCsv(matches);
    expect(csv.startsWith("\uFEFFRank,Job ID")).toBe(true);
    expect(csv).toContain("Senior Python Developer");

    const store = useRecruitmentStore.getState();
    store.toggleCompare("demo-101");
    store.toggleCompare("demo-102");
    store.toggleCompare("demo-103");
    store.toggleCompare("demo-104"); // capped at 3
    expect(useRecruitmentStore.getState().compareIds).toEqual(["demo-101", "demo-102", "demo-103"]);
    useRecruitmentStore.getState().clearCompare();
    expect(useRecruitmentStore.getState().compareIds).toEqual([]);

    store.toggleSaveJob(matches[0]);
    expect(useRecruitmentStore.getState().savedJobs).toHaveLength(1);
    store.updateSavedJobLocal("demo-101", { status: "applied", notes: "Sent CV" });
    expect(useRecruitmentStore.getState().savedJobs[0].status).toBe("applied");
    store.removeSavedJobLocal("demo-101");
    expect(useRecruitmentStore.getState().savedJobs).toHaveLength(0);

    store.setLanguage("bn");
    expect(useRecruitmentStore.getState().language).toBe("bn");
    store.setLanguage("en");
  });
});
