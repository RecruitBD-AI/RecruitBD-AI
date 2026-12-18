import { create } from "zustand";

import type { Language } from "@/i18n/translations";

import type {
  AppView,
  CVData,
  EducationEntry,
  ExperienceEntry,
  JobMatch,
  Preferences,
  SavedJobRecord,
  SavedJobStatus,
  SortBy,
} from "./types";

let entrySequence = 0;
const nextEntryId = () => `entry-${++entrySequence}`;

const emptyCV = (): CVData => ({
  name: "",
  email: "",
  phone: [],
  location: "",
  summary: "",
  skills: [],
  experience: [],
  education: [],
  languages: [],
  certifications: [],
  references: [],
});

interface RecruitmentState {
  view: AppView;
  file: File | null;
  cvDraft: CVData | null;
  experienceIds: string[];
  educationIds: string[];
  preferences: Preferences;
  topN: number;
  minScore: number;
  sortBy: SortBy;
  isDemo: boolean;
  session: number;
  revision: number;
  uploadError: string | null;
  language: Language;
  compareIds: string[];
  savedJobs: SavedJobRecord[];
  authToken: string | null;
  authEmail: string | null;
  setLanguage: (language: Language) => void;
  toggleCompare: (jobId: string) => void;
  clearCompare: () => void;
  toggleSaveJob: (job: JobMatch) => void;
  setSavedJobs: (jobs: SavedJobRecord[]) => void;
  updateSavedJobLocal: (jobId: string, patch: { status?: SavedJobStatus; notes?: string }) => void;
  removeSavedJobLocal: (jobId: string) => void;
  setAuthSession: (token: string | null, email: string | null) => void;
  setFile: (file: File | null) => void;
  selectDemo: () => void;
  startManualProfile: () => void;
  setUploadError: (error: string | null) => void;
  setView: (view: AppView) => void;
  acceptProfile: (cv: CVData) => void;
  updateProfile: (patch: Partial<CVData>) => void;
  addExperience: (type?: ExperienceEntry["type"]) => void;
  updateExperience: (index: number, patch: Partial<ExperienceEntry>) => void;
  removeExperience: (index: number) => void;
  addEducation: () => void;
  updateEducation: (index: number, patch: Partial<EducationEntry>) => void;
  removeEducation: (index: number) => void;
  setPreferences: (patch: Partial<Preferences>) => void;
  setTopN: (value: number) => void;
  setMinScore: (value: number) => void;
  setSortBy: (value: SortBy) => void;
  goBack: () => void;
  restart: () => void;
}

const defaults = () => ({
  view: "upload" as AppView,
  file: null,
  cvDraft: null,
  experienceIds: [] as string[],
  educationIds: [] as string[],
  preferences: {
    locations: [],
    workplace: "any",
    minimum_salary: null,
    exclude_confirmed_requirement_gaps: false,
  } as Preferences,
  topN: 10,
  minScore: 0,
  sortBy: "score" as SortBy,
  isDemo: false,
  uploadError: null,
});

// CVs and File objects stay in memory; personal data is never persisted to storage.
export const useRecruitmentStore = create<RecruitmentState>()((set) => ({
  ...defaults(),
  session: 0,
  revision: 0,
  language: "en",
  compareIds: [],
  savedJobs: [],
  authToken: null,
  authEmail: null,
  setLanguage: (language) => set({ language }),
  toggleCompare: (jobId) =>
    set((state) => {
      if (state.compareIds.includes(jobId)) {
        return { compareIds: state.compareIds.filter((id) => id !== jobId) };
      }
      if (state.compareIds.length >= 3) return state;
      return { compareIds: [...state.compareIds, jobId] };
    }),
  clearCompare: () => set({ compareIds: [] }),
  toggleSaveJob: (job) =>
    set((state) => {
      if (state.savedJobs.some((item) => item.job_id === job.job_id)) {
        return { savedJobs: state.savedJobs.filter((item) => item.job_id !== job.job_id) };
      }
      const next: SavedJobRecord = {
        job_id: job.job_id,
        job_title: job.job_title,
        company: job.company,
        location: job.location,
        salary_range: job.salary_range,
        deadline: job.deadline || null,
        match_score: job.final_score,
        status: "saved",
        notes: "",
      };
      return { savedJobs: [next, ...state.savedJobs] };
    }),
  setSavedJobs: (savedJobs) => set({ savedJobs }),
  updateSavedJobLocal: (jobId, patch) =>
    set((state) => ({
      savedJobs: state.savedJobs.map((item) =>
        item.job_id === jobId ? { ...item, ...patch } : item,
      ),
    })),
  removeSavedJobLocal: (jobId) =>
    set((state) => ({
      savedJobs: state.savedJobs.filter((item) => item.job_id !== jobId),
    })),
  setAuthSession: (authToken, authEmail) => set({ authToken, authEmail }),
  setFile: (file) =>
    set((state) => ({
      file,
      cvDraft: null,
      experienceIds: [],
      educationIds: [],
      view: "upload",
      isDemo: false,
      uploadError: null,
      session: state.session + 1,
      revision: state.revision + 1,
    })),
  selectDemo: () =>
    set((state) => ({
      file: null,
      cvDraft: null,
      experienceIds: [],
      educationIds: [],
      view: "upload",
      isDemo: true,
      uploadError: null,
      session: state.session + 1,
      revision: state.revision + 1,
    })),
  startManualProfile: () =>
    set((state) => ({
      file: null,
      cvDraft: emptyCV(),
      experienceIds: [],
      educationIds: [],
      view: "profile",
      isDemo: false,
      uploadError: null,
      session: state.session + 1,
      revision: state.revision + 1,
    })),
  setUploadError: (uploadError) => set({ uploadError }),
  setView: (view) => set({ view }),
  acceptProfile: (cv) =>
    set((state) => {
      const cloned = structuredClone(cv);
      return {
        cvDraft: cloned,
        experienceIds: cloned.experience.map(nextEntryId),
        educationIds: cloned.education.map(nextEntryId),
        view: "profile",
        uploadError: null,
        revision: state.revision + 1,
      };
    }),
  updateProfile: (patch) =>
    set((state) => ({
      cvDraft: state.cvDraft ? { ...state.cvDraft, ...patch } : null,
      revision: state.revision + 1,
    })),
  addExperience: (type = "job") =>
    set((state) => {
      if (!state.cvDraft || state.cvDraft.experience.length >= 50) return state;
      return {
        cvDraft: {
          ...state.cvDraft,
          experience: [
            ...state.cvDraft.experience,
            {
              type,
              title: "",
              company: "",
              start_date: "",
              end_date: "",
              description: "",
              tech: [],
            },
          ],
        },
        experienceIds: [...state.experienceIds, nextEntryId()],
        revision: state.revision + 1,
      };
    }),
  updateExperience: (index, patch) =>
    set((state) => {
      if (!state.cvDraft) return state;
      return {
        cvDraft: {
          ...state.cvDraft,
          experience: state.cvDraft.experience.map((entry, i) =>
            i === index ? { ...entry, ...patch } : entry,
          ),
        },
        revision: state.revision + 1,
      };
    }),
  removeExperience: (index) =>
    set((state) => {
      if (!state.cvDraft) return state;
      return {
        cvDraft: {
          ...state.cvDraft,
          experience: state.cvDraft.experience.filter((_, i) => i !== index),
        },
        experienceIds: state.experienceIds.filter((_, i) => i !== index),
        revision: state.revision + 1,
      };
    }),
  addEducation: () =>
    set((state) => {
      if (!state.cvDraft || state.cvDraft.education.length >= 20) return state;
      return {
        cvDraft: {
          ...state.cvDraft,
          education: [...state.cvDraft.education, { degree: "", institution: "", year: "" }],
        },
        educationIds: [...state.educationIds, nextEntryId()],
        revision: state.revision + 1,
      };
    }),
  updateEducation: (index, patch) =>
    set((state) => {
      if (!state.cvDraft) return state;
      return {
        cvDraft: {
          ...state.cvDraft,
          education: state.cvDraft.education.map((entry, i) =>
            i === index ? { ...entry, ...patch } : entry,
          ),
        },
        revision: state.revision + 1,
      };
    }),
  removeEducation: (index) =>
    set((state) => {
      if (!state.cvDraft) return state;
      return {
        cvDraft: {
          ...state.cvDraft,
          education: state.cvDraft.education.filter((_, i) => i !== index),
        },
        educationIds: state.educationIds.filter((_, i) => i !== index),
        revision: state.revision + 1,
      };
    }),
  setPreferences: (patch) =>
    set((state) => ({
      preferences: { ...state.preferences, ...patch },
      revision: state.revision + 1,
    })),
  setTopN: (topN) => {
    if (Number.isInteger(topN) && topN >= 1 && topN <= 100)
      set((state) => ({ topN, revision: state.revision + 1 }));
  },
  setMinScore: (minScore) => {
    if (Number.isFinite(minScore) && minScore >= 0 && minScore <= 100) set({ minScore });
  },
  setSortBy: (sortBy) => set({ sortBy }),
  goBack: () =>
    set((state) => ({
      view: state.view === "results" ? "profile" : "upload",
      uploadError: null,
      session: state.session + 1,
    })),
  restart: () =>
    set((state) => ({
      ...defaults(),
      session: state.session + 1,
      revision: state.revision + 1,
    })),
}));
