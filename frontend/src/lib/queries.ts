import { useMutation, useQuery } from "@tanstack/react-query";
import { useEffect, useRef } from "react";

import { checkHealth, matchJobs, parseCV } from "./api";
import { DEMO_CV, demoMatchResponse } from "./demo";
import { useRecruitmentStore } from "./store";
import type { MatchRequest } from "./types";
import { validateFile, validateMatchRequest } from "./validation";

export function useBackendHealth() {
  return useQuery({
    queryKey: ["backend", "health"],
    queryFn: ({ signal }) => checkHealth(signal),
    refetchInterval: 15_000,
    staleTime: 10_000,
    retry: false,
    networkMode: "always",
  });
}

export function useRecruitmentWorkflow() {
  const controller = useRef<AbortController | null>(null);
  useEffect(() => () => controller.current?.abort(), []);

  const parse = useMutation({
    mutationKey: ["cv", "parse"],
    retry: false,
    networkMode: "always",
    gcTime: 0,
    mutationFn: ({
      file,
      isDemo,
      signal,
    }: {
      file: File | null;
      isDemo: boolean;
      signal: AbortSignal;
      session: number;
    }) => {
      if (isDemo) return Promise.resolve(structuredClone(DEMO_CV));
      if (!file) throw new Error("Select a CV first.");
      const invalid = validateFile(file);
      if (invalid) throw new Error(invalid);
      return parseCV(file, signal);
    },
    onSuccess: (cv, variables) => {
      const state = useRecruitmentStore.getState();
      if (state.session === variables.session) state.acceptProfile(cv);
    },
    onError: (_error, variables) => {
      const state = useRecruitmentStore.getState();
      if (state.session === variables.session) state.setView("upload");
    },
  });

  const match = useMutation({
    mutationKey: ["jobs", "match"],
    retry: false,
    networkMode: "always",
    gcTime: 0,
    mutationFn: ({
      body,
      topN,
      isDemo,
      signal,
    }: {
      body: MatchRequest;
      topN: number;
      isDemo: boolean;
      signal: AbortSignal;
      session: number;
      revision: number;
    }) => {
      const invalid = validateMatchRequest(body, topN);
      if (invalid) throw new Error(invalid);
      return isDemo
        ? Promise.resolve(demoMatchResponse(body.preferences, topN))
        : matchJobs(body, topN, signal);
    },
    onSuccess: (_response, variables) => {
      const state = useRecruitmentStore.getState();
      if (state.session === variables.session && state.revision === variables.revision)
        state.setView("results");
    },
    onError: (_error, variables) => {
      const state = useRecruitmentStore.getState();
      if (state.session === variables.session && state.revision === variables.revision)
        state.setView("profile");
    },
  });

  function cancel() {
    controller.current?.abort();
    controller.current = null;
    parse.reset();
    match.reset();
  }

  function runParse() {
    const state = useRecruitmentStore.getState();
    if (state.view !== "upload" || (!state.file && !state.isDemo)) return;
    cancel();
    const abort = new AbortController();
    controller.current = abort;
    state.setUploadError(null);
    state.setView("parse");
    parse.mutate({
      file: state.file,
      isDemo: state.isDemo,
      session: state.session,
      signal: abort.signal,
    });
  }

  function runMatch() {
    const state = useRecruitmentStore.getState();
    if (state.view !== "profile" || !state.cvDraft) return;
    match.reset();
    const abort = new AbortController();
    controller.current = abort;
    state.setView("match");
    match.mutate({
      body: { cv: state.cvDraft, preferences: state.preferences },
      topN: state.topN,
      isDemo: state.isDemo,
      session: state.session,
      revision: state.revision,
      signal: abort.signal,
    });
  }

  return { parse, match, runParse, runMatch, cancel };
}
