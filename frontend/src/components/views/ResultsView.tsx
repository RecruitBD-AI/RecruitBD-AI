import {
  ArrowLeftIcon,
  BookmarkCheckIcon,
  BookmarkIcon,
  CalendarIcon,
  DownloadIcon,
  ExternalLinkIcon,
  FrownIcon,
  GitCompareArrowsIcon,
  InfoIcon,
  MapPinIcon,
  PanelRightOpenIcon,
  RefreshCwIcon,
  SearchIcon,
  SparklesIcon,
  XIcon,
} from "lucide-react";
import { useState } from "react";

import { TakaSignIcon } from "@/components/icons/taka";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import {
  Empty,
  EmptyContent,
  EmptyDescription,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
} from "@/components/ui/empty";
import { Field, FieldLabel } from "@/components/ui/field";
import { HoverCard, HoverCardContent, HoverCardTrigger } from "@/components/ui/hover-card";
import {
  InputGroup,
  InputGroupAddon,
  InputGroupButton,
  InputGroupInput,
} from "@/components/ui/input-group";
import { Progress } from "@/components/ui/progress";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import {
  Sheet,
  SheetContent,
  SheetDescription,
  SheetHeader,
  SheetTitle,
} from "@/components/ui/sheet";
import { Slider } from "@/components/ui/slider";
import { Tabs, TabsContent, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { CareerAdvisorPanel } from "@/components/views/CareerAdvisorPanel";
import { JobComparePanel } from "@/components/views/JobComparePanel";
import { JobDetailPanel } from "@/components/views/JobDetailPanel";
import { TRANSLATIONS } from "@/i18n/translations";
import { deleteSavedJobRemote, upsertSavedJobRemote } from "@/lib/api";
import { buildMatchesCsv, formatDeadline, sortMatches } from "@/lib/results";
import { useRecruitmentStore } from "@/lib/store";
import type { JobMatch, MatchResponse, SortBy } from "@/lib/types";
import { cn } from "@/lib/utils";

interface ResultsViewProps {
  response: MatchResponse;
  onBack: () => void;
  onRestart: () => void;
}

function isSortBy(value: string): value is SortBy {
  return value === "score" || value === "skill" || value === "exp" || value === "edu";
}

export function ResultsView({ response, onBack, onRestart }: ResultsViewProps) {
  const cvData = useRecruitmentStore((state) => state.cvDraft);
  const minScore = useRecruitmentStore((state) => state.minScore);
  const sortBy = useRecruitmentStore((state) => state.sortBy);
  const isDemo = useRecruitmentStore((state) => state.isDemo);
  const language = useRecruitmentStore((state) => state.language);
  const compareIds = useRecruitmentStore((state) => state.compareIds);
  const clearCompare = useRecruitmentStore((state) => state.clearCompare);
  const [searchQuery, setSearchQuery] = useState("");
  const [selectedJobId, setSelectedJobId] = useState<string | null>(null);
  const t = TRANSLATIONS[language];
  const sortItems: { label: string; value: SortBy }[] = [
    { label: t.sortScore, value: "score" },
    { label: t.sortSkill, value: "skill" },
    { label: t.sortExp, value: "exp" },
    { label: t.sortEdu, value: "edu" },
  ];
  const matches = response.matches;
  const name = cvData?.name || "Candidate";

  const sorted = sortMatches(matches, sortBy);
  const needle = searchQuery.trim().toLowerCase();
  const filtered = sorted.filter((j) => {
    if (j.final_score < minScore) return false;
    if (!needle) return true;
    return (
      j.job_title.toLowerCase().includes(needle) ||
      j.company.toLowerCase().includes(needle) ||
      j.location.toLowerCase().includes(needle) ||
      j.matched_skills.some((s) => s.toLowerCase().includes(needle))
    );
  });

  const comparedJobs = matches.filter((m) => compareIds.includes(m.job_id));
  const selectedJob = matches.find((m) => m.job_id === selectedJobId) ?? null;
  const bestScore = matches.reduce((best, job) => Math.max(best, job.final_score), 0);
  const topScore = Math.round(bestScore);

  const handleExportCsv = () => {
    const csv = buildMatchesCsv(filtered);
    const blob = new Blob([csv], { type: "text/csv;charset=utf-8;" });
    const url = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = url;
    link.download = `recruitbd-matches-${response.snapshot_version}.csv`;
    link.click();
    URL.revokeObjectURL(url);
  };

  return (
    <div className="flex animate-fade-in-up flex-col gap-6">
      {/* Header */}
      <div className="flex flex-wrap items-start justify-between gap-4">
        <div className="flex flex-col gap-1.5">
          <div className="flex flex-wrap items-center gap-2">
            <h1 className="text-2xl font-semibold tracking-tight text-foreground">
              {t.matchesFor} {name}
            </h1>
            {isDemo && <Badge variant="secondary">{t.demoListings}</Badge>}
          </div>
          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-muted-foreground tabular-nums">
            <span>
              <strong className="font-medium text-foreground">
                {response.total_indexed.toLocaleString()}
              </strong>{" "}
              {t.indexedLabel}
            </span>
            <span>
              <strong className="font-medium text-foreground">
                {response.total_eligible.toLocaleString()}
              </strong>{" "}
              {t.eligibleLabel}
            </span>
            <span>
              {t.topFitLabel} <strong className="font-medium text-primary">{topScore}%</strong>
            </span>
            <span>
              {t.showingLabel}{" "}
              <strong className="font-medium text-foreground">
                {filtered.length} / {matches.length}
              </strong>
            </span>
            <HoverCard>
              <HoverCardTrigger
                render={
                  <button
                    type="button"
                    aria-label="Ranking methodology and snapshot details"
                    className="inline-flex cursor-pointer items-center gap-1 text-xs text-muted-foreground transition-colors hover:text-foreground"
                  />
                }
              >
                <InfoIcon className="size-3.5" />
                <span>{t.runNotes}</span>
              </HoverCardTrigger>
              <HoverCardContent className="w-80 text-xs">
                <div className="flex flex-col gap-2">
                  <p className="font-semibold text-foreground">Ranking snapshot details</p>
                  <p className="text-muted-foreground">
                    {response.candidates_ranked.toLocaleString()} candidates ranked before the
                    confirmed-gap filter. Scores show relative fit rather than hiring probability.
                  </p>
                  <Separator />
                  <div className="flex justify-between gap-2 text-muted-foreground">
                    <span>Snapshot</span>
                    <span className="font-mono text-foreground">{response.snapshot_version}</span>
                  </div>
                  <div className="flex justify-between gap-2 text-muted-foreground">
                    <span>Scoring</span>
                    <span className="font-mono text-foreground">{response.score_version}</span>
                  </div>
                </div>
              </HoverCardContent>
            </HoverCard>
          </div>
        </div>

        <div className="flex flex-wrap items-center gap-2">
          <Button type="button" variant="outline" size="sm" onClick={onBack}>
            <ArrowLeftIcon data-icon="inline-start" />
            {t.editProfile}
          </Button>
          <Button
            type="button"
            variant="outline"
            size="sm"
            disabled={filtered.length === 0}
            onClick={handleExportCsv}
          >
            <DownloadIcon data-icon="inline-start" />
            {t.exportCsv}
          </Button>
          <Button type="button" variant="outline" size="sm" onClick={onRestart}>
            <RefreshCwIcon data-icon="inline-start" />
            {t.newCv}
          </Button>
        </div>
      </div>

      {response.warnings.length > 0 && (
        <Alert>
          <AlertTitle>{t.matchingNotes}</AlertTitle>
          <AlertDescription>
            <ul className="list-disc pl-4">
              {response.warnings.map((warning) => (
                <li key={warning}>{warning}</li>
              ))}
            </ul>
          </AlertDescription>
        </Alert>
      )}

      {/* Filter Toolbar */}
      <Card size="sm">
        <CardContent className="grid grid-cols-1 items-end gap-4 md:grid-cols-12">
          <Field className="md:col-span-6">
            <FieldLabel htmlFor="results-search">{t.filterMatches}</FieldLabel>
            <InputGroup>
              <InputGroupAddon align="inline-start">
                <SearchIcon />
              </InputGroupAddon>
              <InputGroupInput
                id="results-search"
                placeholder={t.searchResults}
                value={searchQuery}
                onChange={(e) => setSearchQuery(e.target.value)}
              />
              {searchQuery && (
                <InputGroupAddon align="inline-end">
                  <InputGroupButton
                    size="icon-xs"
                    aria-label="Clear search"
                    onClick={() => setSearchQuery("")}
                  >
                    <XIcon />
                  </InputGroupButton>
                </InputGroupAddon>
              )}
            </InputGroup>
          </Field>

          <Field className="md:col-span-3">
            <div className="flex items-center justify-between gap-2">
              <FieldLabel>{t.minFitScore}</FieldLabel>
              <span className="text-xs font-medium text-foreground tabular-nums">{minScore}%</span>
            </div>
            <Slider
              aria-label={t.minFitScore}
              min={0}
              max={90}
              step={5}
              value={minScore}
              onValueChange={(next) => {
                const value = Array.isArray(next) ? next[0] : next;
                if (typeof value === "number") {
                  useRecruitmentStore.getState().setMinScore(value);
                }
              }}
              className="py-2"
            />
          </Field>

          <Field className="md:col-span-3">
            <FieldLabel htmlFor="sort-by">{t.sortBy}</FieldLabel>
            <Select
              items={sortItems}
              value={sortBy}
              onValueChange={(value) => {
                if (value && isSortBy(value)) {
                  useRecruitmentStore.getState().setSortBy(value);
                }
              }}
            >
              <SelectTrigger id="sort-by" className="w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectGroup>
                  <SelectLabel>{t.sortBy}</SelectLabel>
                  {sortItems.map((item) => (
                    <SelectItem key={item.value} value={item.value}>
                      {item.label}
                    </SelectItem>
                  ))}
                </SelectGroup>
              </SelectContent>
            </Select>
          </Field>
        </CardContent>
      </Card>

      <JobComparePanel jobs={comparedJobs} onClear={clearCompare} />

      {/* Job List */}
      {filtered.length === 0 ? (
        <Empty className="border border-border">
          <EmptyHeader>
            <EmptyMedia variant="icon">
              <FrownIcon />
            </EmptyMedia>
            <EmptyTitle>
              {matches.length === 0 ? "No matching listings" : `No matches above ${minScore}%`}
            </EmptyTitle>
            <EmptyDescription>
              {matches.length === 0
                ? "Try broader locations, workplace, or salary preferences, then run matching again."
                : "Lower the minimum fit slider or clear your search filter to see more roles."}
            </EmptyDescription>
          </EmptyHeader>
          <EmptyContent>
            <Button
              type="button"
              variant="outline"
              onClick={
                matches.length === 0
                  ? onBack
                  : () => {
                      useRecruitmentStore.getState().setMinScore(0);
                      setSearchQuery("");
                    }
              }
            >
              {matches.length === 0 ? "Adjust preferences" : "Reset filters"}
            </Button>
          </EmptyContent>
        </Empty>
      ) : (
        <div key={sortBy} className="flex flex-col gap-3">
          {filtered.map((job, idx) => (
            <JobCard
              key={job.job_id ?? idx}
              job={job}
              rank={idx + 1}
              isTop={job.final_score === bestScore}
              isDemo={isDemo}
              onInspect={() => setSelectedJobId(job.job_id)}
            />
          ))}
        </div>
      )}

      <JobInspectionSheet
        job={selectedJob}
        isDemo={isDemo}
        onClose={() => setSelectedJobId(null)}
      />
    </div>
  );
}

function JobCard({
  job,
  rank,
  isTop,
  isDemo,
  onInspect,
}: {
  job: JobMatch;
  rank: number;
  isTop: boolean;
  isDemo: boolean;
  onInspect: () => void;
}) {
  const compareIds = useRecruitmentStore((state) => state.compareIds);
  const toggleCompare = useRecruitmentStore((state) => state.toggleCompare);
  const savedJobs = useRecruitmentStore((state) => state.savedJobs);
  const toggleSaveJob = useRecruitmentStore((state) => state.toggleSaveJob);
  const authToken = useRecruitmentStore((state) => state.authToken);
  const language = useRecruitmentStore((state) => state.language);
  const t = TRANSLATIONS[language];

  const isSaved = savedJobs.some((item) => item.job_id === job.job_id);
  const isCompared = compareIds.includes(job.job_id);
  const score = Math.round(job.final_score);

  const handleToggleSave = () => {
    const wasSaved = isSaved;
    toggleSaveJob(job);
    if (authToken) {
      if (wasSaved) {
        void deleteSavedJobRemote(authToken, job.job_id).catch(() => null);
      } else {
        void upsertSavedJobRemote(authToken, {
          job_id: job.job_id,
          job_title: job.job_title,
          company: job.company,
          location: job.location,
          salary_range: job.salary_range,
          deadline: job.deadline || null,
          match_score: job.final_score,
          status: "saved",
          notes: "",
        }).catch(() => null);
      }
    }
  };

  return (
    <Card className="transition-colors hover:border-primary/40">
      <CardContent className="flex flex-col gap-4">
        <div className="flex flex-col justify-between gap-4 sm:flex-row sm:items-start">
          <div className="flex min-w-0 flex-1 gap-3.5">
            <span className="pt-0.5 font-mono text-sm font-medium text-muted-foreground tabular-nums">
              #{rank}
            </span>
            <div className="flex min-w-0 flex-1 flex-col gap-1.5">
              <div className="flex flex-wrap items-center gap-2">
                <button
                  type="button"
                  onClick={onInspect}
                  className="cursor-pointer text-left text-base font-semibold text-foreground transition-colors hover:text-primary focus-visible:outline-2 focus-visible:outline-ring"
                >
                  {job.job_title || "Untitled role"}
                </button>
                {isTop && (
                  <Badge variant="default">
                    <SparklesIcon />
                    Top match
                  </Badge>
                )}
              </div>
              <p className="text-sm text-muted-foreground">{job.company || "Company not listed"}</p>
              <div className="flex flex-wrap items-center gap-x-4 gap-y-1.5 pt-0.5 text-xs text-muted-foreground">
                {job.location && (
                  <span className="inline-flex items-center gap-1">
                    <MapPinIcon className="size-3.5" />
                    {job.location}
                  </span>
                )}
                {job.salary_range && (
                  <span className="inline-flex items-center gap-1">
                    <TakaSignIcon className="size-3.5" />
                    {job.salary_range}
                  </span>
                )}
                {job.deadline && (
                  <span className="inline-flex items-center gap-1 tabular-nums">
                    <CalendarIcon className="size-3.5" />
                    {formatDeadline(job.deadline)}
                  </span>
                )}
              </div>
            </div>
          </div>

          <div className="flex shrink-0 items-center justify-between gap-3 sm:w-28 sm:flex-col sm:items-end sm:gap-1.5">
            <div
              className={cn(
                "text-2xl font-semibold tabular-nums",
                score >= 75 ? "text-primary" : score >= 50 ? "text-chart-4" : "text-destructive",
              )}
            >
              {score}%
            </div>
            <Progress
              value={score}
              aria-label={`${score}% match`}
              className={cn(
                "w-24",
                score < 75 &&
                  (score >= 50
                    ? "[&_[data-slot=progress-indicator]]:bg-chart-4"
                    : "[&_[data-slot=progress-indicator]]:bg-destructive"),
              )}
            />
          </div>
        </div>

        {(job.matched_skills.length > 0 || job.missing_skills.length > 0) && (
          <div className="flex flex-wrap items-center gap-1.5">
            {job.matched_skills.slice(0, 4).map((skill) => (
              <Badge key={`m-${skill}`} variant="secondary" className="font-normal">
                {skill}
              </Badge>
            ))}
            {job.matched_skills.length > 4 && (
              <span className="text-xs text-muted-foreground tabular-nums">
                +{job.matched_skills.length - 4} matched
              </span>
            )}
            {job.missing_skills.slice(0, 2).map((skill) => (
              <Badge
                key={`g-${skill}`}
                variant="outline"
                className="border-dashed font-normal text-muted-foreground"
              >
                − {skill}
              </Badge>
            ))}
          </div>
        )}

        <Separator />

        <div className="flex flex-wrap items-center gap-2">
          <Button type="button" variant="secondary" size="sm" onClick={onInspect}>
            <PanelRightOpenIcon data-icon="inline-start" />
            {t.inspectDetails}
          </Button>
          <Button
            type="button"
            variant={isSaved ? "secondary" : "outline"}
            size="sm"
            onClick={handleToggleSave}
          >
            {isSaved ? (
              <BookmarkCheckIcon data-icon="inline-start" />
            ) : (
              <BookmarkIcon data-icon="inline-start" />
            )}
            {isSaved ? t.savedJob : t.saveJob}
          </Button>
          <Button
            type="button"
            variant={isCompared ? "secondary" : "outline"}
            size="sm"
            disabled={!isCompared && compareIds.length >= 3}
            onClick={() => toggleCompare(job.job_id)}
          >
            <GitCompareArrowsIcon data-icon="inline-start" />
            {isCompared ? `${t.compareSelected} ✓` : t.compareSelected}
          </Button>
          {job.job_id && !isDemo && (
            <Button
              type="button"
              variant="ghost"
              size="sm"
              className="sm:ml-auto"
              onClick={() =>
                window.open(
                  `https://jobs.bdjobs.com/jobdetails?id=${encodeURIComponent(job.job_id)}`,
                  "_blank",
                  "noopener,noreferrer",
                )
              }
            >
              {t.viewOnBdjobs}
              <ExternalLinkIcon data-icon="inline-end" />
            </Button>
          )}
        </div>
      </CardContent>
    </Card>
  );
}

function JobInspectionSheet({
  job,
  isDemo,
  onClose,
}: {
  job: JobMatch | null;
  isDemo: boolean;
  onClose: () => void;
}) {
  const compareIds = useRecruitmentStore((state) => state.compareIds);
  const toggleCompare = useRecruitmentStore((state) => state.toggleCompare);
  const savedJobs = useRecruitmentStore((state) => state.savedJobs);
  const toggleSaveJob = useRecruitmentStore((state) => state.toggleSaveJob);
  const authToken = useRecruitmentStore((state) => state.authToken);
  const language = useRecruitmentStore((state) => state.language);
  const t = TRANSLATIONS[language];

  if (!job) {
    return (
      <Sheet open={false} onOpenChange={(open) => !open && onClose()}>
        <SheetContent side="right">
          <SheetHeader>
            <SheetTitle className="sr-only">Job details</SheetTitle>
          </SheetHeader>
        </SheetContent>
      </Sheet>
    );
  }

  const score = Math.round(job.final_score);
  const breakdown = job.breakdown;
  const isSaved = savedJobs.some((item) => item.job_id === job.job_id);
  const isCompared = compareIds.includes(job.job_id);

  const handleToggleSave = () => {
    const wasSaved = isSaved;
    toggleSaveJob(job);
    if (authToken) {
      if (wasSaved) {
        void deleteSavedJobRemote(authToken, job.job_id).catch(() => null);
      } else {
        void upsertSavedJobRemote(authToken, {
          job_id: job.job_id,
          job_title: job.job_title,
          company: job.company,
          location: job.location,
          salary_range: job.salary_range,
          deadline: job.deadline || null,
          match_score: job.final_score,
          status: "saved",
          notes: "",
        }).catch(() => null);
      }
    }
  };

  return (
    <Sheet open onOpenChange={(open) => !open && onClose()}>
      <SheetContent
        side="right"
        className="overflow-y-auto data-[side=right]:w-full data-[side=right]:sm:max-w-xl"
      >
        <SheetHeader className="border-b border-border pb-4">
          <div className="flex items-start justify-between gap-3 pr-8">
            <div className="flex flex-col gap-1">
              <SheetTitle className="text-lg">{job.job_title || "Untitled role"}</SheetTitle>
              <SheetDescription>
                {job.company || "Company not listed"}
                {job.location ? ` — ${job.location}` : ""}
              </SheetDescription>
            </div>
            <Badge variant="secondary" className="shrink-0 text-sm font-semibold tabular-nums">
              {score}% fit
            </Badge>
          </div>

          <div className="flex flex-wrap items-center gap-x-4 gap-y-1 pt-1 text-xs text-muted-foreground">
            {job.salary_range && (
              <span className="inline-flex items-center gap-1">
                <TakaSignIcon className="size-3.5" />
                {job.salary_range}
              </span>
            )}
            {job.deadline && (
              <span className="inline-flex items-center gap-1 tabular-nums">
                <CalendarIcon className="size-3.5" />
                Deadline {formatDeadline(job.deadline)}
              </span>
            )}
            <span className="font-mono">ID {job.job_id}</span>
          </div>

          <div className="flex flex-wrap gap-2 pt-2">
            <Button
              type="button"
              variant={isSaved ? "secondary" : "outline"}
              size="sm"
              onClick={handleToggleSave}
            >
              {isSaved ? (
                <BookmarkCheckIcon data-icon="inline-start" />
              ) : (
                <BookmarkIcon data-icon="inline-start" />
              )}
              {isSaved ? t.savedJob : t.saveJob}
            </Button>
            <Button
              type="button"
              variant={isCompared ? "secondary" : "outline"}
              size="sm"
              disabled={!isCompared && compareIds.length >= 3}
              onClick={() => toggleCompare(job.job_id)}
            >
              <GitCompareArrowsIcon data-icon="inline-start" />
              {isCompared ? `${t.compareSelected} ✓` : t.compareSelected}
            </Button>
            {job.job_id && !isDemo && (
              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={() =>
                  window.open(
                    `https://jobs.bdjobs.com/jobdetails?id=${encodeURIComponent(job.job_id)}`,
                    "_blank",
                    "noopener,noreferrer",
                  )
                }
              >
                {t.viewOnBdjobs}
                <ExternalLinkIcon data-icon="inline-end" />
              </Button>
            )}
          </div>
        </SheetHeader>

        <div className="px-4 pb-6">
          <Tabs key={job.job_id} defaultValue="breakdown" className="gap-4">
            <TabsList className="w-full">
              <TabsTrigger value="breakdown">{t.tabBreakdown}</TabsTrigger>
              <TabsTrigger value="description">{t.tabDescription}</TabsTrigger>
              <TabsTrigger value="advisor">{t.tabAdvisor}</TabsTrigger>
            </TabsList>

            <TabsContent value="breakdown" className="flex flex-col gap-5">
              <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                <BreakdownBar label="Skill" value={breakdown.skill_match} />
                <BreakdownBar label="Experience" value={breakdown.experience_match} />
                <BreakdownBar label="Education" value={breakdown.education_match} />
                <BreakdownBar label="Semantic" value={breakdown.semantic_match} />
                <BreakdownBar label="Keyword" value={breakdown.keyword_match} />
                {breakdown.title_match !== undefined && (
                  <BreakdownBar label="Role title" value={breakdown.title_match} />
                )}
                <BreakdownBar label="Location" value={breakdown.location_match} />
              </div>

              <p className="text-xs text-muted-foreground">
                Unknown or inapplicable components are excluded from the overall fit score.
              </p>

              <Separator />

              <SkillEvidence
                label="Matched skills"
                skills={job.matched_skills}
                variant="secondary"
              />
              <SkillEvidence
                label="Skills without CV evidence"
                skills={job.missing_skills}
                variant="outline"
              />

              {job.requirement_gaps.length > 0 && (
                <Alert variant="destructive">
                  <AlertTitle>Confirmed requirement gaps</AlertTitle>
                  <AlertDescription>
                    <ul className="list-disc pl-4">
                      {job.requirement_gaps.map((gap) => (
                        <li key={gap}>{gap}</li>
                      ))}
                    </ul>
                  </AlertDescription>
                </Alert>
              )}

              {job.uncertainties.length > 0 && (
                <Alert>
                  <AlertTitle>Uncertainties</AlertTitle>
                  <AlertDescription>
                    <ul className="list-disc pl-4">
                      {job.uncertainties.map((uncertainty) => (
                        <li key={uncertainty}>{uncertainty}</li>
                      ))}
                    </ul>
                  </AlertDescription>
                </Alert>
              )}
            </TabsContent>

            <TabsContent value="description">
              <JobDetailPanel jobId={job.job_id} isDemo={isDemo} autoLoad />
            </TabsContent>

            <TabsContent value="advisor">
              <CareerAdvisorPanel job={job} isDemo={isDemo} />
            </TabsContent>
          </Tabs>
        </div>
      </SheetContent>
    </Sheet>
  );
}

function SkillEvidence({
  label,
  skills,
  variant,
}: {
  label: string;
  skills: string[];
  variant: "secondary" | "outline";
}) {
  return (
    <div className="flex flex-col gap-2">
      <p className="text-xs font-medium text-muted-foreground">{label}</p>
      <div className="flex flex-wrap gap-1.5">
        {skills.length ? (
          skills.map((skill) => (
            <Badge key={skill} variant={variant} className="font-normal">
              {skill}
            </Badge>
          ))
        ) : (
          <span className="text-xs text-muted-foreground">None recorded</span>
        )}
      </div>
    </div>
  );
}

function BreakdownBar({ label, value }: { label: string; value: number | null | undefined }) {
  const known = value != null && Number.isFinite(value);
  const rounded = known ? Math.round(value) : 0;

  return (
    <div className="flex flex-col gap-1.5 rounded-lg border border-border p-3">
      <div className="flex items-baseline justify-between gap-2">
        <span className="text-xs font-medium text-muted-foreground">{label}</span>
        <span className="text-sm font-semibold text-foreground tabular-nums">
          {known ? `${rounded}%` : "Not listed / N/A"}
        </span>
      </div>
      {known && <Progress value={rounded} aria-label={`${label}: ${rounded}%`} />}
    </div>
  );
}
