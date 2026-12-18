import {
  ArrowLeftIcon,
  BookmarkCheckIcon,
  BookmarkIcon,
  BriefcaseIcon,
  CalendarIcon,
  ChevronDownIcon,
  DownloadIcon,
  ExternalLinkIcon,
  FrownIcon,
  GitCompareArrowsIcon,
  ListIcon,
  MapPinIcon,
  MinusIcon,
  RefreshCwIcon,
  SparklesIcon,
  TrendingUpIcon,
} from "lucide-react";
import type React from "react";
import { useState } from "react";

import { TakaSignIcon } from "@/components/icons/taka";
import { Alert, AlertDescription, AlertTitle } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent } from "@/components/ui/card";
import {
  Empty,
  EmptyDescription,
  EmptyHeader,
  EmptyMedia,
  EmptyTitle,
} from "@/components/ui/empty";
import { Field, FieldGroup, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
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

export function ResultsView({ response, onBack, onRestart }: ResultsViewProps) {
  const cvData = useRecruitmentStore((state) => state.cvDraft);
  const minScore = useRecruitmentStore((state) => state.minScore);
  const sortBy = useRecruitmentStore((state) => state.sortBy);
  const isDemo = useRecruitmentStore((state) => state.isDemo);
  const language = useRecruitmentStore((state) => state.language);
  const compareIds = useRecruitmentStore((state) => state.compareIds);
  const clearCompare = useRecruitmentStore((state) => state.clearCompare);
  const [searchQuery, setSearchQuery] = useState("");
  const t = TRANSLATIONS[language];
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

  const avgScore = sorted.length
    ? Math.round(sorted.reduce((a, b) => a + b.final_score, 0) / sorted.length)
    : 0;
  const bestScore = matches.reduce((best, job) => Math.max(best, job.final_score), 0);
  const topScore = Math.round(bestScore);

  return (
    <div className="animate-fade-in-up">
      {/* Header */}
      <Header name={name} onBack={onBack} onRestart={onRestart} />

      {/* Stat Cards */}
      {isDemo && (
        <Badge variant="secondary" className="mb-4">
          Demo · illustrative listings
        </Badge>
      )}
      <StatCards
        totalIndexed={response.total_indexed}
        topScore={topScore}
        avgScore={avgScore}
        filtered={filtered}
      />
      <div className="mb-5 flex flex-col gap-2 text-sm text-muted-foreground">
        <p>
          {response.total_eligible.toLocaleString()} eligible listings ·{" "}
          {response.candidates_ranked.toLocaleString()} candidates ranked. Counts are before the
          confirmed-gap filter.
        </p>
        <p>
          Snapshot: {response.snapshot_version} · Scoring: {response.score_version}
        </p>
        <p>
          Scores indicate relative fit, not a probability of getting hired. Unknown requirements
          remain explicit.
        </p>
      </div>
      {response.warnings.length > 0 && (
        <Alert className="mb-5">
          <AlertTitle>Matching notes</AlertTitle>
          <AlertDescription>
            <ul className="list-disc pl-4">
              {response.warnings.map((warning) => (
                <li key={warning}>{warning}</li>
              ))}
            </ul>
          </AlertDescription>
        </Alert>
      )}

      {/* Controls */}
      <Controls
        minScore={minScore}
        sortBy={sortBy}
        searchQuery={searchQuery}
        onSearchChange={setSearchQuery}
        onExportCsv={handleExportCsv}
        filtered={filtered}
        matches={matches}
        exportLabel={t.exportCsv}
        searchPlaceholder={t.searchResults}
      />

      <JobComparePanel jobs={comparedJobs} onClear={clearCompare} />

      {/* Job Cards */}
      {filtered.length === 0 ? (
        <Empty>
          <EmptyHeader>
            <EmptyMedia variant="icon">
              <FrownIcon />
            </EmptyMedia>
            <EmptyTitle>
              {matches.length === 0 ? "No matching listings" : `No results above ${minScore}%`}
            </EmptyTitle>
            <EmptyDescription>
              {matches.length === 0
                ? "Try broader preferences or update your profile, then run matching again."
                : "Lower the minimum score to see more matches."}
            </EmptyDescription>
          </EmptyHeader>
          <Button
            variant="outline"
            onClick={
              matches.length === 0 ? onBack : () => useRecruitmentStore.getState().setMinScore(0)
            }
          >
            {matches.length === 0 ? "Change preferences" : "Reset score filter"}
          </Button>
        </Empty>
      ) : (
        <div key={sortBy} className="flex flex-col gap-3.5">
          {filtered.map((job, idx) => (
            <JobCard
              key={job.job_id ?? idx}
              job={job}
              rank={idx + 1}
              isTop={job.final_score === bestScore}
              isDemo={isDemo}
            />
          ))}
        </div>
      )}
    </div>
  );
}

function Header({
  name,
  onBack,
  onRestart,
}: {
  name: string;
  onBack: () => void;
  onRestart: () => void;
}) {
  return (
    <div className="mb-6 flex flex-wrap justify-between">
      <div>
        <div className="mb-1 text-sm text-muted-foreground">Result for</div>
        <h2 className="text-2xl leading-relaxed font-semibold">{name}</h2>
      </div>
      <div className="flex w-full items-center justify-between gap-1 md:w-auto">
        <Button variant="outline" size="sm" onClick={onBack}>
          <ArrowLeftIcon /> Back
        </Button>
        <Button variant="outline" size="sm" onClick={onRestart}>
          <RefreshCwIcon /> New CV
        </Button>
      </div>
    </div>
  );
}

function StatCards({
  totalIndexed,
  topScore,
  avgScore,
  filtered,
}: {
  totalIndexed: number;
  topScore: number;
  avgScore: number;
  filtered: JobMatch[];
}) {
  const statItems = [
    {
      label: "Jobs indexed",
      value: totalIndexed.toLocaleString(),
      accent: false,
      icon: ListIcon,
    },
    { label: "Top match", value: `${topScore}%`, accent: true, icon: SparklesIcon },
    { label: "Average score", value: `${avgScore}%`, accent: false, icon: TrendingUpIcon },
    { label: "Showing", value: String(filtered.length), accent: false, icon: BriefcaseIcon },
  ];

  return (
    <div className="mb-6 grid grid-cols-2 gap-3 sm:grid-cols-4">
      {statItems.map(({ label, value, accent, icon: Icon }) => (
        <Card key={label} className="flex flex-row items-center justify-between gap-1 px-4 py-4">
          <div>
            <div className="mb-1.5 text-[11px] tracking-wider text-muted-foreground uppercase">
              {label}
            </div>
            <h2 className={cn("text-2xl font-semibold", accent ? "text-primary" : "")}>{value}</h2>
          </div>
          <Icon className="text-muted-foreground" />
        </Card>
      ))}
    </div>
  );
}

const sortItems = [
  { label: "Match Score", value: "score" },
  { label: "Skill", value: "skill" },
  { label: "Experience", value: "exp" },
  { label: "Education", value: "edu" },
];

function isSortBy(value: string): value is SortBy {
  return sortItems.some((item) => item.value === value);
}

function handleMinScoreChange(e: React.ChangeEvent<HTMLInputElement>) {
  const value = Number(e.target.value);
  if (!isNaN(value) && value >= 0 && value <= 100) {
    useRecruitmentStore.getState().setMinScore(value);
  }
}

function handleSortByChange(value: string | null) {
  if (value && isSortBy(value)) {
    useRecruitmentStore.getState().setSortBy(value);
  }
}

function Controls({
  minScore,
  sortBy,
  searchQuery,
  onSearchChange,
  onExportCsv,
  filtered,
  matches,
  exportLabel,
  searchPlaceholder,
}: {
  minScore: number;
  sortBy: string;
  searchQuery: string;
  onSearchChange: (value: string) => void;
  onExportCsv: () => void;
  filtered: JobMatch[];
  matches: JobMatch[];
  exportLabel: string;
  searchPlaceholder: string;
}) {
  return (
    <div className="mb-5 flex flex-wrap items-end justify-between gap-3">
      <FieldGroup className="flex-row flex-wrap gap-2">
        <Field className="w-auto">
          <FieldLabel htmlFor="min-score">Min Score</FieldLabel>
          <Input
            id="min-score"
            type="number"
            min={0}
            max={100}
            value={minScore}
            onChange={handleMinScoreChange}
            className="w-22"
          />
        </Field>
        <Field className="w-auto">
          <FieldLabel htmlFor="sort-by">Sort By</FieldLabel>
          <Select items={sortItems} value={sortBy} onValueChange={handleSortByChange}>
            <SelectTrigger id="sort-by">
              <SelectValue />
            </SelectTrigger>
            <SelectContent>
              <SelectGroup>
                <SelectLabel>Sort by</SelectLabel>
                {sortItems.map((item) => (
                  <SelectItem key={item.value} value={item.value}>
                    {item.label}
                  </SelectItem>
                ))}
              </SelectGroup>
            </SelectContent>
          </Select>
        </Field>
        <Field className="min-w-48 flex-1">
          <FieldLabel htmlFor="results-search">Search</FieldLabel>
          <Input
            id="results-search"
            placeholder={searchPlaceholder}
            value={searchQuery}
            onChange={(e) => onSearchChange(e.target.value)}
          />
        </Field>
      </FieldGroup>
      <div className="flex items-center gap-3">
        <Button
          type="button"
          variant="outline"
          size="sm"
          disabled={filtered.length === 0}
          onClick={onExportCsv}
        >
          <DownloadIcon className="size-4" /> {exportLabel}
        </Button>
        <div className="text-[11px] tracking-widest text-muted-foreground uppercase">
          {filtered.length} / {matches.length} results
        </div>
      </div>
    </div>
  );
}

function JobCard({
  job,
  rank,
  isTop,
  isDemo,
}: {
  job: JobMatch;
  rank: number;
  isTop: boolean;
  isDemo: boolean;
}) {
  const [expanded, setExpanded] = useState(false);

  const score = Math.round(job.final_score);

  const handleCardClick = () => {
    setExpanded((prev) => !prev);
  };

  return (
    <Card
      className={cn(
        "border border-transparent p-0 transition-all duration-200 hover:border-primary/20 hover:shadow-[0_0_4px] hover:shadow-primary",
        expanded ? "border-primary/20 shadow-[0_0_4px] shadow-primary transition-all" : "",
      )}
    >
      <CardContent className="p-0">
        {/* Header Row */}
        <div className="flex gap-4 px-6 py-5">
          <div className="font-mono text-sm font-semibold text-muted-foreground">#{rank}</div>
          <div className="min-w-0 flex-1">
            <div className="mb-1 text-[16px] leading-snug font-medium">
              {job.job_title || "Untitled role"}
              {isTop && (
                <Badge variant="outline" className="ml-2 bg-primary/15 text-primary">
                  <SparklesIcon />
                  Top Match
                </Badge>
              )}
            </div>
            <div className="mb-3 text-[13px] text-muted-foreground">
              {job.company || "Company not listed"}
            </div>
            <div className="flex flex-wrap gap-1.5">
              {job.location && (
                <Badge variant="outline" className="bg-chart-2/15 text-chart-2">
                  <MapPinIcon />
                  {job.location}
                </Badge>
              )}
              {job.salary_range && (
                <Badge variant="outline" className="bg-chart-3/15 text-chart-3">
                  <TakaSignIcon />
                  {job.salary_range}
                </Badge>
              )}
              {job.deadline && (
                <Badge variant="outline" className="bg-chart-4/15 text-chart-4">
                  <CalendarIcon />
                  {formatDeadline(job.deadline)}
                </Badge>
              )}
            </div>
          </div>
          <div className="flex shrink-0 flex-col items-end justify-between">
            <div
              className={cn(
                "text-xl font-semibold",
                score >= 75 ? "text-primary" : score >= 50 ? "text-chart-4" : "text-destructive",
              )}
            >
              {score}
              <span className="text-sm text-muted-foreground">%</span>
            </div>
            <Button
              variant="ghost"
              size="icon-sm"
              onClick={handleCardClick}
              aria-label={`${job.job_title}, ${score}% relative fit. ${expanded ? "Collapse" : "Expand"} details`}
              aria-expanded={expanded}
              aria-controls={`details-${job.job_id}`}
              className={cn("transition-transform duration-300", expanded && "rotate-180")}
            >
              <ChevronDownIcon />
            </Button>
          </div>
        </div>

        <JobDetails job={job} expanded={expanded} isDemo={isDemo} />
      </CardContent>
    </Card>
  );
}

function JobDetails({
  job,
  expanded,
  isDemo,
}: {
  job: JobMatch;
  expanded: boolean;
  isDemo: boolean;
}) {
  const breakdown = job.breakdown;
  const compareIds = useRecruitmentStore((state) => state.compareIds);
  const toggleCompare = useRecruitmentStore((state) => state.toggleCompare);
  const savedJobs = useRecruitmentStore((state) => state.savedJobs);
  const toggleSaveJob = useRecruitmentStore((state) => state.toggleSaveJob);
  const authToken = useRecruitmentStore((state) => state.authToken);
  const language = useRecruitmentStore((state) => state.language);
  const t = TRANSLATIONS[language];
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
    <div
      id={`details-${job.job_id}`}
      hidden={!expanded}
      className={cn(
        "overflow-hidden transition-all duration-300 ease-out",
        expanded ? "max-h-max translate-y-2 opacity-100" : "max-h-0 translate-y-0 opacity-0",
      )}
    >
      <div className="border-t px-6 py-5">
        <div className="mb-3.5 text-[11px] font-medium tracking-wider text-muted-foreground uppercase">
          Score breakdown
        </div>

        <div className="mb-4 grid grid-cols-2 gap-3.5 sm:grid-cols-3">
          <BreakdownBar label="Skill" value={breakdown.skill_match} />
          <BreakdownBar label="Experience" value={breakdown.experience_match} />
          <BreakdownBar label="Education" value={breakdown.education_match} />
          <BreakdownBar label="Semantic" value={breakdown.semantic_match} />
          <BreakdownBar label="Keyword" value={breakdown.keyword_match} />
          {breakdown.title_match !== undefined && (
            <BreakdownBar label="Role Title" value={breakdown.title_match} />
          )}
          <BreakdownBar label="Location" value={breakdown.location_match} />
        </div>

        <p className="mb-4 text-xs text-muted-foreground">
          Unknown or inapplicable components are excluded from the overall score.
        </p>
        <div className="mb-4 flex flex-col gap-3">
          <SkillEvidence label="Matched skills" skills={job.matched_skills} />
          <SkillEvidence label="Skills without CV evidence" skills={job.missing_skills} />
          {job.requirement_gaps.length > 0 && (
            <Alert>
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
        </div>

        <div className="mb-4 flex flex-wrap items-center gap-2">
          <Button
            type="button"
            variant={isSaved ? "secondary" : "outline"}
            size="sm"
            onClick={handleToggleSave}
          >
            {isSaved ? (
              <BookmarkCheckIcon className="size-4" />
            ) : (
              <BookmarkIcon className="size-4" />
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
            <GitCompareArrowsIcon className="size-4" />
            {isCompared ? `${t.compareSelected} ✓` : t.compareSelected}
          </Button>
        </div>

        <div className="mb-4 space-y-3">
          <JobDetailPanel jobId={job.job_id} isDemo={isDemo} />
          <CareerAdvisorPanel job={job} isDemo={isDemo} />
        </div>

        <Separator className="mb-3.5" />

        <div className="mb-1 flex items-center gap-2">
          {job.job_id && !isDemo && (
            <Button
              variant="outline"
              size="sm"
              onClick={(event) => {
                event.stopPropagation();
                window.open(
                  `https://jobs.bdjobs.com/jobdetails?id=${encodeURIComponent(job.job_id)}`,
                  "_blank",
                  "noopener,noreferrer",
                );
              }}
            >
              View on BDJobs
              <ExternalLinkIcon />
            </Button>
          )}

          <span className="ml-auto flex items-center gap-1 text-[11px] text-muted-foreground">
            ID: {job.job_id || <MinusIcon size={14} />}
          </span>
        </div>
      </div>
    </div>
  );
}

function SkillEvidence({ label, skills }: { label: string; skills: string[] }) {
  return (
    <div>
      <p className="mb-2 text-xs text-muted-foreground">{label}</p>
      <div className="flex flex-wrap gap-1.5">
        {skills.length ? (
          skills.map((skill) => (
            <Badge key={skill} variant="secondary">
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
  return (
    <div>
      {/* Label Row */}
      <div className="mb-1 flex items-baseline justify-between">
        <span className="text-[11px] tracking-wider text-muted-foreground uppercase">{label}</span>
        <span className="text-xs font-medium">
          {known ? `${Math.round(value)}%` : "Unknown / N/A"}
        </span>
      </div>

      {/* Bar */}
      {known && (
        <div className="h-1 overflow-hidden rounded bg-border">
          <div
            className={cn(
              "h-full rounded bg-primary transition-all duration-500 ease-out",
              value >= 70 ? "bg-primary" : value >= 50 ? "bg-chart-4/80" : "bg-destructive",
            )}
            style={{ width: `${value}%` }}
          />
        </div>
      )}
    </div>
  );
}
