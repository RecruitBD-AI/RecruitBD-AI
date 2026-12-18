import {
  ArrowLeftIcon,
  BookmarkIcon,
  CalendarIcon,
  ExternalLinkIcon,
  LogInIcon,
  LogOutIcon,
  MapPinIcon,
  Trash2Icon,
} from "lucide-react";
import { useState } from "react";

import { TakaSignIcon } from "@/components/icons/taka";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardAction,
  CardContent,
  CardDescription,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import {
  Empty,
  EmptyContent,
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
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Spinner } from "@/components/ui/spinner";
import { Tabs, TabsList, TabsTrigger } from "@/components/ui/tabs";
import { Textarea } from "@/components/ui/textarea";
import { TRANSLATIONS } from "@/i18n/translations";
import { deleteSavedJobRemote, errorMessage, fetchSavedJobs, patchSavedJobRemote } from "@/lib/api";
import { formatDeadline } from "@/lib/results";
import { useRecruitmentStore } from "@/lib/store";
import { isSupabaseConfigured, signInWithPassword, signUpWithPassword } from "@/lib/supabase-auth";
import type { SavedJobStatus } from "@/lib/types";

const STATUSES: SavedJobStatus[] = ["saved", "applied", "interviewing", "offer", "rejected"];
type FilterTab = "all" | SavedJobStatus;

function isSavedJobStatus(value: unknown): value is SavedJobStatus {
  return (
    value === "saved" ||
    value === "applied" ||
    value === "interviewing" ||
    value === "offer" ||
    value === "rejected"
  );
}

function isFilterTab(value: unknown): value is FilterTab {
  return value === "all" || isSavedJobStatus(value);
}

export function TrackerView({ onBack }: { onBack: () => void }) {
  const language = useRecruitmentStore((state) => state.language);
  const savedJobs = useRecruitmentStore((state) => state.savedJobs);
  const authToken = useRecruitmentStore((state) => state.authToken);
  const authEmail = useRecruitmentStore((state) => state.authEmail);
  const setAuthSession = useRecruitmentStore((state) => state.setAuthSession);
  const setSavedJobs = useRecruitmentStore((state) => state.setSavedJobs);
  const updateSavedJobLocal = useRecruitmentStore((state) => state.updateSavedJobLocal);
  const removeSavedJobLocal = useRecruitmentStore((state) => state.removeSavedJobLocal);
  const t = TRANSLATIONS[language];

  const [activeTab, setActiveTab] = useState<FilterTab>("all");
  const [email, setEmail] = useState("");
  const [password, setPassword] = useState("");
  const [authError, setAuthError] = useState<string | null>(null);
  const [authNotice, setAuthNotice] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const statusLabels: Record<SavedJobStatus, string> = {
    saved: t.statusSaved,
    applied: t.statusApplied,
    interviewing: t.statusInterviewing,
    offer: t.statusOffer,
    rejected: t.statusRejected,
  };

  const statusItems = STATUSES.map((s) => ({ label: statusLabels[s], value: s }));

  const filteredJobs =
    activeTab === "all" ? savedJobs : savedJobs.filter((j) => j.status === activeTab);

  const handleAuth = async (mode: "signin" | "signup") => {
    setBusy(true);
    setAuthError(null);
    setAuthNotice(null);
    try {
      const session =
        mode === "signin"
          ? await signInWithPassword(email, password)
          : await signUpWithPassword(email, password);
      if (!session) {
        setAuthNotice("Check your email to confirm your account, then sign in.");
        return;
      }
      setAuthSession(session.accessToken, session.email);
      const remote = await fetchSavedJobs(session.accessToken);
      setSavedJobs(remote);
      setPassword("");
    } catch (err) {
      setAuthError(errorMessage(err));
    } finally {
      setBusy(false);
    }
  };

  const handleStatusChange = async (jobId: string, status: SavedJobStatus) => {
    updateSavedJobLocal(jobId, { status });
    if (authToken) {
      await patchSavedJobRemote(authToken, jobId, { status }).catch(() => null);
    }
  };

  const handleNotesBlur = async (jobId: string, notes: string) => {
    if (authToken) {
      await patchSavedJobRemote(authToken, jobId, { notes }).catch(() => null);
    }
  };

  const handleRemove = async (jobId: string) => {
    removeSavedJobLocal(jobId);
    if (authToken) {
      await deleteSavedJobRemote(authToken, jobId).catch(() => null);
    }
  };

  return (
    <div className="flex animate-fade-in-up flex-col gap-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div className="flex flex-col gap-1">
          <h1 className="text-2xl font-semibold tracking-tight text-foreground">
            {t.trackerTitle}
          </h1>
          <p className="text-sm text-muted-foreground">
            {authEmail ? `Synced with account: ${authEmail}` : t.trackerLocalDesc}
          </p>
        </div>
        <div className="flex items-center gap-2">
          {authToken && (
            <Button
              type="button"
              variant="outline"
              size="sm"
              onClick={() => {
                setAuthSession(null, null);
              }}
            >
              <LogOutIcon data-icon="inline-start" />
              Sign out
            </Button>
          )}
          <Button type="button" variant="outline" size="sm" onClick={onBack}>
            <ArrowLeftIcon data-icon="inline-start" />
            {t.back}
          </Button>
        </div>
      </div>

      {isSupabaseConfigured && !authToken && (
        <Card>
          <CardHeader>
            <CardTitle>Sync saved jobs with your account</CardTitle>
            <CardDescription>
              Optional Supabase account sign-in to keep your application tracker synced via
              Row-Level Security.
            </CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-4">
            {authError && (
              <Alert variant="destructive">
                <AlertDescription>{authError}</AlertDescription>
              </Alert>
            )}
            {authNotice && (
              <Alert>
                <AlertDescription>{authNotice}</AlertDescription>
              </Alert>
            )}
            <FieldGroup className="flex flex-col gap-3 sm:flex-row sm:items-end">
              <Field className="flex-1">
                <FieldLabel htmlFor="tracker-email">Email</FieldLabel>
                <Input
                  id="tracker-email"
                  type="email"
                  placeholder="you@example.com"
                  value={email}
                  onChange={(e) => setEmail(e.target.value)}
                />
              </Field>
              <Field className="flex-1">
                <FieldLabel htmlFor="tracker-password">Password</FieldLabel>
                <Input
                  id="tracker-password"
                  type="password"
                  placeholder="Password"
                  value={password}
                  onChange={(e) => setPassword(e.target.value)}
                />
              </Field>
              <div className="flex gap-2">
                <Button
                  type="button"
                  disabled={busy || !email || !password}
                  onClick={() => handleAuth("signin")}
                >
                  {busy ? (
                    <Spinner data-icon="inline-start" />
                  ) : (
                    <LogInIcon data-icon="inline-start" />
                  )}
                  Sign in
                </Button>
                <Button
                  type="button"
                  variant="outline"
                  disabled={busy || !email || !password}
                  onClick={() => handleAuth("signup")}
                >
                  Create account
                </Button>
              </div>
            </FieldGroup>
          </CardContent>
        </Card>
      )}

      <Tabs
        value={activeTab}
        onValueChange={(val) => {
          if (isFilterTab(val)) {
            setActiveTab(val);
          }
        }}
      >
        <TabsList className="w-full flex-wrap justify-start gap-1 p-1 group-data-horizontal/tabs:h-auto">
          <TabsTrigger value="all" className="h-auto flex-none gap-1.5 px-3 py-1.5">
            <span>{t.allStatuses}</span>
            <Badge
              variant="outline"
              className="bg-background/80 px-1.5 py-0 text-[11px] tabular-nums"
            >
              {savedJobs.length}
            </Badge>
          </TabsTrigger>
          {STATUSES.map((status) => {
            const count = savedJobs.filter((j) => j.status === status).length;
            return (
              <TabsTrigger
                key={status}
                value={status}
                className="h-auto flex-none gap-1.5 px-3 py-1.5"
              >
                <span>{statusLabels[status]}</span>
                <Badge
                  variant="outline"
                  className="bg-background/80 px-1.5 py-0 text-[11px] tabular-nums"
                >
                  {count}
                </Badge>
              </TabsTrigger>
            );
          })}
        </TabsList>
      </Tabs>

      {filteredJobs.length === 0 ? (
        <Empty className="border border-border">
          <EmptyHeader>
            <EmptyMedia variant="icon">
              <BookmarkIcon />
            </EmptyMedia>
            <EmptyTitle>
              {savedJobs.length === 0 || activeTab === "all"
                ? "No saved jobs yet"
                : `No jobs marked "${statusLabels[activeTab]}"`}
            </EmptyTitle>
            <EmptyDescription>
              {savedJobs.length === 0
                ? t.trackerEmpty
                : "Switch to All or update an application's status to see it here."}
            </EmptyDescription>
          </EmptyHeader>
          <EmptyContent>
            {savedJobs.length === 0 ? (
              <Button type="button" variant="outline" onClick={onBack}>
                <ArrowLeftIcon data-icon="inline-start" />
                {t.back}
              </Button>
            ) : (
              <Button type="button" variant="outline" onClick={() => setActiveTab("all")}>
                Show all saved jobs
              </Button>
            )}
          </EmptyContent>
        </Empty>
      ) : (
        <div className="flex flex-col gap-3">
          {filteredJobs.map((job) => (
            <Card key={job.job_id}>
              <CardHeader className="flex flex-col gap-3 sm:grid">
                <div className="flex flex-wrap items-center gap-2">
                  <CardTitle>{job.job_title}</CardTitle>
                  {job.match_score != null && (
                    <Badge variant="secondary" className="tabular-nums">
                      {Math.round(job.match_score)}% fit
                    </Badge>
                  )}
                </div>
                <CardDescription className="flex flex-wrap items-center gap-x-4 gap-y-1 text-xs">
                  <span>{job.company || "Company not listed"}</span>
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
                      Deadline {formatDeadline(job.deadline)}
                    </span>
                  )}
                </CardDescription>
                <CardAction className="flex items-center gap-2">
                  <Select
                    items={statusItems}
                    value={job.status}
                    onValueChange={(val) => {
                      if (val) void handleStatusChange(job.job_id, val);
                    }}
                  >
                    <SelectTrigger className="w-36" aria-label={`Status for ${job.job_title}`}>
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectGroup>
                        {statusItems.map((item) => (
                          <SelectItem key={item.value} value={item.value}>
                            {item.label}
                          </SelectItem>
                        ))}
                      </SelectGroup>
                    </SelectContent>
                  </Select>
                  {/^\d+$/.test(job.job_id) && (
                    <Button
                      type="button"
                      variant="outline"
                      size="icon-sm"
                      aria-label="Open on Bdjobs"
                      onClick={() =>
                        window.open(
                          `https://jobs.bdjobs.com/jobdetails?id=${encodeURIComponent(job.job_id)}`,
                          "_blank",
                          "noopener,noreferrer",
                        )
                      }
                    >
                      <ExternalLinkIcon />
                    </Button>
                  )}
                  <Button
                    type="button"
                    variant="ghost"
                    size="icon-sm"
                    aria-label="Remove saved job"
                    className="text-destructive"
                    onClick={() => void handleRemove(job.job_id)}
                  >
                    <Trash2Icon />
                  </Button>
                </CardAction>
              </CardHeader>

              <CardContent>
                <Field>
                  <FieldLabel htmlFor={`notes-${job.job_id}`} className="sr-only">
                    Application notes for {job.job_title}
                  </FieldLabel>
                  <Textarea
                    id={`notes-${job.job_id}`}
                    rows={2}
                    placeholder={t.trackerNotesPlaceholder}
                    value={job.notes}
                    onChange={(e) => updateSavedJobLocal(job.job_id, { notes: e.target.value })}
                    onBlur={(e) => void handleNotesBlur(job.job_id, e.target.value)}
                  />
                </Field>
              </CardContent>
            </Card>
          ))}
        </div>
      )}
    </div>
  );
}
