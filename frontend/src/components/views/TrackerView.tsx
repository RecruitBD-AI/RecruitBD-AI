import { useState } from "react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { TRANSLATIONS } from "@/i18n/translations";
import {
  deleteSavedJobRemote,
  errorMessage,
  fetchSavedJobs,
  patchSavedJobRemote,
} from "@/lib/api";
import { formatDeadline } from "@/lib/results";
import { useRecruitmentStore } from "@/lib/store";
import {
  isSupabaseConfigured,
  signInWithPassword,
  signUpWithPassword,
} from "@/lib/supabase-auth";
import type { SavedJobStatus } from "@/lib/types";
import { ArrowLeftIcon, ExternalLinkIcon, LogInIcon, LogOutIcon, Trash2Icon } from "lucide-react";

const STATUSES: SavedJobStatus[] = ["saved", "applied", "interviewing", "offer", "rejected"];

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
    <div className="animate-fade-in-up space-y-6">
      <div className="flex flex-wrap items-center justify-between gap-3">
        <div>
          <h2 className="text-2xl font-semibold">{t.trackerTitle}</h2>
          <p className="text-muted-foreground text-sm">
            {authEmail
              ? `Synced with account: ${authEmail}`
              : "Session-only tracker (no browser storage). Sign in when Supabase is configured to sync across devices."}
          </p>
        </div>
        <div className="flex items-center gap-2">
          {authToken && (
            <Button
              variant="outline"
              size="sm"
              onClick={() => {
                setAuthSession(null, null);
              }}
            >
              <LogOutIcon className="size-4" /> Sign out
            </Button>
          )}
          <Button variant="outline" size="sm" onClick={onBack}>
            <ArrowLeftIcon className="size-4" /> {t.back}
          </Button>
        </div>
      </div>

      {isSupabaseConfigured && !authToken && (
        <Card>
          <CardHeader className="pb-3">
            <CardTitle className="text-base">Sync saved jobs with your account</CardTitle>
            <CardDescription>
              Optional Supabase account sign-in to keep your application tracker synced securely via
              Row-Level Security.
            </CardDescription>
          </CardHeader>
          <CardContent className="space-y-3">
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
            <div className="flex flex-wrap gap-2">
              <Input
                type="email"
                placeholder="Email"
                value={email}
                onChange={(e) => setEmail(e.target.value)}
                className="min-w-52 flex-1"
              />
              <Input
                type="password"
                placeholder="Password"
                value={password}
                onChange={(e) => setPassword(e.target.value)}
                className="min-w-44 flex-1"
              />
              <Button disabled={busy || !email || !password} onClick={() => handleAuth("signin")}>
                <LogInIcon className="size-4" /> Sign in
              </Button>
              <Button
                variant="outline"
                disabled={busy || !email || !password}
                onClick={() => handleAuth("signup")}
              >
                Create account
              </Button>
            </div>
          </CardContent>
        </Card>
      )}

      {/* Pipeline Summary */}
      <div className="grid grid-cols-2 gap-3 sm:grid-cols-5">
        {STATUSES.map((status) => (
          <Card key={status} className="px-4 py-3">
            <div className="text-muted-foreground text-[11px] uppercase">
              {statusLabels[status]}
            </div>
            <div className="text-xl font-semibold">
              {savedJobs.filter((j) => j.status === status).length}
            </div>
          </Card>
        ))}
      </div>

      {savedJobs.length === 0 ? (
        <Card className="p-8 text-center">
          <p className="text-muted-foreground text-sm">{t.trackerEmpty}</p>
        </Card>
      ) : (
        <div className="space-y-3">
          {savedJobs.map((job) => (
            <Card key={job.job_id} className="p-5">
              <div className="flex flex-wrap items-start justify-between gap-3">
                <div className="min-w-0 flex-1">
                  <div className="flex flex-wrap items-center gap-2">
                    <h3 className="text-base font-semibold">{job.job_title}</h3>
                    {job.match_score != null && (
                      <Badge variant="secondary">{Math.round(job.match_score)}% fit</Badge>
                    )}
                  </div>
                  <p className="text-muted-foreground text-xs">
                    {job.company || "Company not listed"}
                    {job.location ? ` · ${job.location}` : ""}
                    {job.deadline ? ` · Deadline: ${formatDeadline(job.deadline)}` : ""}
                  </p>
                </div>
                <div className="flex items-center gap-2">
                  <Select
                    items={STATUSES.map((s) => ({ label: statusLabels[s], value: s }))}
                    value={job.status}
                    onValueChange={(val) => {
                      if (val) void handleStatusChange(job.job_id, val as SavedJobStatus);
                    }}
                  >
                    <SelectTrigger className="w-36">
                      <SelectValue />
                    </SelectTrigger>
                    <SelectContent>
                      <SelectGroup>
                        {STATUSES.map((s) => (
                          <SelectItem key={s} value={s}>
                            {statusLabels[s]}
                          </SelectItem>
                        ))}
                      </SelectGroup>
                    </SelectContent>
                  </Select>
                  {/^\d+$/.test(job.job_id) && (
                    <Button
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
                      <ExternalLinkIcon className="size-4" />
                    </Button>
                  )}
                  <Button
                    variant="ghost"
                    size="icon-sm"
                    aria-label="Remove saved job"
                    className="text-destructive"
                    onClick={() => void handleRemove(job.job_id)}
                  >
                    <Trash2Icon className="size-4" />
                  </Button>
                </div>
              </div>
              <Textarea
                className="mt-3 text-xs"
                rows={2}
                placeholder="Application notes, interview dates, recruiter contact…"
                value={job.notes}
                onChange={(e) => updateSavedJobLocal(job.job_id, { notes: e.target.value })}
                onBlur={(e) => void handleNotesBlur(job.job_id, e.target.value)}
              />
            </Card>
          ))}
        </div>
      )}
    </div>
  );
}
