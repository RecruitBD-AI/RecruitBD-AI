import { RefreshCwIcon, SparklesIcon } from "lucide-react";
import { useState } from "react";

import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import { Spinner } from "@/components/ui/spinner";
import { TRANSLATIONS } from "@/i18n/translations";
import { errorMessage, fetchMatchAdvice } from "@/lib/api";
import { useRecruitmentStore } from "@/lib/store";
import type { JobMatch, MatchAdvice } from "@/lib/types";

export function CareerAdvisorPanel({ job, isDemo }: { job: JobMatch; isDemo: boolean }) {
  const cv = useRecruitmentStore((state) => state.cvDraft);
  const language = useRecruitmentStore((state) => state.language);
  const t = TRANSLATIONS[language];
  const [advice, setAdvice] = useState<MatchAdvice | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  const handleLoad = async () => {
    if (!cv) return;
    setLoading(true);
    setError(null);
    try {
      if (isDemo) {
        setAdvice({
          job_id: job.job_id,
          language,
          fit_summary:
            language === "bn"
              ? `আপনার প্রোফাইল ${job.job_title} পদের সাথে ${Math.round(job.final_score)}% সামঞ্জস্যপূর্ণ।`
              : `Your profile aligns (${Math.round(job.final_score)}%) with ${job.job_title} based on your matched core skills.`,
          strengths: job.matched_skills.length
            ? job.matched_skills.map((s) => `Direct evidence of ${s}`)
            : ["Relevant background summary"],
          cv_improvements: [
            "Quantify measurable outcomes (latency, users, or delivery impact) under your most recent role.",
          ],
          skill_roadmap: job.missing_skills.length
            ? job.missing_skills.map((s) => `Build a small portfolio sample demonstrating ${s}`)
            : ["Review the full listing requirements before applying."],
          disclaimer:
            "Illustrative demo advice. Live advice uses the configured backend AI advisor.",
        });
      } else {
        const result = await fetchMatchAdvice(cv, job.job_id, language);
        setAdvice(result);
      }
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  if (!advice) {
    return (
      <div className="flex flex-col gap-3 rounded-lg border border-border bg-muted/30 p-4">
        <p className="text-sm text-muted-foreground">
          Generate tailored fit notes, CV improvements, and a skill checklist for this role.
        </p>
        <div>
          <Button type="button" variant="secondary" disabled={loading || !cv} onClick={handleLoad}>
            {loading ? (
              <Spinner data-icon="inline-start" />
            ) : (
              <SparklesIcon data-icon="inline-start" />
            )}
            {loading ? t.loadingAdvice : t.getAdvice}
          </Button>
        </div>
        {error && (
          <Alert variant="destructive">
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-4 rounded-lg border border-primary/25 bg-accent/50 p-4 text-sm">
      <div className="flex items-center justify-between gap-2">
        <span className="flex items-center gap-1.5 font-semibold text-primary">
          <SparklesIcon className="size-4" />
          {t.careerAdvisor}
        </span>
        <Button type="button" variant="ghost" size="sm" disabled={loading} onClick={handleLoad}>
          {loading ? (
            <Spinner data-icon="inline-start" />
          ) : (
            <RefreshCwIcon data-icon="inline-start" />
          )}
          Refresh
        </Button>
      </div>

      <p className="leading-relaxed text-foreground">{advice.fit_summary}</p>

      {advice.strengths.length > 0 && (
        <div className="flex flex-col gap-1.5">
          <p className="text-xs font-semibold text-muted-foreground">{t.strengths}</p>
          <ul className="list-disc pl-4 text-xs leading-relaxed text-foreground">
            {advice.strengths.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      )}

      {advice.cv_improvements.length > 0 && (
        <div className="flex flex-col gap-1.5">
          <p className="text-xs font-semibold text-muted-foreground">{t.cvImprovements}</p>
          <ul className="list-disc pl-4 text-xs leading-relaxed text-foreground">
            {advice.cv_improvements.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      )}

      {advice.skill_roadmap.length > 0 && (
        <div className="flex flex-col gap-1.5">
          <p className="text-xs font-semibold text-muted-foreground">{t.skillRoadmap}</p>
          <ul className="list-disc pl-4 text-xs leading-relaxed text-foreground">
            {advice.skill_roadmap.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      )}

      <Separator />
      <p className="text-xs text-muted-foreground">{advice.disclaimer}</p>
    </div>
  );
}
