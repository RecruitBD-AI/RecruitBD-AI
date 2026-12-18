import { LoaderCircleIcon, SparklesIcon } from "lucide-react";
import { useState } from "react";

import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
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
              : `Your profile aligns strongly (${Math.round(job.final_score)}%) with ${job.job_title} based on your matched core skills.`,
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
      <div className="space-y-2">
        <Button
          type="button"
          variant="secondary"
          size="sm"
          disabled={loading || !cv}
          onClick={handleLoad}
        >
          {loading ? (
            <LoaderCircleIcon className="size-4 animate-spin" />
          ) : (
            <SparklesIcon className="size-4" />
          )}
          {loading ? t.loadingAdvice : t.getAdvice}
        </Button>
        {error && (
          <Alert variant="destructive">
            <AlertDescription>{error}</AlertDescription>
          </Alert>
        )}
      </div>
    );
  }

  return (
    <div className="space-y-3 rounded-md border border-primary/20 bg-primary/5 p-4 text-xs">
      <div className="flex items-center justify-between gap-2">
        <span className="flex items-center gap-1.5 font-semibold text-primary">
          <SparklesIcon className="size-4" /> {t.careerAdvisor}
        </span>
        <Button type="button" variant="ghost" size="sm" disabled={loading} onClick={handleLoad}>
          Refresh
        </Button>
      </div>
      <p className="text-sm leading-relaxed text-foreground">{advice.fit_summary}</p>
      {advice.strengths.length > 0 && (
        <div>
          <p className="mb-1 font-medium text-muted-foreground uppercase">{t.strengths}</p>
          <ul className="list-disc space-y-1 pl-4">
            {advice.strengths.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      )}
      {advice.cv_improvements.length > 0 && (
        <div>
          <p className="mb-1 font-medium text-muted-foreground uppercase">{t.cvImprovements}</p>
          <ul className="list-disc space-y-1 pl-4">
            {advice.cv_improvements.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      )}
      {advice.skill_roadmap.length > 0 && (
        <div>
          <p className="mb-1 font-medium text-muted-foreground uppercase">{t.skillRoadmap}</p>
          <ul className="list-disc space-y-1 pl-4">
            {advice.skill_roadmap.map((item) => (
              <li key={item}>{item}</li>
            ))}
          </ul>
        </div>
      )}
      <p className="text-muted-foreground italic">{advice.disclaimer}</p>
    </div>
  );
}
