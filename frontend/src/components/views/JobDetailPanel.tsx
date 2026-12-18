import { FileTextIcon, LoaderCircleIcon } from "lucide-react";
import { useState } from "react";

import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { TRANSLATIONS } from "@/i18n/translations";
import { errorMessage, fetchJobDetail } from "@/lib/api";
import { useRecruitmentStore } from "@/lib/store";
import type { JobDetail } from "@/lib/types";

export function JobDetailPanel({ jobId, isDemo }: { jobId: string; isDemo: boolean }) {
  const language = useRecruitmentStore((state) => state.language);
  const t = TRANSLATIONS[language];
  const [detail, setDetail] = useState<JobDetail | null>(null);
  const [loading, setLoading] = useState(false);
  const [error, setError] = useState<string | null>(null);

  if (isDemo) return null;

  const handleFetch = async () => {
    setLoading(true);
    setError(null);
    try {
      setDetail(await fetchJobDetail(jobId));
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  };

  if (!detail) {
    return (
      <div className="space-y-2">
        <Button type="button" variant="outline" size="sm" disabled={loading} onClick={handleFetch}>
          {loading ? (
            <LoaderCircleIcon className="size-4 animate-spin" />
          ) : (
            <FileTextIcon className="size-4" />
          )}
          {t.fullDetails}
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
    <div className="space-y-2 rounded-md border border-border bg-muted/30 p-4 text-xs">
      <div className="flex flex-wrap gap-1.5">
        {detail.workplace !== "unknown" && <Badge variant="outline">{detail.workplace}</Badge>}
        {detail.nature && <Badge variant="outline">{detail.nature}</Badge>}
        {detail.sector && <Badge variant="secondary">{detail.sector.replace(/_/g, " ")}</Badge>}
        {detail.seniority && detail.seniority !== "unknown" && (
          <Badge variant="secondary">{detail.seniority}</Badge>
        )}
      </div>
      {detail.education_requirements && (
        <div>
          <span className="font-semibold text-muted-foreground">Education: </span>
          <span>{detail.education_requirements}</span>
        </div>
      )}
      {detail.description && (
        <p className="leading-relaxed whitespace-pre-line text-muted-foreground">
          {detail.description}
        </p>
      )}
    </div>
  );
}
