import { FileTextIcon, RefreshCwIcon } from "lucide-react";
import { useCallback, useEffect, useState } from "react";

import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Skeleton } from "@/components/ui/skeleton";
import { TRANSLATIONS } from "@/i18n/translations";
import { errorMessage, fetchJobDetail } from "@/lib/api";
import { useRecruitmentStore } from "@/lib/store";
import type { JobDetail } from "@/lib/types";

export function JobDetailPanel({
  jobId,
  isDemo,
  autoLoad = false,
}: {
  jobId: string;
  isDemo: boolean;
  autoLoad?: boolean;
}) {
  const language = useRecruitmentStore((state) => state.language);
  const t = TRANSLATIONS[language];
  const [detail, setDetail] = useState<JobDetail | null>(null);
  const [loading, setLoading] = useState(autoLoad && !isDemo);
  const [error, setError] = useState<string | null>(null);

  const handleFetch = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      setDetail(await fetchJobDetail(jobId));
    } catch (err) {
      setError(errorMessage(err));
    } finally {
      setLoading(false);
    }
  }, [jobId]);

  useEffect(() => {
    if (!autoLoad || isDemo) return undefined;
    let active = true;
    fetchJobDetail(jobId)
      .then((data) => {
        if (active) setDetail(data);
      })
      .catch((err) => {
        if (active) setError(errorMessage(err));
      })
      .finally(() => {
        if (active) setLoading(false);
      });
    return () => {
      active = false;
    };
  }, [autoLoad, isDemo, jobId]);

  if (isDemo) {
    return (
      <Alert>
        <AlertDescription>
          Demo mode uses illustrative listings. Upload a real CV or build a profile with a live
          backend to load full job descriptions.
        </AlertDescription>
      </Alert>
    );
  }

  if (loading) {
    return (
      <div className="flex flex-col gap-3 rounded-lg border border-border p-4">
        <div className="flex gap-2">
          <Skeleton className="h-5 w-16" />
          <Skeleton className="h-5 w-20" />
          <Skeleton className="h-5 w-24" />
        </div>
        <Skeleton className="h-4 w-3/4" />
        <Skeleton className="h-24 w-full" />
      </div>
    );
  }

  if (error) {
    return (
      <div className="flex flex-col gap-3">
        <Alert variant="destructive">
          <AlertDescription>{error}</AlertDescription>
        </Alert>
        <div>
          <Button type="button" variant="outline" size="sm" onClick={handleFetch}>
            <RefreshCwIcon data-icon="inline-start" />
            Retry
          </Button>
        </div>
      </div>
    );
  }

  if (!detail) {
    return (
      <div>
        <Button type="button" variant="outline" size="sm" onClick={handleFetch}>
          <FileTextIcon data-icon="inline-start" />
          {t.fullDetails}
        </Button>
      </div>
    );
  }

  return (
    <div className="flex flex-col gap-3 rounded-lg border border-border bg-muted/30 p-4 text-sm">
      <div className="flex flex-wrap gap-1.5">
        {detail.workplace !== "unknown" && (
          <Badge variant="outline" className="capitalize">
            {detail.workplace}
          </Badge>
        )}
        {detail.nature && <Badge variant="outline">{detail.nature}</Badge>}
        {detail.sector && (
          <Badge variant="secondary" className="capitalize">
            {detail.sector.replace(/_/g, " ")}
          </Badge>
        )}
        {detail.seniority && detail.seniority !== "unknown" && (
          <Badge variant="secondary" className="capitalize">
            {detail.seniority}
          </Badge>
        )}
      </div>
      {detail.education_requirements && (
        <div className="text-xs">
          <span className="font-semibold text-muted-foreground">Education: </span>
          <span className="text-foreground">{detail.education_requirements}</span>
        </div>
      )}
      {detail.description && (
        <p className="text-xs leading-relaxed whitespace-pre-line text-muted-foreground">
          {detail.description}
        </p>
      )}
    </div>
  );
}
