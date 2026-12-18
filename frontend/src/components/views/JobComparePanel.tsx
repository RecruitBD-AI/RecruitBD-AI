import { GitCompareArrowsIcon, XIcon } from "lucide-react";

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
  Table,
  TableBody,
  TableCell,
  TableHead,
  TableHeader,
  TableRow,
} from "@/components/ui/table";
import { TRANSLATIONS } from "@/i18n/translations";
import { formatDeadline } from "@/lib/results";
import { useRecruitmentStore } from "@/lib/store";
import type { JobMatch } from "@/lib/types";

export function JobComparePanel({ jobs, onClear }: { jobs: JobMatch[]; onClear: () => void }) {
  const language = useRecruitmentStore((state) => state.language);
  const t = TRANSLATIONS[language];
  if (jobs.length === 0) return null;

  if (jobs.length === 1) {
    return (
      <Card size="sm" className="border-primary/30 bg-accent/40">
        <CardContent className="flex flex-wrap items-center justify-between gap-2">
          <div className="flex items-center gap-2 text-sm">
            <GitCompareArrowsIcon className="size-4 text-primary" />
            <span>
              <strong className="font-medium">{jobs[0].job_title}</strong> selected — choose 1 or 2
              more jobs to compare side by side.
            </span>
          </div>
          <Button type="button" variant="ghost" size="sm" onClick={onClear}>
            <XIcon data-icon="inline-start" />
            Clear
          </Button>
        </CardContent>
      </Card>
    );
  }

  return (
    <Card className="border-primary/30">
      <CardHeader>
        <CardTitle>
          {t.compareTitle} ({jobs.length}/3)
        </CardTitle>
        <CardDescription>{t.compareDesc}</CardDescription>
        <CardAction>
          <Button type="button" variant="ghost" size="sm" onClick={onClear}>
            <XIcon data-icon="inline-start" />
            Clear
          </Button>
        </CardAction>
      </CardHeader>
      <CardContent>
        <Table>
          <TableHeader>
            <TableRow>
              <TableHead className="w-36 text-muted-foreground">Dimension</TableHead>
              {jobs.map((job) => (
                <TableHead key={job.job_id} className="min-w-44 whitespace-normal">
                  <div className="font-semibold text-foreground">{job.job_title}</div>
                  <div className="text-xs font-normal text-muted-foreground">{job.company}</div>
                </TableHead>
              ))}
            </TableRow>
          </TableHeader>
          <TableBody>
            <TableRow>
              <TableCell className="text-muted-foreground">Overall fit</TableCell>
              {jobs.map((job) => (
                <TableCell key={job.job_id} className="font-semibold text-primary tabular-nums">
                  {Math.round(job.final_score)}%
                </TableCell>
              ))}
            </TableRow>
            <TableRow>
              <TableCell className="text-muted-foreground">Location</TableCell>
              {jobs.map((job) => (
                <TableCell key={job.job_id} className="whitespace-normal">
                  {job.location || "—"}
                </TableCell>
              ))}
            </TableRow>
            <TableRow>
              <TableCell className="text-muted-foreground">Salary</TableCell>
              {jobs.map((job) => (
                <TableCell key={job.job_id} className="whitespace-normal">
                  {job.salary_range || "Not listed"}
                </TableCell>
              ))}
            </TableRow>
            <TableRow>
              <TableCell className="text-muted-foreground">Deadline</TableCell>
              {jobs.map((job) => (
                <TableCell key={job.job_id} className="tabular-nums">
                  {formatDeadline(job.deadline)}
                </TableCell>
              ))}
            </TableRow>
            <TableRow>
              <TableCell className="text-muted-foreground">Matched skills</TableCell>
              {jobs.map((job) => (
                <TableCell key={job.job_id} className="whitespace-normal">
                  <div className="flex flex-wrap gap-1">
                    {job.matched_skills.length ? (
                      job.matched_skills.slice(0, 6).map((s) => (
                        <Badge key={s} variant="secondary" className="font-normal">
                          {s}
                        </Badge>
                      ))
                    ) : (
                      <span className="text-muted-foreground">None</span>
                    )}
                  </div>
                </TableCell>
              ))}
            </TableRow>
            <TableRow>
              <TableCell className="text-muted-foreground">Missing skills</TableCell>
              {jobs.map((job) => (
                <TableCell key={job.job_id} className="whitespace-normal">
                  <div className="flex flex-wrap gap-1">
                    {job.missing_skills.length ? (
                      job.missing_skills.slice(0, 6).map((s) => (
                        <Badge key={s} variant="outline" className="font-normal">
                          {s}
                        </Badge>
                      ))
                    ) : (
                      <span className="text-muted-foreground">None</span>
                    )}
                  </div>
                </TableCell>
              ))}
            </TableRow>
          </TableBody>
        </Table>
      </CardContent>
    </Card>
  );
}
