import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import { formatDeadline } from "@/lib/results";
import type { JobMatch } from "@/lib/types";
import { XIcon } from "lucide-react";

export function JobComparePanel({
  jobs,
  onClear,
}: {
  jobs: JobMatch[];
  onClear: () => void;
}) {
  if (jobs.length < 2) return null;

  return (
    <Card className="border-primary/30 mb-6">
      <CardHeader className="flex flex-row items-center justify-between gap-2 pb-3">
        <CardTitle className="text-base">Side-by-Side Comparison ({jobs.length})</CardTitle>
        <Button type="button" variant="ghost" size="sm" onClick={onClear}>
          <XIcon className="size-4" /> Clear
        </Button>
      </CardHeader>
      <CardContent className="overflow-x-auto">
        <table className="w-full text-left text-xs">
          <thead>
            <tr className="border-border border-b">
              <th className="text-muted-foreground py-2 pr-3 font-medium">Dimension</th>
              {jobs.map((job) => (
                <th key={job.job_id} className="min-w-44 py-2 pr-3 font-semibold">
                  {job.job_title}
                  <div className="text-muted-foreground font-normal">{job.company}</div>
                </th>
              ))}
            </tr>
          </thead>
          <tbody className="divide-border divide-y">
            <tr>
              <td className="text-muted-foreground py-2 pr-3">Overall Fit</td>
              {jobs.map((job) => (
                <td key={job.job_id} className="text-primary py-2 pr-3 font-semibold">
                  {Math.round(job.final_score)}%
                </td>
              ))}
            </tr>
            <tr>
              <td className="text-muted-foreground py-2 pr-3">Location</td>
              {jobs.map((job) => (
                <td key={job.job_id} className="py-2 pr-3">
                  {job.location || "—"}
                </td>
              ))}
            </tr>
            <tr>
              <td className="text-muted-foreground py-2 pr-3">Salary</td>
              {jobs.map((job) => (
                <td key={job.job_id} className="py-2 pr-3">
                  {job.salary_range || "Not listed"}
                </td>
              ))}
            </tr>
            <tr>
              <td className="text-muted-foreground py-2 pr-3">Deadline</td>
              {jobs.map((job) => (
                <td key={job.job_id} className="py-2 pr-3">
                  {formatDeadline(job.deadline)}
                </td>
              ))}
            </tr>
            <tr>
              <td className="text-muted-foreground py-2 pr-3">Matched Skills</td>
              {jobs.map((job) => (
                <td key={job.job_id} className="py-2 pr-3">
                  <div className="flex flex-wrap gap-1">
                    {job.matched_skills.length ? (
                      job.matched_skills.slice(0, 6).map((s) => (
                        <Badge key={s} variant="secondary" className="text-[11px]">
                          {s}
                        </Badge>
                      ))
                    ) : (
                      <span className="text-muted-foreground">None</span>
                    )}
                  </div>
                </td>
              ))}
            </tr>
            <tr>
              <td className="text-muted-foreground py-2 pr-3">Missing Skills</td>
              {jobs.map((job) => (
                <td key={job.job_id} className="py-2 pr-3">
                  <div className="flex flex-wrap gap-1">
                    {job.missing_skills.length ? (
                      job.missing_skills.slice(0, 6).map((s) => (
                        <Badge key={s} variant="outline" className="text-[11px]">
                          {s}
                        </Badge>
                      ))
                    ) : (
                      <span className="text-muted-foreground">None</span>
                    )}
                  </div>
                </td>
              ))}
            </tr>
          </tbody>
        </table>
      </CardContent>
    </Card>
  );
}
