import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Progress } from "@/components/ui/progress";
import { Spinner } from "@/components/ui/spinner";
import { TRANSLATIONS } from "@/i18n/translations";
import { useRecruitmentStore } from "@/lib/store";

export function ProgressView({
  type,
  onCancel,
}: {
  type: "parse" | "match";
  onCancel: () => void;
}) {
  const language = useRecruitmentStore((state) => state.language);
  const t = TRANSLATIONS[language];

  return (
    <Card className="mx-auto max-w-lg" aria-busy="true">
      <CardHeader className="justify-items-center text-center">
        <div className="flex size-12 items-center justify-center rounded-full bg-accent text-primary">
          <Spinner className="size-6" />
        </div>
        <CardTitle className="text-lg">
          {type === "parse" ? t.analyzingCv : t.rankingJobs}
        </CardTitle>
        <CardDescription role="status">
          {type === "parse" ? t.analyzingCvDesc : t.rankingJobsDesc}
        </CardDescription>
      </CardHeader>
      <CardContent>
        <Progress value={null} aria-label="In progress" />
      </CardContent>
      <CardFooter className="justify-center">
        <Button type="button" variant="outline" onClick={onCancel}>
          {t.cancel}
        </Button>
      </CardFooter>
    </Card>
  );
}
