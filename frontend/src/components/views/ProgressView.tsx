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

export function ProgressView({
  type,
  onCancel,
}: {
  type: "parse" | "match";
  onCancel: () => void;
}) {
  return (
    <Card className="mx-auto max-w-lg" aria-busy="true">
      <CardHeader className="items-center text-center">
        <div className="flex size-12 items-center justify-center rounded-full bg-accent text-primary">
          <Spinner className="size-6" />
        </div>
        <CardTitle className="text-lg">
          {type === "parse" ? "Analyzing your CV…" : "Ranking matching jobs…"}
        </CardTitle>
        <CardDescription role="status">
          {type === "parse"
            ? "Extracting skills, experience, and education into an editable profile."
            : "Comparing your profile and preferences against active Bangladesh listings."}
        </CardDescription>
      </CardHeader>
      <CardContent>
        <Progress value={null} aria-label="In progress" />
      </CardContent>
      <CardFooter className="justify-center">
        <Button type="button" variant="outline" onClick={onCancel}>
          Cancel
        </Button>
      </CardFooter>
    </Card>
  );
}
