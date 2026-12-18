import { LoaderCircleIcon } from "lucide-react";

import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";

export function ProgressView({
  type,
  onCancel,
}: {
  type: "parse" | "match";
  onCancel: () => void;
}) {
  return (
    <Card className="mx-auto max-w-150" aria-busy="true">
      <CardHeader className="text-center">
        <LoaderCircleIcon className="mx-auto size-10 animate-spin text-primary" />
        <CardTitle>{type === "parse" ? "Parsing your CV…" : "Finding matches…"}</CardTitle>
        <CardDescription role="status">
          {type === "parse"
            ? "Extracting your document and preparing a structured profile. This may take up to a couple of minutes."
            : "Retrieving eligible listings and ranking them against your profile and preferences."}
        </CardDescription>
      </CardHeader>
      <CardContent className="flex justify-center">
        <Button variant="outline" onClick={onCancel}>
          Cancel
        </Button>
      </CardContent>
    </Card>
  );
}
