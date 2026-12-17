import { useState } from "react";
import { Alert, AlertDescription } from "@/components/ui/alert";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Field, FieldDescription, FieldError, FieldGroup, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { useBackendHealth } from "@/lib/queries";
import { useRecruitmentStore } from "@/lib/store";
import { splitList, validateMatchRequest } from "@/lib/validation";
import type { Preferences } from "@/lib/types";
import { ArrowRightIcon, BriefcaseIcon } from "lucide-react";

const workplaces = [
  { label: "Any workplace", value: "any" },
  { label: "Remote", value: "remote" },
  { label: "Office", value: "office" },
  { label: "Hybrid", value: "hybrid" },
];

export function MatchSettings({ onMatch }: { onMatch: () => void }) {
  const preferences = useRecruitmentStore((state) => state.preferences);
  const topN = useRecruitmentStore((state) => state.topN);
  const cv = useRecruitmentStore((state) => state.cvDraft);
  const isDemo = useRecruitmentStore((state) => state.isDemo);
  const [topText, setTopText] = useState(String(topN));
  const [locations, setLocations] = useState(preferences.locations.join(", "));
  const [salary, setSalary] = useState(preferences.minimum_salary?.toString() ?? "");
  const { data: health, isError: healthError } = useBackendHealth();
  const unavailable =
    !isDemo && !healthError && health && (!health.model_loaded || !health.snapshot.available);
  const nextPreferences = {
    ...preferences,
    locations: splitList(locations),
    minimum_salary: salary === "" ? null : Number(salary),
  };
  const invalidTop =
    !topText || !Number.isInteger(Number(topText)) || Number(topText) < 1 || Number(topText) > 100;
  const validation = invalidTop
    ? "Return between 1 and 100 results."
    : cv
      ? validateMatchRequest({ cv, preferences: nextPreferences }, Number(topText))
      : "A profile is required.";

  return (
    <Card>
      <CardHeader>
        <CardTitle>Match settings</CardTitle>
        <CardDescription>Filter eligible listings before ranking.</CardDescription>
      </CardHeader>
      <CardContent>
        <form
          onSubmit={(event) => {
            event.preventDefault();
            if (validation || unavailable) return;
            const state = useRecruitmentStore.getState();
            state.setTopN(Number(topText));
            state.setPreferences(nextPreferences);
            onMatch();
          }}
        >
          <FieldGroup>
            <Field data-invalid={invalidTop || undefined}>
              <FieldLabel htmlFor="top-results">Top results</FieldLabel>
              <Input
                id="top-results"
                type="number"
                min={1}
                max={100}
                step={1}
                required
                value={topText}
                aria-invalid={invalidTop}
                onChange={(event) => setTopText(event.target.value)}
              />
              <FieldDescription>Return 1–100 listings.</FieldDescription>
            </Field>
            <Field>
              <FieldLabel htmlFor="locations">Preferred locations</FieldLabel>
              <Input
                id="locations"
                placeholder="Dhaka, Chattogram"
                value={locations}
                onChange={(event) => setLocations(event.target.value)}
              />
              <FieldDescription>
                Up to 10 locations, separated by commas. Remote listings are eligible for any
                location.
              </FieldDescription>
            </Field>
            <Field>
              <FieldLabel htmlFor="workplace">Workplace</FieldLabel>
              <Select
                items={workplaces}
                value={preferences.workplace}
                onValueChange={(value) => {
                  if (value)
                    useRecruitmentStore
                      .getState()
                      .setPreferences({ workplace: value as Preferences["workplace"] });
                }}
              >
                <SelectTrigger id="workplace" className="w-full">
                  <SelectValue />
                </SelectTrigger>
                <SelectContent>
                  <SelectGroup>
                    {workplaces.map((item) => (
                      <SelectItem key={item.value} value={item.value}>
                        {item.label}
                      </SelectItem>
                    ))}
                  </SelectGroup>
                </SelectContent>
              </Select>
            </Field>
            <Field>
              <FieldLabel htmlFor="minimum-salary">Minimum salary (BDT)</FieldLabel>
              <Input
                id="minimum-salary"
                type="number"
                min={0}
                max={10000000}
                step={1}
                placeholder="No minimum"
                value={salary}
                onChange={(event) => setSalary(event.target.value)}
              />
              <FieldDescription>
                Listings with unknown salary remain eligible and carry an uncertainty.
              </FieldDescription>
            </Field>
            <Field orientation="horizontal">
              <input
                id="exclude-gaps"
                type="checkbox"
                checked={preferences.exclude_confirmed_requirement_gaps}
                onChange={(event) =>
                  useRecruitmentStore
                    .getState()
                    .setPreferences({ exclude_confirmed_requirement_gaps: event.target.checked })
                }
              />
              <FieldLabel htmlFor="exclude-gaps">Exclude confirmed requirement gaps</FieldLabel>
            </Field>
            {validation && <FieldError>{validation}</FieldError>}
            {unavailable && (
              <Alert>
                <AlertDescription>
                  The matching model or job index is unavailable. Try again after the backend is
                  configured.
                </AlertDescription>
              </Alert>
            )}
            <FieldDescription>
              Scores indicate relative fit using skills, experience, education, semantic and keyword
              similarity, and location.
            </FieldDescription>
            <Button type="submit" disabled={Boolean(validation || unavailable)} className="w-full">
              <BriefcaseIcon data-icon="inline-start" /> Run matching{" "}
              <ArrowRightIcon data-icon="inline-end" />
            </Button>
          </FieldGroup>
        </form>
      </CardContent>
    </Card>
  );
}
