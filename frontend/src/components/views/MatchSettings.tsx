import { ArrowRightIcon, BriefcaseIcon, XIcon } from "lucide-react";
import { useState } from "react";

import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import {
  Card,
  CardContent,
  CardDescription,
  CardFooter,
  CardHeader,
  CardTitle,
} from "@/components/ui/card";
import { Field, FieldDescription, FieldError, FieldGroup, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectLabel,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Switch } from "@/components/ui/switch";
import { ToggleGroup, ToggleGroupItem } from "@/components/ui/toggle-group";
import { BD_DISTRICTS, TRANSLATIONS } from "@/i18n/translations";
import { useBackendHealth } from "@/lib/queries";
import { useRecruitmentStore } from "@/lib/store";
import type { Preferences } from "@/lib/types";
import { validateMatchRequest } from "@/lib/validation";

function isWorkplace(value: unknown): value is Preferences["workplace"] {
  return value === "any" || value === "remote" || value === "office" || value === "hybrid";
}

export function MatchSettings({ onMatch }: { onMatch: () => void }) {
  const preferences = useRecruitmentStore((state) => state.preferences);
  const topN = useRecruitmentStore((state) => state.topN);
  const cv = useRecruitmentStore((state) => state.cvDraft);
  const isDemo = useRecruitmentStore((state) => state.isDemo);
  const language = useRecruitmentStore((state) => state.language);
  const t = TRANSLATIONS[language];

  const [topText, setTopText] = useState(String(topN));
  const [salary, setSalary] = useState(preferences.minimum_salary?.toString() ?? "");
  const { data: health, isError: healthError } = useBackendHealth();

  const workplaces: { label: string; value: Preferences["workplace"] }[] = [
    { label: t.workplaceAny, value: "any" },
    { label: t.workplaceRemote, value: "remote" },
    { label: t.workplaceOffice, value: "office" },
    { label: t.workplaceHybrid, value: "hybrid" },
  ];

  const extraLocations = preferences.locations.filter((loc) => !BD_DISTRICTS.includes(loc));
  const locationOptions = [...extraLocations, ...BD_DISTRICTS].map((place) => ({
    label: place,
    value: place,
  }));

  const unavailable =
    !isDemo && !healthError && health && (!health.model_loaded || !health.snapshot.available);
  const nextPreferences = {
    ...preferences,
    minimum_salary: salary === "" ? null : Number(salary),
  };
  const invalidTop =
    !topText || !Number.isInteger(Number(topText)) || Number(topText) < 1 || Number(topText) > 100;
  const validation = invalidTop
    ? "Return between 1 and 100 results."
    : cv
      ? validateMatchRequest({ cv, preferences: nextPreferences }, Number(topText))
      : "A profile is required.";

  const handleSubmit = (event: React.FormEvent) => {
    event.preventDefault();
    if (validation || unavailable) return;
    const state = useRecruitmentStore.getState();
    state.setTopN(Number(topText));
    state.setPreferences(nextPreferences);
    onMatch();
  };

  return (
    <Card>
      <CardHeader>
        <CardTitle>{t.matchPreferences}</CardTitle>
        <CardDescription>Filter eligible listings before ranking.</CardDescription>
      </CardHeader>

      <form id="match-preferences-form" className="flex flex-col gap-6" onSubmit={handleSubmit}>
        <CardContent className="flex flex-col gap-5">
          <FieldGroup>
            <Field>
              <FieldLabel id="workplace-label">Workplace</FieldLabel>
              <ToggleGroup
                aria-labelledby="workplace-label"
                variant="outline"
                size="sm"
                spacing={0}
                className="w-full"
                value={[preferences.workplace]}
                onValueChange={(next) => {
                  const value = next[0];
                  if (isWorkplace(value)) {
                    useRecruitmentStore.getState().setPreferences({ workplace: value });
                  }
                }}
              >
                {workplaces.map((item) => (
                  <ToggleGroupItem
                    key={item.value}
                    value={item.value}
                    className="flex-1 data-pressed:bg-accent data-pressed:text-accent-foreground"
                  >
                    {item.label}
                  </ToggleGroupItem>
                ))}
              </ToggleGroup>
            </Field>

            <Field>
              <FieldLabel htmlFor="locations">{t.preferredLocations}</FieldLabel>
              <Select
                multiple
                items={locationOptions}
                value={preferences.locations}
                onValueChange={(next) => {
                  useRecruitmentStore.getState().setPreferences({ locations: next.slice(0, 10) });
                }}
              >
                <SelectTrigger id="locations" className="w-full">
                  <SelectValue>
                    {(value: string[]) =>
                      value.length === 0
                        ? "Any location"
                        : value.length <= 2
                          ? value.join(", ")
                          : `${value.length} locations selected`
                    }
                  </SelectValue>
                </SelectTrigger>
                <SelectContent>
                  <SelectGroup>
                    <SelectLabel>{t.preferredLocations}</SelectLabel>
                    {locationOptions.map((item) => (
                      <SelectItem key={item.value} value={item.value}>
                        {item.label}
                      </SelectItem>
                    ))}
                  </SelectGroup>
                </SelectContent>
              </Select>
              {preferences.locations.length > 0 && (
                <div className="flex flex-wrap gap-1.5 pt-1">
                  {preferences.locations.map((loc) => (
                    <Badge key={loc} variant="secondary" className="gap-1 font-normal">
                      <span>{loc}</span>
                      <button
                        type="button"
                        aria-label={`Remove ${loc}`}
                        className="cursor-pointer rounded-full opacity-75 transition-opacity hover:opacity-100"
                        onClick={() =>
                          useRecruitmentStore.getState().setPreferences({
                            locations: preferences.locations.filter((item) => item !== loc),
                          })
                        }
                      >
                        <XIcon className="size-3" />
                      </button>
                    </Badge>
                  ))}
                </div>
              )}
              <FieldDescription>
                Select up to 10 locations. Remote jobs remain eligible everywhere.
              </FieldDescription>
            </Field>

            <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
              <Field>
                <FieldLabel htmlFor="minimum-salary">{t.minimumSalary}</FieldLabel>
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
              </Field>

              <Field data-invalid={invalidTop || undefined}>
                <FieldLabel htmlFor="top-results">{t.topResults}</FieldLabel>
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
              </Field>
            </div>

            <Field
              orientation="horizontal"
              className="justify-between rounded-lg border border-border p-3"
            >
              <div className="flex flex-col gap-0.5">
                <FieldLabel htmlFor="exclude-gaps">{t.excludeGaps}</FieldLabel>
                <FieldDescription>
                  Hide roles with a verified experience or degree shortfall.
                </FieldDescription>
              </div>
              <Switch
                id="exclude-gaps"
                checked={preferences.exclude_confirmed_requirement_gaps}
                onCheckedChange={(checked) =>
                  useRecruitmentStore
                    .getState()
                    .setPreferences({ exclude_confirmed_requirement_gaps: checked })
                }
              />
            </Field>
          </FieldGroup>

          {validation && <FieldError>{validation}</FieldError>}
          {unavailable && (
            <Alert>
              <AlertDescription>
                The matching model or job index is unavailable. Try again once the backend is ready.
              </AlertDescription>
            </Alert>
          )}
        </CardContent>

        <CardFooter className="flex flex-col gap-3 border-t border-border pt-4">
          <Button
            type="submit"
            size="lg"
            disabled={Boolean(validation || unavailable)}
            className="w-full"
          >
            <BriefcaseIcon data-icon="inline-start" />
            {t.findMatches}
            <ArrowRightIcon data-icon="inline-end" />
          </Button>
          <p className="text-center text-xs text-muted-foreground">
            Ranks relative fit across skills, experience, education, semantic match, and location.
          </p>
        </CardFooter>
      </form>
    </Card>
  );
}
