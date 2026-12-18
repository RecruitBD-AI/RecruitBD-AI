import { ArrowLeftIcon, BadgeAlertIcon, DotIcon, MinusIcon } from "lucide-react";

import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card } from "@/components/ui/card";
import { MatchSettings } from "@/components/views/MatchSettings";
import { ProfileEditor } from "@/components/views/ProfileEditor";
import type { CVData } from "@/lib/types";
import { cn } from "@/lib/utils";

interface ProfileViewProps {
  cv: CVData;
  error: string | null;
  onMatch: () => void;
  onBack: () => void;
}

const CORE_SKILLS = new Set([
  "python",
  "javascript",
  "typescript",
  "java",
  "react",
  "node.js",
  "django",
  "fastapi",
  "flask",
  "sql",
  "mongodb",
  "docker",
  "kubernetes",
  "aws",
  "azure",
  "gcp",
  "machine learning",
  "deep learning",
  "nlp",
  "flutter",
  "dart",
  "kotlin",
  "swift",
  "spring boot",
  "tensorflow",
  "pytorch",
  "git",
  "rest api",
  "redis",
  "postgresql",
  "linux",
]);

export function ProfileView({ cv, error, onMatch, onBack }: ProfileViewProps) {
  const initials = (cv.name || "CV")
    .split(" ")
    .map((s) => s[0])
    .join("")
    .toUpperCase()
    .slice(0, 2);

  return (
    <div className="animate-fade-in-up">
      {/* Header */}
      <div className="mb-7 flex flex-wrap items-start justify-between gap-3">
        <div className="flex items-center gap-4">
          <div className="flex h-14 w-14 items-center justify-center rounded-full border-2 border-primary bg-primary/15 font-serif text-xl text-primary">
            {initials}
          </div>
          <div>
            <h2 className="mb-0.5 text-xl font-semibold">{cv.name}</h2>
            <div className="flex flex-row text-sm text-muted-foreground">
              {cv.email || ""}
              {cv.location && (
                <>
                  <DotIcon size={20} />
                  {cv.location}
                </>
              )}
            </div>
          </div>
        </div>
        <div className="flex w-full items-center justify-between gap-2 md:w-auto">
          <Button variant="outline" size="sm" onClick={onBack}>
            <ArrowLeftIcon /> Back
          </Button>
        </div>
      </div>

      {error && (
        <Alert variant="destructive" className="mb-6">
          <BadgeAlertIcon size={18} />
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      <ProfileEditor cv={cv} />

      {cv.summary !== "" && (
        <Card className="mb-4 gap-2 p-5">
          <div className="text-[11px] font-medium tracking-widest text-muted-foreground uppercase">
            Summary
          </div>
          <div className="text-sm font-medium">{cv.summary}</div>
        </Card>
      )}

      <div className="grid grid-cols-1 gap-4 md:grid-cols-2">
        {/* Skills */}
        <Card className="p-5">
          <div className="flex flex-row text-[11px] font-medium tracking-widest text-muted-foreground uppercase">
            Skills <DotIcon size={16} /> {cv.skills.length}
          </div>
          <div className="flex flex-wrap gap-1.5">
            {cv.skills.map((s) => {
              const isCore = CORE_SKILLS.has(s.toLowerCase());
              return (
                <Badge
                  key={s}
                  variant="outline"
                  className={cn("text-xs", isCore ? "bg-primary/10 text-primary" : "bg-border")}
                >
                  {s}
                </Badge>
              );
            })}
          </div>
        </Card>

        {/* Experience */}
        <Card className="p-5">
          <div className="flex flex-row text-[11px] font-medium tracking-widest text-muted-foreground uppercase">
            Experience <DotIcon size={16} /> {cv.experience.length}{" "}
            {cv.experience.length === 1 ? "role" : "roles"}
          </div>
          {cv.experience.length === 0 ? (
            <div className="text-sm text-muted-foreground">No experience found</div>
          ) : (
            cv.experience.map((e, i) => (
              <div
                key={`${e.title}-${e.company}-${e.start_date}`}
                className={cn("pb-3", i < cv.experience.length - 1 ? "border-b border-border" : "")}
              >
                <div className="text-sm font-medium capitalize">
                  {e.title || <MinusIcon size={20} />}
                </div>
                <div className="flex items-center text-xs text-muted-foreground">
                  {e.type === "project" && e.tech && e.tech.length > 0 ? (
                    <div className="mb-1 pt-1">
                      {e.tech.map((t) => (
                        <Badge key={t} variant="outline" className="mr-1 mb-1 bg-border text-xs">
                          {t}
                        </Badge>
                      ))}
                    </div>
                  ) : (
                    <>
                      {e.company !== "" ? e.company : "N/A"}

                      {e.start_date && (
                        <>
                          <DotIcon size={16} />
                          {e.start_date}

                          {e.end_date && <span>&nbsp;– {e.end_date}</span>}
                        </>
                      )}
                    </>
                  )}
                </div>
              </div>
            ))
          )}
        </Card>

        {/* Education */}
        <Card className="p-5">
          <div className="flex flex-row text-[11px] font-medium tracking-widest text-muted-foreground uppercase">
            Education
          </div>
          {cv.education.map((e, i) => (
            <div
              key={`${e.degree}-${e.institution}-${e.year}`}
              className={cn(
                "flex items-start justify-between pb-3",
                i < cv.education.length - 1 ? "border-b border-border" : "",
              )}
            >
              <div>
                <div className="text-sm font-medium">{e.degree}</div>
                <div className="text-xs text-muted-foreground">{e.institution}</div>
              </div>
              <Badge variant="outline" className="shrink-0 text-xs">
                {e.year}
              </Badge>
            </div>
          ))}
        </Card>

        {/* Match Settings */}
        <MatchSettings onMatch={onMatch} />
      </div>
    </div>
  );
}
