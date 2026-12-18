import {
  ArrowLeftIcon,
  BadgeAlertIcon,
  MailIcon,
  MapPinIcon,
  PenLineIcon,
  PlusIcon,
  XIcon,
} from "lucide-react";
import { useState } from "react";

import { Alert, AlertDescription } from "@/components/ui/alert";
import { Avatar, AvatarFallback } from "@/components/ui/avatar";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader, CardTitle } from "@/components/ui/card";
import {
  InputGroup,
  InputGroupAddon,
  InputGroupButton,
  InputGroupInput,
} from "@/components/ui/input-group";
import { Separator } from "@/components/ui/separator";
import { MatchSettings } from "@/components/views/MatchSettings";
import { ProfileEditor } from "@/components/views/ProfileEditor";
import { TRANSLATIONS } from "@/i18n/translations";
import { useRecruitmentStore } from "@/lib/store";
import type { CVData, ExperienceEntry } from "@/lib/types";
import { splitList } from "@/lib/validation";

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
  const isBlankProfile =
    !cv.name &&
    !cv.summary &&
    cv.skills.length === 0 &&
    cv.experience.length === 0 &&
    cv.education.length === 0;
  const [editing, setEditing] = useState(isBlankProfile);
  const [skillInput, setSkillInput] = useState("");
  const language = useRecruitmentStore((state) => state.language);
  const experienceIds = useRecruitmentStore((state) => state.experienceIds);
  const educationIds = useRecruitmentStore((state) => state.educationIds);
  const update = useRecruitmentStore((state) => state.updateProfile);
  const t = TRANSLATIONS[language];

  const indexedExperience = cv.experience.map((entry, idx) => ({ entry, idx }));
  const workEntries = indexedExperience.filter(({ entry }) => entry.type !== "project");
  const projectEntries = indexedExperience.filter(({ entry }) => entry.type === "project");

  const initials = (cv.name || "CV")
    .split(/\s+/)
    .filter(Boolean)
    .map((part) => part[0])
    .join("")
    .toUpperCase()
    .slice(0, 2);

  const handleQuickAddSkill = () => {
    const incoming = splitList(skillInput);
    if (!incoming.length) return;
    const merged = Array.from(new Set([...cv.skills, ...incoming])).slice(0, 100);
    update({ skills: merged });
    setSkillInput("");
  };

  return (
    <div className="flex animate-fade-in-up flex-col gap-6">
      <div className="flex flex-wrap items-center justify-between gap-4">
        <div className="flex items-center gap-4">
          <Avatar size="lg" className="size-12">
            <AvatarFallback className="bg-accent font-serif text-base text-accent-foreground">
              {initials || "CV"}
            </AvatarFallback>
          </Avatar>
          <div className="flex flex-col gap-1">
            <h1 className="text-2xl font-semibold tracking-tight text-foreground">
              {cv.name || "Candidate profile"}
            </h1>
            <div className="flex flex-wrap items-center gap-x-4 gap-y-1 text-sm text-muted-foreground">
              {cv.email && (
                <span className="inline-flex items-center gap-1.5">
                  <MailIcon className="size-3.5" />
                  {cv.email}
                </span>
              )}
              {cv.location && (
                <span className="inline-flex items-center gap-1.5">
                  <MapPinIcon className="size-3.5" />
                  {cv.location}
                </span>
              )}
            </div>
          </div>
        </div>

        <div className="flex items-center gap-2">
          <Button type="button" variant="outline" size="sm" onClick={onBack}>
            <ArrowLeftIcon data-icon="inline-start" />
            {t.back}
          </Button>
          <Button
            type="button"
            variant={editing ? "secondary" : "outline"}
            size="sm"
            aria-expanded={editing}
            aria-controls="profile-editor"
            onClick={() => setEditing((prev) => !prev)}
          >
            <PenLineIcon data-icon="inline-start" />
            {editing ? t.doneEditing : t.editProfile}
          </Button>
        </div>
      </div>

      {error && (
        <Alert variant="destructive">
          <BadgeAlertIcon />
          <AlertDescription>{error}</AlertDescription>
        </Alert>
      )}

      <div className="grid items-start gap-6 lg:grid-cols-12">
        <div className="lg:col-span-7 xl:col-span-8">
          {editing ? (
            <ProfileEditor cv={cv} onDone={() => setEditing(false)} />
          ) : (
            <Card>
              <CardHeader>
                <CardTitle>Profile details</CardTitle>
              </CardHeader>
              <CardContent className="flex flex-col gap-6">
                <section className="flex flex-col gap-2">
                  <h2 className="text-sm font-semibold text-foreground">Summary</h2>
                  {cv.summary ? (
                    <p className="text-sm leading-relaxed text-muted-foreground">{cv.summary}</p>
                  ) : (
                    <div className="flex items-center justify-between gap-2">
                      <span className="text-sm text-muted-foreground">No summary added yet.</span>
                      <Button
                        type="button"
                        variant="ghost"
                        size="sm"
                        onClick={() => setEditing(true)}
                      >
                        Add summary
                      </Button>
                    </div>
                  )}
                </section>

                <Separator />

                <section className="flex flex-col gap-3">
                  <div className="flex items-center justify-between gap-2">
                    <h2 className="text-sm font-semibold text-foreground">
                      Skills{" "}
                      <span className="text-muted-foreground tabular-nums">
                        ({cv.skills.length})
                      </span>
                    </h2>
                  </div>

                  <InputGroup>
                    <InputGroupInput
                      aria-label="Quick add skill"
                      placeholder="Quick add skills (e.g. Python, SQL, React)"
                      value={skillInput}
                      onChange={(event) => setSkillInput(event.target.value)}
                      onKeyDown={(event) => {
                        if (event.key === "Enter") {
                          event.preventDefault();
                          handleQuickAddSkill();
                        }
                      }}
                    />
                    <InputGroupAddon align="inline-end">
                      <InputGroupButton onClick={handleQuickAddSkill}>
                        <PlusIcon data-icon="inline-start" />
                        Add
                      </InputGroupButton>
                    </InputGroupAddon>
                  </InputGroup>

                  {cv.skills.length === 0 ? (
                    <p className="text-sm text-muted-foreground">{t.noSkillsYet}</p>
                  ) : (
                    <div className="flex flex-wrap gap-1.5">
                      {cv.skills.map((skill) => {
                        const isCore = CORE_SKILLS.has(skill.toLowerCase());
                        return (
                          <Badge
                            key={skill}
                            variant={isCore ? "default" : "secondary"}
                            className="gap-1 font-normal"
                          >
                            <span>{skill}</span>
                            <button
                              type="button"
                              aria-label={`Remove ${skill}`}
                              className="cursor-pointer rounded-full opacity-75 transition-opacity hover:opacity-100"
                              onClick={() =>
                                update({ skills: cv.skills.filter((item) => item !== skill) })
                              }
                            >
                              <XIcon className="size-3" />
                            </button>
                          </Badge>
                        );
                      })}
                    </div>
                  )}
                </section>

                <Separator />

                <section className="flex flex-col gap-3">
                  <div className="flex items-center justify-between gap-2">
                    <h2 className="text-sm font-semibold text-foreground">
                      Experience{" "}
                      <span className="text-muted-foreground tabular-nums">
                        ({workEntries.length})
                      </span>
                    </h2>
                    {workEntries.length === 0 && (
                      <Button
                        type="button"
                        variant="ghost"
                        size="sm"
                        onClick={() => setEditing(true)}
                      >
                        <PlusIcon data-icon="inline-start" />
                        {t.addExperience}
                      </Button>
                    )}
                  </div>
                  {workEntries.length === 0 ? (
                    <p className="text-sm text-muted-foreground">{t.noExperienceYet}</p>
                  ) : (
                    <div className="flex flex-col gap-4">
                      {workEntries.map(({ entry, idx }, listIdx) => (
                        <ExperienceEntryCard
                          key={
                            experienceIds[idx] ??
                            `${entry.title}-${entry.company}-${entry.start_date}`
                          }
                          entry={entry}
                          fallbackTitle={t.untitledRole}
                          typeBadge={
                            entry.type === "internship"
                              ? t.experienceTypeInternship
                              : entry.type === "freelance"
                                ? t.experienceTypeFreelance
                                : undefined
                          }
                          showSeparator={listIdx < workEntries.length - 1}
                        />
                      ))}
                    </div>
                  )}
                </section>

                <Separator />

                <section className="flex flex-col gap-3">
                  <div className="flex items-center justify-between gap-2">
                    <h2 className="text-sm font-semibold text-foreground">
                      {t.projects}{" "}
                      <span className="text-muted-foreground tabular-nums">
                        ({projectEntries.length})
                      </span>
                    </h2>
                    {projectEntries.length === 0 && (
                      <Button
                        type="button"
                        variant="ghost"
                        size="sm"
                        onClick={() => setEditing(true)}
                      >
                        <PlusIcon data-icon="inline-start" />
                        {t.addProject}
                      </Button>
                    )}
                  </div>
                  {projectEntries.length === 0 ? (
                    <p className="text-sm text-muted-foreground">{t.noProjectsYet}</p>
                  ) : (
                    <div className="flex flex-col gap-4">
                      {projectEntries.map(({ entry, idx }, listIdx) => (
                        <ExperienceEntryCard
                          key={
                            experienceIds[idx] ??
                            `${entry.title}-${entry.company}-${entry.start_date}`
                          }
                          entry={entry}
                          fallbackTitle={t.untitledProject}
                          showSeparator={listIdx < projectEntries.length - 1}
                        />
                      ))}
                    </div>
                  )}
                </section>

                <Separator />

                <section className="flex flex-col gap-3">
                  <div className="flex items-center justify-between gap-2">
                    <h2 className="text-sm font-semibold text-foreground">
                      Education{" "}
                      <span className="text-muted-foreground tabular-nums">
                        ({cv.education.length})
                      </span>
                    </h2>
                    {cv.education.length === 0 && (
                      <Button
                        type="button"
                        variant="ghost"
                        size="sm"
                        onClick={() => setEditing(true)}
                      >
                        <PlusIcon data-icon="inline-start" />
                        {t.addEducation}
                      </Button>
                    )}
                  </div>
                  {cv.education.length === 0 ? (
                    <p className="text-sm text-muted-foreground">{t.noEducationYet}</p>
                  ) : (
                    <div className="flex flex-col gap-3">
                      {cv.education.map((entry, idx) => (
                        <div
                          key={
                            educationIds[idx] ??
                            `${entry.degree}-${entry.institution}-${entry.year}`
                          }
                          className="flex items-start justify-between gap-3"
                        >
                          <div className="flex flex-col gap-0.5">
                            <span className="text-sm font-medium text-foreground">
                              {entry.degree || "Degree"}
                            </span>
                            <span className="text-xs text-muted-foreground">
                              {entry.institution}
                            </span>
                          </div>
                          {entry.year && (
                            <Badge variant="outline" className="shrink-0 tabular-nums">
                              {entry.year}
                            </Badge>
                          )}
                        </div>
                      ))}
                    </div>
                  )}
                </section>

                {(cv.languages.length > 0 || cv.certifications.length > 0) && (
                  <>
                    <Separator />
                    <div className="grid grid-cols-1 gap-4 sm:grid-cols-2">
                      {cv.languages.length > 0 && (
                        <section className="flex flex-col gap-2">
                          <h2 className="text-sm font-semibold text-foreground">
                            Languages{" "}
                            <span className="text-muted-foreground tabular-nums">
                              ({cv.languages.length})
                            </span>
                          </h2>
                          <div className="flex flex-wrap gap-1.5">
                            {cv.languages.map((lang) => (
                              <Badge key={lang} variant="secondary" className="font-normal">
                                {lang}
                              </Badge>
                            ))}
                          </div>
                        </section>
                      )}
                      {cv.certifications.length > 0 && (
                        <section className="flex flex-col gap-2">
                          <h2 className="text-sm font-semibold text-foreground">
                            Certifications{" "}
                            <span className="text-muted-foreground tabular-nums">
                              ({cv.certifications.length})
                            </span>
                          </h2>
                          <div className="flex flex-wrap gap-1.5">
                            {cv.certifications.map((cert) => (
                              <Badge key={cert} variant="outline" className="font-normal">
                                {cert}
                              </Badge>
                            ))}
                          </div>
                        </section>
                      )}
                    </div>
                  </>
                )}
              </CardContent>
            </Card>
          )}
        </div>

        <div className="lg:sticky lg:top-20 lg:col-span-5 xl:col-span-4">
          <MatchSettings onMatch={onMatch} />
        </div>
      </div>
    </div>
  );
}

function ExperienceEntryCard({
  entry,
  fallbackTitle,
  typeBadge,
  showSeparator,
}: {
  entry: ExperienceEntry;
  fallbackTitle: string;
  typeBadge?: string;
  showSeparator: boolean;
}) {
  const primaryHeading = entry.title || entry.company || fallbackTitle;
  const showCompanySubtitle = Boolean(entry.title && entry.company);

  return (
    <div className="flex flex-col gap-1.5">
      <div className="flex flex-wrap items-baseline justify-between gap-2">
        <div className="flex flex-wrap items-center gap-2">
          <span className="text-sm font-medium text-foreground">{primaryHeading}</span>
          {typeBadge && (
            <Badge variant="secondary" className="font-normal">
              {typeBadge}
            </Badge>
          )}
        </div>
        {(entry.start_date || entry.end_date) && (
          <span className="text-xs text-muted-foreground tabular-nums">
            {entry.start_date}
            {entry.end_date ? ` – ${entry.end_date}` : ""}
          </span>
        )}
      </div>
      {showCompanySubtitle && <p className="text-xs text-muted-foreground">{entry.company}</p>}
      {entry.description && (
        <p className="text-xs leading-relaxed text-muted-foreground">{entry.description}</p>
      )}
      {entry.tech.length > 0 && (
        <div className="flex flex-wrap gap-1 pt-0.5">
          {entry.tech.map((tech) => (
            <Badge key={tech} variant="outline" className="font-normal">
              {tech}
            </Badge>
          ))}
        </div>
      )}
      {showSeparator && <Separator className="mt-2" />}
    </div>
  );
}
