import { PlusIcon, Trash2Icon, XIcon } from "lucide-react";
import { useState } from "react";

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
import { Field, FieldGroup, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import {
  InputGroup,
  InputGroupAddon,
  InputGroupButton,
  InputGroupInput,
} from "@/components/ui/input-group";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Separator } from "@/components/ui/separator";
import { Textarea } from "@/components/ui/textarea";
import { BD_DISTRICTS, TRANSLATIONS } from "@/i18n/translations";
import { useRecruitmentStore } from "@/lib/store";
import type { CVData, ExperienceEntry } from "@/lib/types";
import { splitList } from "@/lib/validation";

const EXPERIENCE_TYPES: { label: string; value: ExperienceEntry["type"] }[] = [
  { label: "Job", value: "job" },
  { label: "Internship", value: "internship" },
  { label: "Freelance", value: "freelance" },
  { label: "Project", value: "project" },
];

export function ProfileEditor({ cv, onDone }: { cv: CVData; onDone: () => void }) {
  const [skillInput, setSkillInput] = useState("");
  const language = useRecruitmentStore((state) => state.language);
  const experienceIds = useRecruitmentStore((state) => state.experienceIds);
  const educationIds = useRecruitmentStore((state) => state.educationIds);
  const update = useRecruitmentStore((state) => state.updateProfile);
  const addExperience = useRecruitmentStore((state) => state.addExperience);
  const updateExperience = useRecruitmentStore((state) => state.updateExperience);
  const removeExperience = useRecruitmentStore((state) => state.removeExperience);
  const addEducation = useRecruitmentStore((state) => state.addEducation);
  const updateEducation = useRecruitmentStore((state) => state.updateEducation);
  const removeEducation = useRecruitmentStore((state) => state.removeEducation);
  const t = TRANSLATIONS[language];

  const extraPlace = cv.location && !BD_DISTRICTS.includes(cv.location) ? [cv.location] : [];
  const locationItems: { label: string; value: string | null }[] = [
    { label: "Select location", value: null },
    ...[...extraPlace, ...BD_DISTRICTS].map((place) => ({ label: place, value: place })),
  ];

  const handleAddSkills = () => {
    const incoming = splitList(skillInput);
    if (!incoming.length) return;
    const merged = Array.from(new Set([...cv.skills, ...incoming])).slice(0, 100);
    update({ skills: merged });
    setSkillInput("");
  };

  const handleRemoveSkill = (target: string) => {
    update({ skills: cv.skills.filter((s) => s !== target) });
  };

  return (
    <Card id="profile-editor">
      <CardHeader>
        <CardTitle>Edit your profile</CardTitle>
        <CardDescription>
          Update contact details, skills, experience, or education. Changes apply to this session.
        </CardDescription>
      </CardHeader>
      <CardContent className="flex flex-col gap-6">
        <FieldGroup className="grid grid-cols-1 gap-4 md:grid-cols-3">
          <Field>
            <FieldLabel htmlFor="profile-name">Name</FieldLabel>
            <Input
              id="profile-name"
              maxLength={200}
              placeholder="Full name"
              value={cv.name}
              onChange={(event) => update({ name: event.target.value })}
            />
          </Field>
          <Field>
            <FieldLabel htmlFor="profile-email">Email</FieldLabel>
            <Input
              id="profile-email"
              maxLength={200}
              placeholder="you@example.com"
              value={cv.email}
              onChange={(event) => update({ email: event.target.value })}
            />
          </Field>
          <Field>
            <FieldLabel htmlFor="profile-location">Location</FieldLabel>
            <Select
              items={locationItems}
              value={cv.location || null}
              onValueChange={(val) => update({ location: val ?? "" })}
            >
              <SelectTrigger id="profile-location" className="w-full">
                <SelectValue />
              </SelectTrigger>
              <SelectContent>
                <SelectGroup>
                  {locationItems.map((item) => (
                    <SelectItem key={item.label} value={item.value}>
                      {item.label}
                    </SelectItem>
                  ))}
                </SelectGroup>
              </SelectContent>
            </Select>
          </Field>
        </FieldGroup>

        <FieldGroup>
          <Field>
            <FieldLabel htmlFor="profile-summary">Summary</FieldLabel>
            <Textarea
              id="profile-summary"
              maxLength={2000}
              rows={3}
              placeholder="Brief overview of your background and target roles"
              value={cv.summary}
              onChange={(event) => update({ summary: event.target.value })}
            />
          </Field>

          <Field>
            <FieldLabel htmlFor="profile-skill-input">Skills ({cv.skills.length}/100)</FieldLabel>
            <InputGroup>
              <InputGroupInput
                id="profile-skill-input"
                placeholder="Add skills separated by commas (e.g. Python, AutoCAD, Excel)"
                value={skillInput}
                onChange={(event) => setSkillInput(event.target.value)}
                onKeyDown={(event) => {
                  if (event.key === "Enter") {
                    event.preventDefault();
                    handleAddSkills();
                  }
                }}
              />
              <InputGroupAddon align="inline-end">
                <InputGroupButton onClick={handleAddSkills}>
                  <PlusIcon data-icon="inline-start" />
                  Add
                </InputGroupButton>
              </InputGroupAddon>
            </InputGroup>
            {cv.skills.length > 0 && (
              <div className="flex flex-wrap gap-1.5 pt-1">
                {cv.skills.map((skill) => (
                  <Badge key={skill} variant="secondary" className="gap-1 font-normal">
                    <span>{skill}</span>
                    <button
                      type="button"
                      aria-label={`Remove ${skill}`}
                      className="cursor-pointer rounded-full opacity-75 transition-opacity hover:text-destructive hover:opacity-100"
                      onClick={() => handleRemoveSkill(skill)}
                    >
                      <XIcon className="size-3" />
                    </button>
                  </Badge>
                ))}
              </div>
            )}
          </Field>
        </FieldGroup>

        <Separator />

        <div className="flex flex-col gap-3">
          <div className="flex flex-wrap items-center justify-between gap-2">
            <h3 className="text-sm font-semibold">
              Experience &amp; Projects ({cv.experience.length})
            </h3>
            <div className="flex flex-wrap items-center gap-2">
              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={() => addExperience("job")}
              >
                <PlusIcon data-icon="inline-start" />
                {t.addExperience}
              </Button>
              <Button
                type="button"
                variant="outline"
                size="sm"
                onClick={() => addExperience("project")}
              >
                <PlusIcon data-icon="inline-start" />
                {t.addProject}
              </Button>
            </div>
          </div>
          {cv.experience.map((entry, idx) => {
            const isProject = entry.type === "project";
            return (
              <div
                key={experienceIds[idx] ?? idx}
                className="flex flex-col gap-3 rounded-lg border border-border bg-muted/30 p-4"
              >
                <FieldGroup className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                  <Field>
                    <FieldLabel>Type</FieldLabel>
                    <Select
                      items={EXPERIENCE_TYPES}
                      value={entry.type}
                      onValueChange={(val) => {
                        if (val) updateExperience(idx, { type: val });
                      }}
                    >
                      <SelectTrigger className="w-full">
                        <SelectValue />
                      </SelectTrigger>
                      <SelectContent>
                        <SelectGroup>
                          {EXPERIENCE_TYPES.map((item) => (
                            <SelectItem key={item.value} value={item.value}>
                              {item.label}
                            </SelectItem>
                          ))}
                        </SelectGroup>
                      </SelectContent>
                    </Select>
                  </Field>
                  <Field>
                    <FieldLabel>{isProject ? "Project name" : "Title"}</FieldLabel>
                    <Input
                      maxLength={200}
                      placeholder={
                        isProject ? "e.g. EchoGPT - AI Chat App" : "e.g. Software Engineer"
                      }
                      value={entry.title}
                      onChange={(e) => updateExperience(idx, { title: e.target.value })}
                    />
                  </Field>
                  <Field>
                    <FieldLabel>{isProject ? "Organization / Context" : "Company"}</FieldLabel>
                    <Input
                      maxLength={200}
                      placeholder={isProject ? "Personal, University, or Client" : "Organization"}
                      value={entry.company}
                      onChange={(e) => updateExperience(idx, { company: e.target.value })}
                    />
                  </Field>
                </FieldGroup>
                <FieldGroup className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                  <Field>
                    <FieldLabel>Start Date (YYYY-MM)</FieldLabel>
                    <Input
                      maxLength={200}
                      placeholder="2022-01"
                      value={entry.start_date}
                      onChange={(e) => updateExperience(idx, { start_date: e.target.value })}
                    />
                  </Field>
                  <Field>
                    <FieldLabel>End Date</FieldLabel>
                    <Input
                      maxLength={200}
                      placeholder="Present or 2024-06"
                      value={entry.end_date}
                      onChange={(e) => updateExperience(idx, { end_date: e.target.value })}
                    />
                  </Field>
                  <Field>
                    <FieldLabel>Technologies</FieldLabel>
                    <TechInput
                      tech={entry.tech}
                      onCommit={(tech) => updateExperience(idx, { tech })}
                    />
                  </Field>
                </FieldGroup>
                <Field>
                  <FieldLabel>Description</FieldLabel>
                  <Textarea
                    maxLength={2000}
                    rows={2}
                    value={entry.description}
                    onChange={(e) => updateExperience(idx, { description: e.target.value })}
                  />
                </Field>
                <div className="flex justify-end">
                  <Button
                    type="button"
                    variant="ghost"
                    size="sm"
                    className="text-destructive"
                    onClick={() => removeExperience(idx)}
                  >
                    <Trash2Icon data-icon="inline-start" />
                    Remove
                  </Button>
                </div>
              </div>
            );
          })}
        </div>

        <Separator />

        <div className="flex flex-col gap-3">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-sm font-semibold">Education ({cv.education.length})</h3>
            <Button type="button" variant="outline" size="sm" onClick={addEducation}>
              <PlusIcon data-icon="inline-start" />
              {t.addEducation}
            </Button>
          </div>
          {cv.education.map((entry, idx) => (
            <FieldGroup
              key={educationIds[idx] ?? idx}
              className="grid grid-cols-1 items-end gap-3 rounded-lg border border-border bg-muted/30 p-4 sm:grid-cols-4"
            >
              <Field className="sm:col-span-2">
                <FieldLabel>Degree</FieldLabel>
                <Input
                  maxLength={200}
                  placeholder="e.g. B.Sc. in Computer Science"
                  value={entry.degree}
                  onChange={(e) => updateEducation(idx, { degree: e.target.value })}
                />
              </Field>
              <Field>
                <FieldLabel>Institution</FieldLabel>
                <Input
                  maxLength={200}
                  placeholder="University / College"
                  value={entry.institution}
                  onChange={(e) => updateEducation(idx, { institution: e.target.value })}
                />
              </Field>
              <div className="flex items-end gap-2">
                <Field className="flex-1">
                  <FieldLabel>Year</FieldLabel>
                  <Input
                    maxLength={200}
                    placeholder="2023"
                    value={entry.year}
                    onChange={(e) => updateEducation(idx, { year: e.target.value })}
                  />
                </Field>
                <Button
                  type="button"
                  variant="ghost"
                  size="icon-sm"
                  aria-label="Remove education"
                  className="text-destructive"
                  onClick={() => removeEducation(idx)}
                >
                  <Trash2Icon />
                </Button>
              </div>
            </FieldGroup>
          ))}
        </div>
      </CardContent>
      <CardFooter className="justify-end border-t border-border pt-4">
        <Button type="button" onClick={onDone}>
          {t.doneEditing}
        </Button>
      </CardFooter>
    </Card>
  );
}

function TechInput({ tech, onCommit }: { tech: string[]; onCommit: (next: string[]) => void }) {
  const [text, setText] = useState(() => tech.join(", "));

  return (
    <Input
      placeholder="Python, Docker"
      value={text}
      onChange={(e) => {
        const next = e.target.value;
        setText(next);
        onCommit(splitList(next));
      }}
      onBlur={() => setText(tech.join(", "))}
    />
  );
}
