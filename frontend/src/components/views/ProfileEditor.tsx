import { useState } from "react";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Field, FieldGroup, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import {
  Select,
  SelectContent,
  SelectGroup,
  SelectItem,
  SelectTrigger,
  SelectValue,
} from "@/components/ui/select";
import { Textarea } from "@/components/ui/textarea";
import { BD_DISTRICTS, TRANSLATIONS } from "@/i18n/translations";
import { useRecruitmentStore } from "@/lib/store";
import type { CVData, ExperienceEntry } from "@/lib/types";
import { splitList } from "@/lib/validation";
import { PlusIcon, Trash2Icon, XIcon } from "lucide-react";

const EXPERIENCE_TYPES: { label: string; value: ExperienceEntry["type"] }[] = [
  { label: "Job", value: "job" },
  { label: "Internship", value: "internship" },
  { label: "Freelance", value: "freelance" },
  { label: "Project", value: "project" },
];

export function ProfileEditor({ cv }: { cv: CVData }) {
  const isBlankProfile =
    !cv.name && !cv.summary && cv.skills.length === 0 && cv.experience.length === 0;
  const [editing, setEditing] = useState(isBlankProfile);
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
    <Card className="mb-4">
      <CardHeader className="flex flex-row flex-wrap items-center justify-between gap-2">
        <div>
          <CardTitle>Review your profile</CardTitle>
          <CardDescription>
            Check or edit skills, experience, and education before matching. Changes apply to your
            current session.
          </CardDescription>
        </div>
        <Button
          variant="outline"
          size="sm"
          aria-expanded={editing}
          aria-controls="profile-editor"
          onClick={() => setEditing(!editing)}
        >
          {editing ? t.doneEditing : t.editProfile}
        </Button>
      </CardHeader>
      {editing && (
        <CardContent id="profile-editor" className="space-y-6">
          <FieldGroup className="grid grid-cols-1 gap-4 md:grid-cols-3">
            <Field>
              <FieldLabel htmlFor="profile-name">Name</FieldLabel>
              <Input
                id="profile-name"
                maxLength={200}
                value={cv.name}
                onChange={(event) => update({ name: event.target.value })}
              />
            </Field>
            <Field>
              <FieldLabel htmlFor="profile-email">Email</FieldLabel>
              <Input
                id="profile-email"
                maxLength={200}
                value={cv.email}
                onChange={(event) => update({ email: event.target.value })}
              />
            </Field>
            <Field>
              <FieldLabel htmlFor="profile-location">Location</FieldLabel>
              <Input
                id="profile-location"
                list="bd-districts-list"
                maxLength={200}
                placeholder="Dhaka, Chattogram, Gazipur…"
                value={cv.location}
                onChange={(event) => update({ location: event.target.value })}
              />
              <datalist id="bd-districts-list">
                {BD_DISTRICTS.map((place) => (
                  <option key={place} value={place} />
                ))}
              </datalist>
            </Field>
          </FieldGroup>

          <Field>
            <FieldLabel htmlFor="profile-summary">Summary</FieldLabel>
            <Textarea
              id="profile-summary"
              maxLength={2000}
              value={cv.summary}
              onChange={(event) => update({ summary: event.target.value })}
            />
          </Field>

          <Field>
            <FieldLabel htmlFor="profile-skill-input">Skills ({cv.skills.length}/100)</FieldLabel>
            <div className="mb-2 flex gap-2">
              <Input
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
              <Button type="button" variant="outline" onClick={handleAddSkills}>
                <PlusIcon className="size-4" /> Add
              </Button>
            </div>
            <div className="flex flex-wrap gap-1.5">
              {cv.skills.map((skill) => (
                <Badge key={skill} variant="secondary" className="gap-1">
                  {skill}
                  <button
                    type="button"
                    aria-label={`Remove ${skill}`}
                    className="hover:text-destructive cursor-pointer"
                    onClick={() => handleRemoveSkill(skill)}
                  >
                    <XIcon className="size-3" />
                  </button>
                </Badge>
              ))}
            </div>
          </Field>

          {/* Experience CRUD */}
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <h4 className="text-sm font-semibold">Experience ({cv.experience.length})</h4>
              <Button type="button" variant="outline" size="sm" onClick={addExperience}>
                <PlusIcon className="size-4" /> {t.addExperience}
              </Button>
            </div>
            {cv.experience.map((entry, idx) => (
              <div
                key={experienceIds[idx] ?? idx}
                className="border-border bg-muted/30 space-y-3 rounded-md border p-4"
              >
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
                  <Field>
                    <FieldLabel>Type</FieldLabel>
                    <Select
                      items={EXPERIENCE_TYPES}
                      value={entry.type}
                      onValueChange={(val) => {
                        if (val) updateExperience(idx, { type: val as ExperienceEntry["type"] });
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
                    <FieldLabel>Title</FieldLabel>
                    <Input
                      maxLength={200}
                      placeholder="e.g. Software Engineer"
                      value={entry.title}
                      onChange={(e) => updateExperience(idx, { title: e.target.value })}
                    />
                  </Field>
                  <Field>
                    <FieldLabel>Company</FieldLabel>
                    <Input
                      maxLength={200}
                      placeholder="Organization"
                      value={entry.company}
                      onChange={(e) => updateExperience(idx, { company: e.target.value })}
                    />
                  </Field>
                </div>
                <div className="grid grid-cols-1 gap-3 sm:grid-cols-3">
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
                    <FieldLabel>Technologies (comma separated)</FieldLabel>
                    <Input
                      placeholder="Python, Docker"
                      value={entry.tech.join(", ")}
                      onChange={(e) => updateExperience(idx, { tech: splitList(e.target.value) })}
                    />
                  </Field>
                </div>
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
                    <Trash2Icon className="size-4" /> Remove
                  </Button>
                </div>
              </div>
            ))}
          </div>

          {/* Education CRUD */}
          <div className="space-y-3">
            <div className="flex items-center justify-between">
              <h4 className="text-sm font-semibold">Education ({cv.education.length})</h4>
              <Button type="button" variant="outline" size="sm" onClick={addEducation}>
                <PlusIcon className="size-4" /> {t.addEducation}
              </Button>
            </div>
            {cv.education.map((entry, idx) => (
              <div
                key={educationIds[idx] ?? idx}
                className="border-border bg-muted/30 grid grid-cols-1 items-end gap-3 rounded-md border p-4 sm:grid-cols-4"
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
                    className="text-destructive mb-0.5"
                    onClick={() => removeEducation(idx)}
                  >
                    <Trash2Icon className="size-4" />
                  </Button>
                </div>
              </div>
            ))}
          </div>
        </CardContent>
      )}
    </Card>
  );
}
