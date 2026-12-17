import { useState } from "react";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardDescription, CardHeader, CardTitle } from "@/components/ui/card";
import { Field, FieldGroup, FieldLabel } from "@/components/ui/field";
import { Input } from "@/components/ui/input";
import { Textarea } from "@/components/ui/textarea";
import { useRecruitmentStore } from "@/lib/store";
import type { CVData } from "@/lib/types";
import { splitList } from "@/lib/validation";

export function ProfileEditor({ cv }: { cv: CVData }) {
  const [editing, setEditing] = useState(false);
  const update = useRecruitmentStore((state) => state.updateProfile);
  return (
    <Card className="mb-4">
      <CardHeader>
        <CardTitle>Review your profile</CardTitle>
        <CardDescription>
          Check the extracted information before matching. Changes apply to your current session.
        </CardDescription>
        <Button
          variant="outline"
          size="sm"
          aria-expanded={editing}
          aria-controls="profile-editor"
          onClick={() => setEditing(!editing)}
        >
          {editing ? "Done editing" : "Edit profile"}
        </Button>
      </CardHeader>
      {editing && (
        <CardContent id="profile-editor">
          <FieldGroup>
            {(["name", "email", "location"] as const).map((key) => (
              <Field key={key}>
                <FieldLabel htmlFor={`profile-${key}`} className="capitalize">
                  {key}
                </FieldLabel>
                <Input
                  id={`profile-${key}`}
                  maxLength={200}
                  value={cv[key]}
                  onChange={(event) => update({ [key]: event.target.value })}
                />
              </Field>
            ))}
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
              <FieldLabel htmlFor="profile-skills">Skills (comma separated)</FieldLabel>
              <Textarea
                id="profile-skills"
                defaultValue={cv.skills.join(", ")}
                onChange={(event) => update({ skills: splitList(event.target.value) })}
              />
            </Field>
          </FieldGroup>
        </CardContent>
      )}
    </Card>
  );
}
