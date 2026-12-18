import { CheckIcon } from "lucide-react";
import { memo } from "react";

import { TRANSLATIONS } from "@/i18n/translations";
import { useRecruitmentStore } from "@/lib/store";
import type { AppView } from "@/lib/types";
import { cn } from "@/lib/utils";

interface StepBarProps {
  view: AppView;
  onNavigate?: (target: "upload" | "profile") => void;
}

function stageForView(view: AppView): number {
  if (view === "upload" || view === "parse") return 0;
  if (view === "profile" || view === "match") return 1;
  if (view === "results") return 2;
  return -1;
}

export const StepBar = memo(function StepBar({ view, onNavigate }: StepBarProps) {
  const language = useRecruitmentStore((state) => state.language);
  const t = TRANSLATIONS[language];
  const current = stageForView(view);
  if (current < 0) return null;

  const busy = view === "parse" || view === "match";
  const steps: { id: "upload" | "profile" | "results"; label: string }[] = [
    { id: "upload", label: t.stepUpload },
    { id: "profile", label: t.stepProfile },
    { id: "results", label: t.stepMatches },
  ];

  return (
    <nav aria-label="Progress" className="hidden items-center gap-2 md:flex">
      {steps.map((step, i) => {
        const done = i < current;
        const active = i === current;
        const clickable = done && !busy && Boolean(onNavigate) && step.id !== "results";

        const pill = (
          <span className="flex items-center gap-2">
            <span
              className={cn(
                "flex size-6 items-center justify-center rounded-full text-xs font-semibold tabular-nums transition-colors",
                done || active
                  ? "bg-primary text-primary-foreground"
                  : "bg-muted text-muted-foreground",
              )}
            >
              {done ? <CheckIcon className="size-3.5" /> : i + 1}
            </span>
            <span
              className={cn(
                "text-xs transition-colors",
                active
                  ? "font-semibold text-foreground"
                  : done
                    ? "font-medium text-foreground/80"
                    : "text-muted-foreground",
              )}
            >
              {step.label}
            </span>
          </span>
        );

        return (
          <div key={step.id} className="flex items-center gap-2">
            {clickable ? (
              <button
                type="button"
                onClick={() => onNavigate?.(step.id === "upload" ? "upload" : "profile")}
                className="cursor-pointer rounded-md px-1.5 py-1 transition-colors hover:bg-muted focus-visible:outline-2 focus-visible:outline-ring"
              >
                {pill}
              </button>
            ) : (
              <div className="px-1.5 py-1">{pill}</div>
            )}
            {i < steps.length - 1 && (
              <div
                aria-hidden="true"
                className={cn("h-px w-8 transition-colors", done ? "bg-primary" : "bg-border")}
              />
            )}
          </div>
        );
      })}
    </nav>
  );
});
