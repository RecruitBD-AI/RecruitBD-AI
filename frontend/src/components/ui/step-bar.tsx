import { CheckIcon } from "lucide-react";
import { memo } from "react";

import { VIEWS } from "@/lib/types";
import { cn } from "@/lib/utils";

export const StepBar = memo(function StepBar({ current }: { current: number }) {
  return (
    <div className="hidden items-center gap-0 md:flex">
      {VIEWS.map((s, i) => (
        <div key={s} className="flex items-center gap-2">
          <div className="flex items-center gap-2">
            <div
              className={cn(
                "flex h-6 w-6 items-center justify-center rounded-full text-[11px] font-semibold transition-all",
                i <= current ? "bg-primary text-background" : "bg-border",
              )}
            >
              {i < current ? <CheckIcon size={16} /> : i + 1}
            </div>
            <span
              className={cn(
                "text-xs transition-colors first-letter:uppercase",
                i === current ? "font-semibold" : "text-muted-foreground",
              )}
            >
              {s}
            </span>
          </div>
          {i < VIEWS.length - 1 && (
            <div
              className={cn(
                "mr-2 h-px w-8 transition-colors",
                i < current ? "bg-primary" : "bg-border",
              )}
            ></div>
          )}
        </div>
      ))}
    </div>
  );
});
