import type { ReactNode } from "react";

import { Badge } from "@/components/ui/badge";
import { HoverCard, HoverCardContent, HoverCardTrigger } from "@/components/ui/hover-card";
import { Separator } from "@/components/ui/separator";
import { useBackendHealth } from "@/lib/queries";
import { cn } from "@/lib/utils";

export function BackendStatus() {
  const { data: health, isPending, isError } = useBackendHealth();

  const label = isPending ? "Checking" : isError ? "Offline" : health.ready ? "Ready" : "Degraded";

  const fullLabel = isPending
    ? "Checking backend…"
    : isError
      ? "Server offline"
      : health.ready
        ? "Server ready"
        : "Server degraded";

  const dotClass = isPending
    ? "bg-muted-foreground"
    : isError
      ? "bg-destructive"
      : health.ready
        ? "bg-primary"
        : "bg-chart-4";

  return (
    <HoverCard>
      <HoverCardTrigger
        render={
          <button
            type="button"
            aria-label={fullLabel}
            className="cursor-pointer rounded-full focus-visible:outline-2 focus-visible:outline-ring"
          />
        }
      >
        <Badge variant={isError ? "destructive" : "outline"} className="gap-1.5 font-normal">
          <span aria-hidden="true" className={cn("size-1.5 rounded-full", dotClass)} />
          <span className="hidden sm:inline">{label}</span>
        </Badge>
      </HoverCardTrigger>
      <HoverCardContent className="w-72">
        <div className="flex flex-col gap-2.5">
          <div className="flex items-center justify-between gap-2">
            <p className="text-sm font-semibold">Backend status</p>
            <Badge variant={isError ? "destructive" : health?.ready ? "secondary" : "outline"}>
              {fullLabel}
            </Badge>
          </div>
          <Separator />
          {isError ? (
            <p className="text-sm text-muted-foreground">
              Cannot reach the API server. Check that the backend is running or try the sample CV.
            </p>
          ) : (
            <div className="flex flex-col gap-1.5">
              <Row label="Parser configured">
                {health ? (health.parser_configured ? "Yes" : "No") : "—"}
              </Row>
              <Row label="Model loaded">{health ? (health.model_loaded ? "Yes" : "No") : "—"}</Row>
              <Row label="Jobs indexed">{health ? health.jobs_indexed.toLocaleString() : "—"}</Row>
              <Row label="Index available">
                {health ? (health.snapshot.available ? "Yes" : "No") : "—"}
              </Row>
              <Row label="Index fresh">{health ? (health.snapshot.fresh ? "Yes" : "No") : "—"}</Row>
              <Row label="Snapshot">
                <span className="font-mono text-xs">{health?.snapshot.version ?? "—"}</span>
              </Row>
              <Separator className="my-1" />
              <p className="text-xs text-muted-foreground">
                External provider reachability is not checked by health probes.
              </p>
            </div>
          )}
        </div>
      </HoverCardContent>
    </HoverCard>
  );
}

function Row({ label, children }: { label: string; children: ReactNode }) {
  return (
    <div className="flex items-center justify-between gap-4 text-sm">
      <span className="text-muted-foreground">{label}</span>
      <span className="truncate font-medium tabular-nums">{children}</span>
    </div>
  );
}
