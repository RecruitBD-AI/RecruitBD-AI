import { ActivityIcon } from "lucide-react";
import type { ReactNode } from "react";

import { Badge } from "@/components/ui/badge";
import { HoverCard, HoverCardContent, HoverCardTrigger } from "@/components/ui/hover-card";
import { useBackendHealth } from "@/lib/queries";

export function BackendStatus() {
  const { data: health, isPending, isError } = useBackendHealth();
  const label = isPending
    ? "Checking backend…"
    : isError
      ? "Server offline"
      : health.ready
        ? "Server ready"
        : "Server degraded";
  return (
    <HoverCard>
      <HoverCardTrigger aria-label={label}>
        <Badge variant={isError ? "destructive" : "outline"}>
          <ActivityIcon /> {label}
        </Badge>
      </HoverCardTrigger>
      <HoverCardContent className="w-72">
        <div className="flex flex-col gap-2">
          <p className="font-medium">Backend status</p>
          {isError ? (
            <p className="text-sm text-muted-foreground">
              Cannot reach the backend. Check the connection and API address.
            </p>
          ) : (
            <>
              <Row label="Parser configured">
                {health ? (health.parser_configured ? "Yes" : "No") : "—"}
              </Row>
              <Row label="Model loaded">{health ? (health.model_loaded ? "Yes" : "No") : "—"}</Row>
              <Row label="Jobs indexed">{health?.jobs_indexed ?? "—"}</Row>
              <Row label="Index available">
                {health ? (health.snapshot.available ? "Yes" : "No") : "—"}
              </Row>
              <Row label="Index fresh">{health ? (health.snapshot.fresh ? "Yes" : "No") : "—"}</Row>
              <Row label="Snapshot">{health?.snapshot.version ?? "—"}</Row>
              <Row label="Ready">{health ? (health.ready ? "Yes" : "No") : "—"}</Row>
              <p className="text-xs text-muted-foreground">
                Provider reachability is not checked by health requests.
              </p>
            </>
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
      <span className="truncate">{children}</span>
    </div>
  );
}
