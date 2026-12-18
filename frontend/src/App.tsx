import { BookmarkIcon, ExternalLinkIcon, LanguagesIcon } from "lucide-react";
import React, { useEffect } from "react";

import { Avatar, AvatarFallback, AvatarImage } from "@/components/ui/avatar";
import { BackendStatus } from "@/components/ui/backend-status";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Separator } from "@/components/ui/separator";
import { StepBar } from "@/components/ui/step-bar";
import { ThemeToggle } from "@/components/ui/theme-toggle";
import { TooltipProvider } from "@/components/ui/tooltip";
import { ProfileView } from "@/components/views/ProfileView";
import { ProgressView } from "@/components/views/ProgressView";
import { ResultsView } from "@/components/views/ResultsView";
import { TrackerView } from "@/components/views/TrackerView";
import { UploadView } from "@/components/views/UploadView";
import { TRANSLATIONS } from "@/i18n/translations";
import { errorMessage } from "@/lib/api";
import { useRecruitmentWorkflow } from "@/lib/queries";
import { useRecruitmentStore } from "@/lib/store";
import type { AppView } from "@/lib/types";

export default function App() {
  const view = useRecruitmentStore((state) => state.view);
  const cv = useRecruitmentStore((state) => state.cvDraft);
  const session = useRecruitmentStore((state) => state.session);
  const revision = useRecruitmentStore((state) => state.revision);
  const language = useRecruitmentStore((state) => state.language);
  const workflow = useRecruitmentWorkflow();

  useEffect(() => {
    window.scrollTo({ top: 0, behavior: "smooth" });
    // oxlint-disable-next-line react/exhaustive-effect-dependencies -- Reset scroll position when the view changes.
  }, [view]);

  useEffect(() => {
    document.documentElement.lang = language;
  }, [language]);

  const handleRestart = () => {
    useRecruitmentStore.getState().restart();
    workflow.cancel();
  };
  const handleBack = () => {
    useRecruitmentStore.getState().goBack();
    workflow.cancel();
  };
  const handleCancel = () => {
    const state = useRecruitmentStore.getState();
    state.goBack();
    if (view === "match") state.setView("profile");
    workflow.cancel();
  };
  const handleStepNavigate = (target: "upload" | "profile") => {
    workflow.cancel();
    useRecruitmentStore.getState().setView(target);
  };

  const parseError =
    workflow.parse.isError && workflow.parse.variables?.session === session
      ? errorMessage(workflow.parse.error)
      : null;
  const matchError =
    workflow.match.isError && workflow.match.variables?.session === session
      ? errorMessage(workflow.match.error)
      : null;

  return (
    <TooltipProvider>
      <div className="flex min-h-screen flex-col">
        <NavBar view={view} onRestart={handleRestart} onStepNavigate={handleStepNavigate} />
        <main className="mx-auto w-full max-w-6xl flex-1 px-4 py-8 sm:px-6 sm:py-10 lg:px-8">
          {view === "upload" && (
            <UploadView
              error={parseError}
              onParse={workflow.runParse}
              onRunDemo={() => {
                useRecruitmentStore.getState().selectDemo();
                workflow.runParse();
              }}
            />
          )}
          {(view === "parse" || view === "match") && (
            <ProgressView type={view} onCancel={handleCancel} />
          )}
          {view === "profile" && cv && (
            <ProfileView
              cv={cv}
              error={matchError}
              onMatch={workflow.runMatch}
              onBack={handleBack}
            />
          )}
          {view === "results" &&
            workflow.match.data &&
            workflow.match.variables?.session === session &&
            workflow.match.variables?.revision === revision && (
              <ResultsView
                response={workflow.match.data}
                onBack={handleBack}
                onRestart={handleRestart}
              />
            )}
          {view === "tracker" && (
            <TrackerView
              onBack={() => {
                const store = useRecruitmentStore.getState();
                store.setView(
                  workflow.match.data &&
                    workflow.match.variables?.session === session &&
                    workflow.match.variables?.revision === revision
                    ? "results"
                    : store.cvDraft
                      ? "profile"
                      : "upload",
                );
              }}
            />
          )}
        </main>
        {view !== "parse" && view !== "match" && <Footer />}
      </div>
    </TooltipProvider>
  );
}

function NavBar({
  view,
  onRestart,
  onStepNavigate,
}: {
  view: AppView;
  onRestart: () => void;
  onStepNavigate: (target: "upload" | "profile") => void;
}) {
  const language = useRecruitmentStore((state) => state.language);
  const setLanguage = useRecruitmentStore((state) => state.setLanguage);
  const savedCount = useRecruitmentStore((state) => state.savedJobs.length);
  const setView = useRecruitmentStore((state) => state.setView);
  const t = TRANSLATIONS[language];

  return (
    <header className="sticky top-0 z-40 border-b border-border bg-background/90 backdrop-blur-md">
      <div className="mx-auto flex h-15 max-w-6xl items-center justify-between gap-3 px-4 sm:px-6 lg:px-8">
        <div className="flex items-center gap-6">
          <button
            type="button"
            aria-label="Start over"
            className="cursor-pointer font-serif text-2xl tracking-tight focus-visible:outline-2 focus-visible:outline-ring"
            onClick={onRestart}
          >
            recruit<span className="text-primary">.</span>
          </button>
          {view !== "upload" && view !== "tracker" && (
            <StepBar view={view} onNavigate={onStepNavigate} />
          )}
        </div>

        <div className="flex items-center gap-2">
          <BackendStatus />
          <Button
            type="button"
            variant={view === "tracker" ? "secondary" : "ghost"}
            size="sm"
            onClick={() => setView("tracker")}
          >
            <BookmarkIcon data-icon="inline-start" />
            <span className="hidden sm:inline">{t.tracker}</span>
            {savedCount > 0 && (
              <Badge
                variant={view === "tracker" ? "default" : "secondary"}
                className="px-1.5 py-0 text-[11px] tabular-nums"
              >
                {savedCount}
              </Badge>
            )}
          </Button>
          <Button
            type="button"
            variant="ghost"
            size="sm"
            aria-label="Toggle language"
            onClick={() => setLanguage(language === "en" ? "bn" : "en")}
          >
            <LanguagesIcon data-icon="inline-start" />
            <span className="text-xs font-medium">{language === "en" ? "বাংলা" : "EN"}</span>
          </Button>
          <ThemeToggle />
        </div>
      </div>
    </header>
  );
}

const currentYear = new Date().getFullYear();

const MAINTAINERS = [
  {
    name: "Iftakhar",
    fullName: "Md. Iftakhar Awal Chowdhury",
    initials: "IC",
    href: "https://github.com/AtifChy",
    avatar: "https://github.com/AtifChy.png",
  },
  {
    name: "Raiyen",
    fullName: "Raiyen Zayed Rakin",
    initials: "RR",
    href: "https://github.com/raiyen-zayed-rakin",
    avatar: "https://github.com/raiyen-zayed-rakin.png",
  },
  {
    name: "Abdul",
    fullName: "Abdul Bari Kyieash",
    initials: "AK",
    href: "https://github.com/abdulbarikyieash",
    avatar: "https://github.com/abdulbarikyieash.png",
  },
] as const;

const Footer = React.memo(function Footer() {
  const language = useRecruitmentStore((state) => state.language);
  const t = TRANSLATIONS[language];

  return (
    <footer className="border-t border-border bg-background py-8">
      <div className="mx-auto flex max-w-6xl flex-col gap-6 px-4 sm:px-6 lg:px-8">
        <div className="flex flex-col justify-between gap-6 md:flex-row md:items-center">
          <div className="flex max-w-md flex-col gap-2">
            <div className="font-serif text-xl">
              recruit<span className="text-primary">.</span>
            </div>
            <p className="text-sm leading-relaxed text-muted-foreground">{t.footerTagline}</p>
          </div>
          <div className="flex flex-col gap-2.5">
            <p className="text-xs font-medium text-muted-foreground">{t.builtBy}</p>
            <div className="flex flex-wrap items-center gap-4">
              {MAINTAINERS.map((person) => (
                <a
                  key={person.name}
                  href={person.href}
                  target="_blank"
                  rel="noreferrer"
                  className="flex items-center gap-2 text-sm text-muted-foreground transition-colors hover:text-foreground"
                >
                  <Avatar size="sm">
                    <AvatarImage src={person.avatar} alt={person.fullName} />
                    <AvatarFallback>{person.initials}</AvatarFallback>
                  </Avatar>
                  <span>{person.name}</span>
                </a>
              ))}
            </div>
          </div>
        </div>
        <Separator />
        <div className="flex flex-col items-center justify-between gap-3 text-xs text-muted-foreground sm:flex-row">
          <p>&copy; {currentYear} RecruitBD-AI</p>
          <a
            href="https://github.com/RecruitBD-AI/RecruitBD-AI"
            target="_blank"
            rel="noreferrer"
            className="inline-flex items-center gap-1 transition-colors hover:text-foreground"
          >
            <span>GitHub repository</span>
            <ExternalLinkIcon className="size-3.5" />
          </a>
        </div>
      </div>
    </footer>
  );
});
