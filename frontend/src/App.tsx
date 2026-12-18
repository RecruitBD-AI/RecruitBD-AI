import { BookmarkIcon, LanguagesIcon } from "lucide-react";
import React, { useEffect } from "react";

import { BackendStatus } from "@/components/ui/backend-status";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { StepBar } from "@/components/ui/step-bar";
import { ThemeToggle } from "@/components/ui/theme-toggle";
import { ProfileView } from "@/components/views/ProfileView";
import { ProgressView } from "@/components/views/ProgressView";
import { ResultsView } from "@/components/views/ResultsView";
import { TrackerView } from "@/components/views/TrackerView";
import { UploadView } from "@/components/views/UploadView";
import { TRANSLATIONS } from "@/i18n/translations";
import { errorMessage } from "@/lib/api";
import { useRecruitmentWorkflow } from "@/lib/queries";
import { useRecruitmentStore } from "@/lib/store";
import { VIEWS, type AppView } from "@/lib/types";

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
  const parseError =
    workflow.parse.isError && workflow.parse.variables?.session === session
      ? errorMessage(workflow.parse.error)
      : null;
  const matchError =
    workflow.match.isError && workflow.match.variables?.session === session
      ? errorMessage(workflow.match.error)
      : null;

  return (
    <div className="flex min-h-screen flex-col">
      <NavBar view={view} onRestart={handleRestart} />
      <main className="mx-auto w-full max-w-245 flex-1 px-6 py-12">
        {view === "upload" && <UploadView error={parseError} onParse={workflow.runParse} />}
        {(view === "parse" || view === "match") && (
          <ProgressView type={view} onCancel={handleCancel} />
        )}
        {view === "profile" && cv && (
          <ProfileView cv={cv} error={matchError} onMatch={workflow.runMatch} onBack={handleBack} />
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
  );
}
function NavBar({ view, onRestart }: { view: AppView; onRestart: () => void }) {
  const language = useRecruitmentStore((state) => state.language);
  const setLanguage = useRecruitmentStore((state) => state.setLanguage);
  const savedCount = useRecruitmentStore((state) => state.savedJobs.length);
  const setView = useRecruitmentStore((state) => state.setView);
  const t = TRANSLATIONS[language];
  const stepIndex = VIEWS.slice(0, 5).indexOf(view);

  return (
    <nav className="sticky top-0 z-50 border-b border-border bg-background backdrop-blur-md">
      <div className="mx-auto flex h-14 max-w-245 items-center justify-between gap-3 px-6">
        <div className="flex flex-wrap items-center gap-5">
          <button
            type="button"
            aria-label="Start over"
            className="cursor-pointer font-serif text-2xl"
            onClick={onRestart}
          >
            recruit<span className="font-serif text-primary">.</span>
          </button>
        </div>
        {view !== "upload" && view !== "tracker" && stepIndex >= 0 ? (
          <StepBar current={stepIndex} />
        ) : (
          <BackendStatus />
        )}
        <div className="flex items-center gap-1.5">
          <Button
            type="button"
            variant={view === "tracker" ? "secondary" : "ghost"}
            size="sm"
            onClick={() => setView("tracker")}
          >
            <BookmarkIcon className="size-4" />
            <span className="hidden sm:inline">{t.tracker}</span>
            {savedCount > 0 && (
              <Badge variant="secondary" className="ml-0.5 px-1.5 py-0 text-[10px]">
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
            <LanguagesIcon className="size-4" />
            <span className="text-xs font-medium">{language === "en" ? "বাংলা" : "EN"}</span>
          </Button>
          <ThemeToggle />
        </div>
      </div>
    </nav>
  );
}

const currentYear = new Date().getFullYear();

const Footer = React.memo(function Footer() {
  return (
    <footer className="border-t border-border bg-background py-6">
      <div className="mx-auto flex max-w-245 flex-col justify-between gap-8 px-6 md:flex-row">
        <div className="flex max-w-sm flex-col gap-4">
          <div className="font-serif text-xl font-medium">
            recruit<span className="font-serif text-primary">.</span>
          </div>
          <p className="text-sm leading-relaxed text-muted-foreground">
            AI-powered recruitment and CV parsing platform to help you find the perfect job matches.
          </p>
        </div>
        <div>
          <h3 className="mb-4 font-semibold">Built by</h3>
          <div className="flex flex-col gap-3">
            <a
              href="https://github.com/AtifChy"
              target="_blank"
              rel="noreferrer"
              className="group flex w-fit items-center gap-3"
            >
              <img
                className="inline-block h-8 w-8 rounded-full border-2 border-border bg-muted object-cover transition-transform group-hover:scale-110 group-hover:border-primary"
                src="https://github.com/AtifChy.png"
                alt="Md. Iftakhar Awal Chowdhury"
              />
              <span className="text-sm text-muted-foreground transition-colors group-hover:text-foreground">
                Iftakhar
              </span>
            </a>
            <a
              href="https://github.com/raiyen-zayed-rakin"
              target="_blank"
              rel="noreferrer"
              className="group flex w-fit items-center gap-3"
            >
              <img
                className="inline-block h-8 w-8 rounded-full border-2 border-border bg-muted object-cover transition-transform group-hover:scale-110 group-hover:border-primary"
                src="https://github.com/raiyen-zayed-rakin.png"
                alt="Raiyen Zayed Rakin"
              />
              <span className="text-sm text-muted-foreground transition-colors group-hover:text-foreground">
                Raiyen
              </span>
            </a>
            <a
              href="https://github.com/abdulbarikyieash"
              target="_blank"
              rel="noreferrer"
              className="group flex w-fit items-center gap-3"
            >
              <img
                className="inline-block h-8 w-8 rounded-full border-2 border-border bg-muted object-cover transition-transform group-hover:scale-110 group-hover:border-primary"
                src="https://github.com/abdulbarikyieash.png"
                alt="Abdul Bari Kyieash"
              />
              <span className="text-sm text-muted-foreground transition-colors group-hover:text-foreground">
                Abdul
              </span>
            </a>
          </div>
        </div>
      </div>
      <div className="mx-auto mt-6 max-w-245 border-t border-border px-6 pt-6 text-center text-sm text-muted-foreground md:flex md:justify-between md:text-left">
        <p>&copy; {currentYear} RecruitBD. All rights reserved.</p>
        <div className="mt-4 flex justify-center gap-6 md:mt-0">
          <a href="#" className="transition-colors hover:text-foreground">
            Twitter
          </a>
          <a href="#" className="transition-colors hover:text-foreground">
            LinkedIn
          </a>
          <a
            href="https://github.com/raiyen-zayed-rakin/RecruitBD-AI"
            className="transition-colors hover:text-foreground"
          >
            GitHub
          </a>
        </div>
      </div>
    </footer>
  );
});
