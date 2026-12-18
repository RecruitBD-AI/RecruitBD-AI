import {
  ArrowRightIcon,
  BadgeAlertIcon,
  CheckLineIcon,
  FileTextIcon,
  PenLineIcon,
  SparklesIcon,
  UploadIcon,
  XIcon,
  ZapIcon,
} from "lucide-react";
import { useRef, useState } from "react";

import { Alert, AlertDescription } from "@/components/ui/alert";
import { Badge } from "@/components/ui/badge";
import { Button } from "@/components/ui/button";
import { Card, CardContent, CardHeader } from "@/components/ui/card";
import { TRANSLATIONS } from "@/i18n/translations";
import { useBackendHealth } from "@/lib/queries";
import { useRecruitmentStore } from "@/lib/store";
import { cn } from "@/lib/utils";
import { validateFile } from "@/lib/validation";

interface UploadViewProps {
  error: string | null;
  onParse: () => void;
}

const formatBytes = (bytes: number) => {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
};

export function UploadView({ error: parseError, onParse }: UploadViewProps) {
  const file = useRecruitmentStore((state) => state.file);
  const isDemo = useRecruitmentStore((state) => state.isDemo);
  const uploadError = useRecruitmentStore((state) => state.uploadError);
  const setFile = useRecruitmentStore((state) => state.setFile);
  const onDemo = useRecruitmentStore((state) => state.selectDemo);
  const onManual = useRecruitmentStore((state) => state.startManualProfile);
  const language = useRecruitmentStore((state) => state.language);
  const t = TRANSLATIONS[language];
  const { data: health, isError: healthError } = useBackendHealth();
  const error = uploadError || parseError;
  const canParse = !!(file || isDemo);
  const parserUnavailable = !isDemo && !healthError && health?.parser_configured === false;

  return (
    <div className="animate-fade-in-up">
      {/* Hero */}
      <div className="mb-14">
        <div className="mb-4 flex items-center gap-2.5">
          <Badge variant="outline" className="bg-primary/15 tracking-wider text-primary">
            <SparklesIcon />
            {t.badgeNew}
          </Badge>
          <span className="text-[13px] text-muted-foreground">{t.heroTag}</span>
        </div>
        <h1 className="mb-3.5 font-serif text-[clamp(36px,6vw,58px)] leading-[1.1]">
          {t.heroTitle1}
          <br />
          <em className="text-primary">{t.heroTitle2}</em>
        </h1>
        <p className="max-w-120 text-[15px] text-muted-foreground">{t.heroDesc}</p>
      </div>

      <div className="grid gap-5 lg:grid-cols-5">
        {/* Upload Card */}
        <Card className="gap-1 overflow-hidden py-2 lg:col-span-3">
          <CardHeader className="border-b border-border pt-4">
            <p className="mb-0.5 text-sm font-bold">{t.uploadTitle}</p>
            <span className="text-xs text-muted-foreground">{t.uploadHint}</span>
          </CardHeader>

          <CardContent className="flex flex-1 flex-col px-6 py-4">
            {error && (
              <Alert variant="destructive" className="mb-3">
                <BadgeAlertIcon size={18} />
                <AlertDescription>{error}</AlertDescription>
              </Alert>
            )}
            {parserUnavailable && (
              <Alert className="mb-3">
                <AlertDescription>
                  The CV parser is not configured yet. You can still explore the demo.
                </AlertDescription>
              </Alert>
            )}

            {/* Drop Zone */}
            <DropZone file={file} canParse={canParse} />

            {/* Selected File */}
            {(file || isDemo) && (
              <div className="mb-4 flex items-center gap-3 rounded-md border border-primary/10 bg-primary/5 p-3">
                <div className="text-primary">
                  <FileTextIcon />
                </div>
                <div className="min-w-0 flex-1">
                  <div className="truncate text-[13px] font-medium">
                    {isDemo ? "Sample CV (demo)" : file?.name}
                  </div>
                  <div className="font-mono text-[11px] text-muted-foreground">
                    {isDemo ? "Illustrative profile; no upload required" : formatBytes(file!.size)}
                  </div>
                </div>
                <button
                  className="cursor-pointer p-0.5 text-muted-foreground"
                  aria-label="Remove selected CV"
                  onClick={() => setFile(null)}
                >
                  <XIcon size={18} />
                </button>
              </div>
            )}

            {/* Buttons */}
            <div className="flex flex-wrap gap-2">
              <Button
                className="flex-1"
                disabled={!canParse || parserUnavailable}
                onClick={onParse}
              >
                <ArrowRightIcon /> {t.analyzeCv}
              </Button>
              <Button variant="outline" disabled={canParse} onClick={onManual}>
                <PenLineIcon />
                {t.manualProfile}
              </Button>
              <Button variant="outline" disabled={canParse} onClick={onDemo}>
                <ZapIcon />
                {t.demo}
              </Button>
            </div>
          </CardContent>
        </Card>

        {/* How it works */}
        <ProcessSteps />
      </div>
    </div>
  );
}

interface DropZoneProps {
  file: File | null;
  canParse: boolean;
}

function DropZone({ file, canParse }: DropZoneProps) {
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const setFile = useRecruitmentStore((state) => state.setFile);
  const setUploadError = useRecruitmentStore((state) => state.setUploadError);

  const handleFile = (nextFile: File) => {
    const error = validateFile(nextFile);
    if (error) {
      setUploadError(error);
      return;
    }
    setFile(nextFile);
  };

  const onDrop = (e: React.DragEvent) => {
    e.preventDefault();
    setDragging(false);
    const droppedFile = e.dataTransfer.files[0];
    if (droppedFile) handleFile(droppedFile);
  };

  return (
    <div
      role="button"
      tabIndex={0}
      aria-label="Choose a PDF or DOCX CV"
      onKeyDown={(event) => {
        if (event.key === "Enter" || event.key === " ") {
          event.preventDefault();
          inputRef.current?.click();
        }
      }}
      onDragOver={(e) => {
        e.preventDefault();
        setDragging(true);
      }}
      onDragLeave={() => setDragging(false)}
      onDrop={onDrop}
      onClick={(event) => {
        if (event.target !== inputRef.current) inputRef.current?.click();
      }}
      className={cn(
        "relative mb-3 flex flex-1 flex-col items-center justify-center gap-1 rounded-md border-2 border-dashed py-8 transition-all duration-200 hover:border-primary hover:bg-primary/5",
        dragging ? "border-primary bg-primary/5" : "cursor-pointer border-border bg-muted",
        canParse ? "bg-primary/5" : "",
      )}
    >
      <input
        ref={inputRef}
        type="file"
        aria-label="CV file"
        accept=".pdf,.docx,.png,.jpg,.jpeg,.webp"
        className="hidden"
        onChange={(e) => {
          const selected = e.target.files?.[0];
          if (selected) handleFile(selected);
          e.target.value = "";
        }}
      />
      <div className="mx-auto mb-2 flex items-center justify-center rounded-md bg-transparent text-primary">
        {canParse ? <CheckLineIcon /> : <UploadIcon />}
      </div>
      <div className="mb-0.5 text-sm font-medium">{file ? "File ready" : "Drop your CV here"}</div>
      <div className="text-xs text-muted-foreground">{file ? file.name : "or click to browse"}</div>
    </div>
  );
}

const STEP_COLORS = ["text-chart-1", "text-chart-2", "text-chart-3", "text-chart-4"] as const;

type ProcessStep = {
  title: string;
  desc: string;
};

const PROCESS_STEPS: ProcessStep[] = [
  {
    title: "Parse",
    desc: "Extracts skills, experience, education and employment history into a structured profile.",
  },
  {
    title: "Embed",
    desc: "Retrieves relevant listings using semantic embeddings and keyword search.",
  },
  {
    title: "Score",
    desc: "Scores skills, education, experience, semantic similarity, keyword overlap and location fit.",
  },
  {
    title: "Rank",
    desc: "Returns top N matches with full score breakdowns, salary, deadlines and apply links.",
  },
];

function StepCard({ item, index }: { item: ProcessStep; index: number }) {
  return (
    <Card className="flex flex-row items-start gap-3.5 px-4 py-5">
      <div className={cn("min-w-6 pt-0.5 text-xl font-medium", STEP_COLORS[index])}>
        {String(index + 1).padStart(2, "0")}
      </div>
      <div>
        <div className="mb-0.5 text-sm font-semibold">{item.title}</div>
        <div className="text-xs leading-relaxed text-muted-foreground">{item.desc}</div>
      </div>
    </Card>
  );
}

function ProcessSteps() {
  return (
    <div className="flex flex-col gap-3 lg:col-span-2">
      {PROCESS_STEPS.map((item, idx) => (
        <StepCard key={item.title} item={item} index={idx} />
      ))}
    </div>
  );
}
