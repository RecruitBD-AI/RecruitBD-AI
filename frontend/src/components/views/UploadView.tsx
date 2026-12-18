import {
  ArrowRightIcon,
  BadgeAlertIcon,
  CheckIcon,
  CpuIcon,
  FileTextIcon,
  ListChecksIcon,
  PenLineIcon,
  ShieldCheckIcon,
  UploadIcon,
  XIcon,
  ZapIcon,
} from "lucide-react";
import { useRef, useState } from "react";

import { Alert, AlertDescription } from "@/components/ui/alert";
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
import { Separator } from "@/components/ui/separator";
import { TRANSLATIONS } from "@/i18n/translations";
import { useBackendHealth } from "@/lib/queries";
import { useRecruitmentStore } from "@/lib/store";
import { cn } from "@/lib/utils";
import { validateFile } from "@/lib/validation";

interface UploadViewProps {
  error: string | null;
  onParse: () => void;
  onRunDemo: () => void;
}

const formatBytes = (bytes: number) => {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${Math.round(bytes / 1024)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
};

const FORMAT_BADGES = ["PDF", "DOCX", "PNG / JPG / WebP"] as const;

export function UploadView({ error: parseError, onParse, onRunDemo }: UploadViewProps) {
  const file = useRecruitmentStore((state) => state.file);
  const isDemo = useRecruitmentStore((state) => state.isDemo);
  const uploadError = useRecruitmentStore((state) => state.uploadError);
  const setFile = useRecruitmentStore((state) => state.setFile);
  const onManual = useRecruitmentStore((state) => state.startManualProfile);
  const language = useRecruitmentStore((state) => state.language);
  const t = TRANSLATIONS[language];
  const { data: health, isError: healthError } = useBackendHealth();
  const error = uploadError || parseError;
  const canParse = !!(file || isDemo);
  const parserUnavailable = !isDemo && !healthError && health?.parser_configured === false;

  return (
    <div className="flex animate-fade-in-up flex-col gap-10">
      <div className="flex flex-col gap-3">
        <p className="text-sm font-medium text-primary">{t.heroTag}</p>
        <h1 className="max-w-3xl font-serif text-3xl leading-[1.12] tracking-tight text-foreground sm:text-5xl">
          {t.heroTitle1} {t.heroTitle2}
        </h1>
        <p className="max-w-2xl text-base leading-relaxed text-muted-foreground">{t.heroDesc}</p>
      </div>

      <div className="grid items-start gap-6 lg:grid-cols-12">
        <Card className="lg:col-span-7">
          <CardHeader>
            <CardTitle>{t.uploadTitle}</CardTitle>
            <CardDescription>{t.uploadHint}</CardDescription>
          </CardHeader>

          <CardContent className="flex flex-col gap-4">
            {error && (
              <Alert variant="destructive">
                <BadgeAlertIcon />
                <AlertDescription>{error}</AlertDescription>
              </Alert>
            )}
            {parserUnavailable && (
              <Alert>
                <AlertDescription>
                  The CV parser is not configured yet. You can still try the sample CV or build a
                  profile manually.
                </AlertDescription>
              </Alert>
            )}

            <DropZone file={file} isDemo={isDemo} canParse={canParse} />

            {(file || isDemo) && (
              <div className="flex items-center gap-3 rounded-lg border border-primary/25 bg-accent px-3.5 py-3">
                <FileTextIcon className="size-5 shrink-0 text-primary" />
                <div className="min-w-0 flex-1">
                  <div className="truncate text-sm font-medium text-foreground">
                    {isDemo ? "Sample CV (demo)" : file?.name}
                  </div>
                  <div className="text-xs text-muted-foreground tabular-nums">
                    {isDemo ? "Illustrative profile; no upload required" : formatBytes(file!.size)}
                  </div>
                </div>
                <Button
                  type="button"
                  variant="ghost"
                  size="icon-sm"
                  aria-label="Remove selected CV"
                  onClick={() => setFile(null)}
                >
                  <XIcon />
                </Button>
              </div>
            )}
          </CardContent>

          <CardFooter className="flex flex-wrap items-center justify-between gap-3 border-t border-border pt-4">
            <span className="text-xs text-muted-foreground">{t.fileSizeLimit}</span>
            <Button
              type="button"
              size="lg"
              disabled={!canParse || parserUnavailable}
              onClick={onParse}
            >
              {t.analyzeCv}
              <ArrowRightIcon data-icon="inline-end" />
            </Button>
          </CardFooter>
        </Card>

        <Card className="lg:col-span-5">
          <CardHeader>
            <CardTitle>{t.orStartWith}</CardTitle>
            <CardDescription>{t.orStartDesc}</CardDescription>
          </CardHeader>
          <CardContent className="flex flex-col gap-4">
            <div className="flex flex-col gap-2.5">
              <Button type="button" variant="outline" className="justify-start" onClick={onRunDemo}>
                <ZapIcon data-icon="inline-start" />
                {t.tryDemo}
              </Button>
              <Button type="button" variant="outline" className="justify-start" onClick={onManual}>
                <PenLineIcon data-icon="inline-start" />
                {t.manualProfile}
              </Button>
            </div>

            <Separator />

            <div className="flex flex-col gap-3.5 text-sm">
              <p className="font-medium text-foreground">{t.localPrivacyTitle}</p>
              <div className="flex flex-col gap-3 text-xs leading-relaxed text-muted-foreground">
                <div className="flex items-start gap-2.5">
                  <ShieldCheckIcon className="mt-0.5 size-4 shrink-0 text-primary" />
                  <span>{t.privacyPoint1}</span>
                </div>
                <div className="flex items-start gap-2.5">
                  <CpuIcon className="mt-0.5 size-4 shrink-0 text-primary" />
                  <span>{t.privacyPoint2}</span>
                </div>
                <div className="flex items-start gap-2.5">
                  <ListChecksIcon className="mt-0.5 size-4 shrink-0 text-primary" />
                  <span>{t.privacyPoint3}</span>
                </div>
              </div>
            </div>
          </CardContent>
        </Card>
      </div>
    </div>
  );
}

interface DropZoneProps {
  file: File | null;
  isDemo: boolean;
  canParse: boolean;
}

function DropZone({ file, isDemo, canParse }: DropZoneProps) {
  const [dragging, setDragging] = useState(false);
  const inputRef = useRef<HTMLInputElement>(null);
  const setFile = useRecruitmentStore((state) => state.setFile);
  const setUploadError = useRecruitmentStore((state) => state.setUploadError);
  const language = useRecruitmentStore((state) => state.language);
  const t = TRANSLATIONS[language];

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
      aria-label="Choose a PDF, DOCX, or image CV"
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
        "flex min-h-56 cursor-pointer flex-col items-center justify-center gap-3 rounded-lg border-2 border-dashed px-6 py-10 text-center transition-colors focus-visible:outline-2 focus-visible:outline-ring",
        dragging || canParse
          ? "border-primary/50 bg-accent"
          : "border-border bg-muted/40 hover:border-primary/40 hover:bg-muted/70",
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
      <div className="flex size-11 items-center justify-center rounded-full bg-background text-primary shadow-xs ring-1 ring-border">
        {canParse ? <CheckIcon className="size-5" /> : <UploadIcon className="size-5" />}
      </div>
      <div className="flex flex-col gap-1">
        <div className="text-sm font-medium text-foreground">
          {file ? t.fileReady : isDemo ? "Sample CV selected" : t.dropHere}
        </div>
        <div className="text-xs text-muted-foreground">
          {file ? t.replaceFile : isDemo ? "Click to upload your own CV instead" : t.clickBrowse}
        </div>
      </div>
      <div className="flex flex-wrap justify-center gap-1.5 pt-1">
        {FORMAT_BADGES.map((fmt) => (
          <Badge key={fmt} variant="secondary" className="font-normal">
            {fmt}
          </Badge>
        ))}
      </div>
    </div>
  );
}
