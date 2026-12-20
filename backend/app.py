import asyncio
from contextlib import asynccontextmanager, suppress
import json
import logging
from pathlib import Path
import sys
import tempfile

from fastapi import FastAPI, File, HTTPException, Query, Request, UploadFile
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from starlette.responses import JSONResponse

from .advisor import make_advisor
from .config import Settings
from .encoding import ONNXEncoder
from .extraction import IMAGE_MIMES, SUPPORTED_EXTENSIONS, local_ocr_available
from .limits import RequestLimits, problem, run_blocking
from .matching import match, rank_job
from .normalization import bd_today
from .providers import ProviderError, make_parser
from .refresh import refresh_loop
from .reranker import ONNXReranker
from .schemas import (
    CV,
    AdviceRequest,
    Job,
    MatchAdvice,
    MatchRequest,
    MatchResponse,
    SavedJobRecord,
    SavedProfilePayload,
    SavedProfileResponse,
    SaveJobRequest,
    UpdateSavedJobRequest,
)
from .snapshots import IndexStore
from .workspace import make_workspace

log = logging.getLogger(__name__)


class NeedsVisionError(Exception):
    def __init__(self, message: str):
        super().__init__(message)
        self.message = message


async def extract_process(path: Path, extension: str, settings: Settings) -> str:
    command = [
        sys.executable,
        "-m",
        "backend.extraction",
        str(path),
        extension,
        "--max-pages",
        str(settings.max_document_pages),
        "--max-chars",
        str(settings.max_text_chars),
    ]
    if settings.enable_local_ocr:
        command.append("--enable-local-ocr")
    process = await asyncio.create_subprocess_exec(
        *command,
        stdout=asyncio.subprocess.PIPE,
        stderr=asyncio.subprocess.DEVNULL,
    )
    try:
        output, _ = await asyncio.wait_for(process.communicate(), settings.extraction_timeout_seconds)
        if len(output) > settings.max_text_chars * 12 + 4096:
            raise HTTPException(422, "Document extraction output exceeded its limit.")
        try:
            result = json.loads(output)
        except (ValueError, UnicodeError):
            raise HTTPException(422, "Document extraction failed.")
        if result.get("needs_vision"):
            raise NeedsVisionError(result.get("error", "Scanned document requires vision parsing."))
        if process.returncode != 0 or "text" not in result:
            raise HTTPException(422, result.get("error", "Document extraction failed."))
        return result["text"]
    except TimeoutError:
        raise HTTPException(422, "Document extraction timed out. Upload a simpler CV.")
    finally:
        if process.returncode is None:
            process.kill()
            await process.wait()


def create_app(
    settings: Settings | None = None,
    encoder_factory=ONNXEncoder,
    parser_factory=make_parser,
    extractor=extract_process,
    advisor_factory=make_advisor,
    workspace_factory=make_workspace,
) -> FastAPI:
    settings = settings or Settings()

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.encoder = None
        app.state.reranker = None
        app.state.index = None
        app.state.parser = None
        app.state.advisor = None
        app.state.workspace = None
        refresher = None
        try:
            app.state.parser = parser_factory(settings)
        except Exception as exc:
            log.error("Parsing provider initialization failed (%s)", type(exc).__name__)
        try:
            app.state.advisor = advisor_factory(settings)
        except Exception as exc:
            log.warning("Advisor provider initialization failed (%s)", type(exc).__name__)
        try:
            app.state.workspace = workspace_factory(settings)
        except Exception as exc:
            log.warning("Workspace initialization failed (%s)", type(exc).__name__)
        try:
            app.state.encoder = await run_blocking(encoder_factory, settings.model_dir, settings.embedding_threads)
            if (settings.model_dir / "ranker.onnx").is_file():
                try:
                    app.state.reranker = await run_blocking(
                        ONNXReranker, settings.model_dir, settings.embedding_threads
                    )
                except Exception as exc:
                    log.warning("Optional LTR reranker failed to load; using rules-v2 (%s)", type(exc).__name__)
            app.state.index = IndexStore(settings.index_dir, app.state.encoder.spec)
            try:
                await run_blocking(app.state.index.initialize)
            except Exception as exc:
                log.warning("Local index unavailable (%s)", type(exc).__name__)
            if settings.snapshot_pointer_url:
                refresher = asyncio.create_task(refresh_loop(app.state.index, settings))
        except Exception as exc:
            log.error("Encoder initialization failed (%s)", type(exc).__name__)
        yield
        if refresher:
            refresher.cancel()
            with suppress(asyncio.CancelledError):
                await refresher
        if app.state.parser:
            await app.state.parser.close()
        if app.state.advisor:
            await app.state.advisor.close()
        if app.state.workspace:
            await app.state.workspace.close()

    app = FastAPI(title="RecruitBD API", version="2.0.0", lifespan=lifespan)
    app.add_middleware(RequestLimits, settings=settings)
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=False,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE"],
        allow_headers=["Content-Type", "Authorization"],
    )

    @app.exception_handler(HTTPException)
    async def expected_error(request, exc):
        return problem(f"HTTP_{exc.status_code}", str(exc.detail), exc.status_code, exc.headers)

    @app.exception_handler(RequestValidationError)
    async def validation_error(request, exc):
        return JSONResponse(
            {
                "error": {
                    "code": "VALIDATION_ERROR",
                    "message": "Check the submitted profile.",
                    "fields": [
                        {"path": ".".join(map(str, error["loc"])), "message": error["msg"]} for error in exc.errors()
                    ],
                }
            },
            status_code=422,
        )

    @app.exception_handler(ProviderError)
    async def provider_error(request, exc):
        return problem(exc.code, exc.message, exc.status)

    @app.exception_handler(Exception)
    async def unexpected_error(request, exc):
        log.error("Unhandled API failure (%s)", type(exc).__name__)
        return problem("INTERNAL_ERROR", "The request could not be completed.", 500)

    @app.post("/parse-cv", response_model=CV)
    async def parse_cv(request: Request, file: UploadFile = File(...)):
        path = None
        try:
            if request.app.state.parser is None:
                raise HTTPException(503, "The CV parsing provider is not configured.")
            extension = (file.filename or "").rsplit(".", 1)[-1].lower()
            if extension not in SUPPORTED_EXTENSIONS:
                raise HTTPException(400, "Only PDF, DOCX, PNG, JPG, and WebP files are supported.")
            count = 0
            with tempfile.NamedTemporaryFile(suffix="." + extension, delete=False) as target:
                path = Path(target.name)
                while chunk := await file.read(64 * 1024):
                    count += len(chunk)
                    if count > settings.max_upload_bytes:
                        raise HTTPException(413, "The CV exceeds the 10 MB upload limit.")
                    target.write(chunk)
            if count == 0:
                raise HTTPException(422, "The uploaded file is empty.")
            try:
                text = await extractor(path, extension, settings)
            except NeedsVisionError as exc:
                parser = request.app.state.parser
                if not getattr(parser, "supports_vision", False):
                    raise HTTPException(
                        422,
                        "No readable text was found. Scanned PDFs and image CVs require a vision-capable provider (Gemini) or OCR.",
                    ) from exc
                mime_type = "application/pdf" if extension == "pdf" else IMAGE_MIMES[extension]
                raw_bytes = await run_blocking(path.read_bytes)
                return await parser.parse_document(raw_bytes, mime_type)
            return await request.app.state.parser.parse(text)
        finally:
            await file.close()
            if path:
                path.unlink(missing_ok=True)

    @app.post("/match-jobs", response_model=MatchResponse)
    async def match_jobs(request: Request, body: MatchRequest, top: int = Query(10, ge=1, le=100)):
        index, encoder = request.app.state.index, request.app.state.encoder
        if not index or not index.health(settings.max_index_age_hours)["available"]:
            raise HTTPException(503, "The job index is unavailable.")

        def calculate():
            with index.read() as snapshot:
                return match(body, snapshot, encoder, top, reranker=request.app.state.reranker)

        try:
            result = await run_blocking(calculate)
        except ValueError:
            raise HTTPException(422, "The profile could not be matched. Check its contents.")
        if not index.health(settings.max_index_age_hours)["fresh"]:
            result.warnings.append("The index is older than the freshness target; expired listings are still excluded.")
        return result

    @app.get("/jobs/{job_id}", response_model=Job)
    async def get_job_detail(request: Request, job_id: str):
        index = request.app.state.index
        if not index or not index.health(settings.max_index_age_hours)["available"]:
            raise HTTPException(503, "The job index is unavailable.")

        def lookup():
            with index.read() as snapshot:
                return next((job for job in snapshot.jobs if job.job_id == job_id), None)

        found = await run_blocking(lookup)
        if found is None:
            raise HTTPException(404, "Job listing was not found in the active snapshot.")
        return found

    @app.post("/advise-match", response_model=MatchAdvice)
    async def advise_match(request: Request, body: AdviceRequest):
        advisor = request.app.state.advisor
        if advisor is None:
            raise HTTPException(503, "The AI career advisor is not configured.")
        index = request.app.state.index
        if not index or not index.health(settings.max_index_age_hours)["available"]:
            raise HTTPException(503, "The job index is unavailable.")

        def prepare():
            with index.read() as snapshot:
                found = next((job for job in snapshot.jobs if job.job_id == body.job_id), None)
                if found is None:
                    return None, None, None
                summary = rank_job(body.cv, found, 0.5, 0.5, bd_today())
                return found, summary, snapshot.manifest.build_id

        found, summary, version = await run_blocking(prepare)
        if found is None:
            raise HTTPException(404, "Job listing was not found in the active snapshot.")
        return await advisor.advise(body.cv, found, summary, language=body.language, snapshot_version=version)

    async def require_account(request: Request) -> tuple[object, str, str]:
        workspace = request.app.state.workspace
        if workspace is None:
            raise HTTPException(503, "User accounts are not configured on this server.")
        auth_header = request.headers.get("Authorization", "")
        if not auth_header.startswith("Bearer ") or len(auth_header) <= 7:
            raise HTTPException(401, "Missing Bearer authorization token.")
        token = auth_header[7:].strip()
        user_id = await workspace.verify_user(token)
        return workspace, token, user_id

    @app.get("/me/profile", response_model=SavedProfileResponse | None)
    async def get_saved_profile(request: Request):
        workspace, token, user_id = await require_account(request)
        return await workspace.get_profile(token, user_id)

    @app.put("/me/profile", response_model=SavedProfileResponse)
    async def save_profile(request: Request, body: SavedProfilePayload):
        workspace, token, user_id = await require_account(request)
        return await workspace.upsert_profile(token, user_id, body)

    @app.delete("/me/profile", status_code=204)
    async def delete_saved_profile(request: Request):
        workspace, token, user_id = await require_account(request)
        await workspace.delete_profile(token, user_id)

    @app.get("/me/saved-jobs", response_model=list[SavedJobRecord])
    async def list_saved_jobs(request: Request):
        workspace, token, user_id = await require_account(request)
        return await workspace.list_saved_jobs(token, user_id)

    @app.post("/me/saved-jobs", response_model=SavedJobRecord)
    async def save_job(request: Request, body: SaveJobRequest):
        workspace, token, user_id = await require_account(request)
        return await workspace.upsert_saved_job(token, user_id, body)

    @app.patch("/me/saved-jobs/{job_id}", response_model=SavedJobRecord)
    async def update_saved_job(request: Request, job_id: str, body: UpdateSavedJobRequest):
        workspace, token, user_id = await require_account(request)
        updated = await workspace.update_saved_job(token, user_id, job_id, body)
        if updated is None:
            raise HTTPException(404, "Saved job was not found.")
        return updated

    @app.delete("/me/saved-jobs/{job_id}", status_code=204)
    async def delete_saved_job(request: Request, job_id: str):
        workspace, token, user_id = await require_account(request)
        await workspace.delete_saved_job(token, user_id, job_id)

    def health(app: FastAPI):
        index = (
            app.state.index.health(settings.max_index_age_hours)
            if app.state.index
            else {
                "available": False,
                "fresh": False,
                "jobs_indexed": 0,
                "version": None,
            }
        )
        ready = bool(app.state.encoder and app.state.parser and index["available"] and index["fresh"])
        return {
            "status": "ok" if ready else "degraded",
            "ready": ready,
            "model_loaded": app.state.encoder is not None,
            "reranker_loaded": app.state.reranker is not None,
            "jobs_indexed": index["jobs_indexed"],
            "snapshot": index,
            "parser_configured": app.state.parser is not None,
            "parser_model_revision": getattr(app.state.parser, "model_revision", None),
            "parser_mode": getattr(app.state.parser, "mode", settings.parser_provider)
            if app.state.parser is not None
            else None,
            "local_ocr_available": local_ocr_available(),
            "advisor_configured": app.state.advisor is not None,
            "advisor_mode": getattr(app.state.advisor, "mode", settings.advisor_provider)
            if app.state.advisor is not None
            else None,
            "accounts_enabled": app.state.workspace is not None,
            "provider_reachable": "not_checked",
        }

    @app.get("/health")
    async def liveness(request: Request):
        return health(request.app)

    @app.get("/readyz")
    async def readiness(request: Request):
        result = health(request.app)
        return JSONResponse(result, status_code=200 if result["ready"] else 503)

    return app
