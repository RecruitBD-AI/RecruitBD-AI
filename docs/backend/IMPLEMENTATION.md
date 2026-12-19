# Backend architecture

The backend implementation lives directly in `backend/*.py` (with static Bangladesh taxonomies under `backend/data/taxonomy/`). Maintenance commands live in `scripts/` and active tests in `tests/`. The root `pyproject.toml` and `uv.lock` are authoritative; run commands from the repository root. The `frontend/` application integrates with the v2 API contract and can regenerate wire types from `docs/backend/openapi.json` via `bun run api:types`.

```text
backend/
  app.py              # FastAPI factory and document worker management
  config.py           # Pydantic Settings
  schemas.py          # CV, matching and snapshot contracts
  extraction.py       # bounded layout-aware PDF/DOCX worker (+ optional local RapidOCR)
  local_parser.py     # EN/BN section reconstruction + optional dual-head INT8 ONNX CV parser
  project_roles.py    # bundled three-line project classifier (project_roles.onnx)
  providers.py        # local, hybrid, hosted Gemini, and optional remote Ollama CV parsers
  advisor.py          # zero-API EN/BN LocalAdvisor + optional Gemini/Ollama Career Advisor
  encoding.py         # quantized ONNX query encoder
  matching.py         # BM25/hybrid matching and scoring
  normalization.py    # conservative skills, dates and facts
  indexer.py           # offline snapshot construction
  snapshots.py        # validation and reader-safe activation
  refresh.py          # bounded snapshot download/refresh
  scraper.py          # CI source adapter
  limits.py           # streaming, rate and concurrency limits
  main.py             # command-line server launcher
scripts/
  setup_local.py
  prepare_model.py
  publish_pointer.py
  check_publication.py
  export_openapi.py
  benchmark.py
  load_probe.py
tests/
```

## Local setup

Use Python 3.14 (3.13 also supported) and `uv` (0.13.16). By default, RecruitBD-AI runs fully offline with zero API keys (`CV_PARSER_PROVIDER=local`, `ADVISOR_PROVIDER=local`):

```bash
uv sync --locked --group dev --group index
uv run --locked --group index python -m scripts.setup_local
uv run --locked recruitbd-ai --reload
```

`scripts.setup_local` creates `.env` from `.env.example` (if missing), prepares the pinned embedding model, scrapes 200 active jobs, and builds/activates a verified snapshot. Useful options:
- `--skip-scrape`: reuse an existing `backend/data/jobs.csv` without hitting the network.
- `--limit 0`: scrape all active jobs instead of the 200-job smoke limit.
- `--force-model`: re-prepare `backend/models/embedding`.
- Offline OCR for scanned PDFs/images: `uv sync --locked --group ocr`.
- Optional cloud escalation / advisor: set `CV_PARSER_PROVIDER=hybrid` (or `gemini`), `ADVISOR_PROVIDER=gemini`, and `GOOGLE_API_KEY` (plus a supported `GEMINI_MODEL`) in the root `.env`. Pydantic Settings rejects unknown keys in `.env`; `CV_PARSER_PROVIDER` is preferred (`PARSER_PROVIDER` remains accepted). Never put API keys in the frontend or commit `.env`.

Validation:

```bash
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked --group dev --group index pytest -q
```

### Manual setup (advanced / CI)

To run each bootstrap stage manually (for CI or custom snapshot builds, using a fresh snapshot directory/build ID each run):

```bash
uv run --locked --group index python -m scripts.prepare_model --revision faf4aa4225822f3bc6376869cb1164e8e3feedd0 --output backend/models/embedding
uv run --locked --group index python -m backend.scraper --output backend/data/jobs.csv --limit 200
uv run --locked python -m backend.indexer --csv backend/data/jobs.csv --model-dir backend/models/embedding --output backend/index/snapshots/first-local --archive work/first-local.zip --build-id first-local
```

Activate the snapshot manually (`printf %s first-local > backend/index/current.txt` on Linux/macOS, or `[IO.File]::WriteAllText((Join-Path (Get-Location) 'backend/index/current.txt'), 'first-local')` in PowerShell), then start the server with `uv run --locked recruitbd-ai --host 127.0.0.1 --port 8000` (or `uv run --locked python -m backend.main`). Production uses one worker, two ONNX intra-op threads, and one tokenizer. Missing model/index/provider configuration is reported via `/health` and `/readyz`.

## API contract

![CV Parse and Match Request Lifecycle](../diagrams/request-lifecycle.svg)

*Source: [request-lifecycle.html](../diagrams/request-lifecycle.html)*

`GET /health` returns liveness (200) and readiness details. `GET /readyz` returns 503 until a compatible encoder, fresh index and configured parser exist. Provider reachability is `not_checked`: health checks do not send paid model requests.

`POST /parse-cv` accepts multipart field `file` with PDF, DOCX, or image CVs (PNG, JPG, WebP). Limits are 10 MiB upload, 20 PDF pages, 30,000 extracted characters, 20 MiB expanded DOCX and 15 seconds extraction time. The extraction subprocess has no manually imposed memory or CPU resource limits. Temporary uploads are deleted after success or failure. Text-based PDFs use word-coordinate 2-column reading-order recovery before local parsing (`RuleBasedCVParser` + optional dual-head INT8 ONNX model in `backend/models/parser/`). Scanned/image-only PDFs and image uploads use local RapidOCR (`--group ocr`) when installed, or automatically route through Gemini multimodal parsing when `CV_PARSER_PROVIDER=hybrid` or `gemini` (non-vision providers like text-only Ollama without local OCR return 422).

Both local modes use `backend/project_roles.onnx` for explicit project sections. The classifier uses text features of the previous, current and next lines to distinguish titles, descriptions, stacks, stack continuations and links. The decoder checks structural markers, joins wrapped lines and excludes standalone links from titles and skills. The CV schema has no project URL field. The optional dual-head model can recover entries before the first recognized section and cannot overwrite explicit project blocks. `local-rules` still denotes absence of the optional encoder.

The V3 extraction and reconstruction stages run before matching. `backend/parsing/sections.py` assigns section ownership once for both decoders. `contacts.py` uses only candidate header material, while `confidence.py` flags contradictions and controls targeted retries. The public `CV` response stays unchanged. See the [V3 implementation and validation notes](../ml/PARSER_V3.md) for the scope of the checks and privacy boundaries.

To regenerate the bundled classifier, run `python -m ml.train_parser.train_project_roles` from the repository root in a training environment with PyTorch, NumPy, ONNX and ONNX Runtime. It uses CUDA when available, trains on 15,000 synthetic project sections and checks CPU ONNX output against PyTorch on 800 sections with different names, tools and descriptions. These examples share layout templates; their line accuracy does not estimate real CV accuracy. Run `python -m eval.cv_parse_eval --provider local` in the backend environment to check reconstruction. Exact project count includes zero-project fixtures. Title, technology and description scores use only fixtures with annotated projects.

The parser returns validated snake-case dates (`start_date`, `end_date`). Matching accepts legacy camel-case date input during migration. `POST /match-jobs?top=10` takes an envelope:

```json
{"cv":{"skills":["Python"],"location":"Dhaka"},"preferences":{"workplace":"any","locations":[],"minimum_salary":null,"exclude_confirmed_requirement_gaps":false}}
```

The response contains `matches`, `total_indexed`, `total_eligible`, `candidates_ranked`, `snapshot_version`, `score_version` and `warnings`. `total_eligible` counts expiry/listing-preference survivors before the optional recognized-requirement-gap filter. `candidates_ranked` counts the semantic/BM25 retrieval union before that filter. Score components can be null; overall scores indicate heuristic relative fit. Unknown facts do not become invented zero requirements or free score bonuses. Unknown requested locations skip hard location filtering and return warnings; broader geographic resolution remains future work.

There is one parsing slot and one matching slot per process, with 503 busy responses and per-IP 429 rate responses. Streaming body limits run before multipart parsing. Provider timeouts return 504; invalid/unavailable provider output returns a safe 502. Configure trusted ingress proxy IPs for the limiter; never blindly trust arbitrary forwarded headers.

Export the current API schema without loading inference models or contacting a provider:

```bash
uv run --locked python -m scripts.export_openapi
```

The exported schema is [openapi.json](openapi.json). Run `cd frontend && bun run api:types` whenever backend schemas change.

## Nightly publication and refresh

![Nightly Snapshot Publication and Atomic Refresh](../diagrams/snapshot-refresh.svg)

*Source: [snapshot-refresh.html](../diagrams/snapshot-refresh.html)*

`.github/workflows/nightly-v2.yml` scrapes, normalizes, embeds, validates and publishes an immutable GitHub release, then commits `artifacts/latest.json`. Set repository variables:

- `MODEL_REVISION=faf4aa4225822f3bc6376869cb1164e8e3feedd0`.
- `MINIMUM_INDEX_JOBS` to a reviewed positive active-job floor. It deliberately fails publication when unset.

The workflow runs at midnight UTC (06:00 Asia/Dhaka). Each run checks the current listing pages and restores `backend/data/jobs.csv` from the latest `recruitbd-details-v1-` Actions cache. New or changed listings trigger detail requests. Unchanged entries refresh every 3–7 days to catch detail-only edits. Removed listings drop out immediately. A cache miss triggers a full scrape. The scraper checkpoints every 250 new rows and shares a cooldown across workers on HTTP 429.

The build job retains the validated archive and pointer as a workflow artifact for two days. If only publication fails, use **Re-run failed jobs** within that window. The publish job verifies the archive, checks an existing release for identical content and skips older snapshots when a newer pointer is live. Only this job needs repository write access.

Set `SNAPSHOT_POINTER_URL` to your controlled public pointer and include each download/redirect host in `SNAPSHOT_ALLOWED_HOSTS`. Runtime polls hourly, bounds downloads and archive extraction, validates hashes/model compatibility and atomically activates the snapshot. Bad downloads preserve the previous snapshot. Existing readers finish with their original mapping. A retained identical build can be reused for rollback or an activation retry; conflicting contents under the same ID are rejected. Private GitHub releases require a separate authenticated storage adapter.

Release/pointer publication needs `contents: write`. Branch protection may require another pointer destination; do not weaken protections automatically. Review live upstream source/salary conventions and publication counts before rollout.

## Optional Supabase accounts & RLS schema

Anonymous CV parsing and matching require no database. To enable cloud-synced profiles and the Saved Jobs & Application Tracker (`/me/profile`, `/me/saved-jobs`), apply [backend/migrations/001_initial.sql](../../backend/migrations/001_initial.sql) and configure `SUPABASE_URL` and `SUPABASE_PUBLISHABLE_KEY` (the API forwards the user's Bearer JWT to PostgREST so Postgres RLS enforces isolation without needing a `service_role` key).

![User Profiles and Saved Jobs Physical Schema](../diagrams/database-schema.svg)

*Source: [database-schema.html](../diagrams/database-schema.html)*

## Deployment

Build with the repository root as Docker context:

```bash
docker build --build-arg MODEL_REVISION=faf4aa4225822f3bc6376869cb1164e8e3feedd0 -t recruitbd-backend .
docker volume create recruitbd-index
docker run --name recruitbd-backend --cpus=2 --memory=1g --memory-swap=1g --env-file .env -p 8000:8000 -v recruitbd-index:/app/index recruitbd-backend
```

The image contains the serving dependency set and pinned model; CI-only FastEmbed/Torch-free indexing helpers stay outside the serving environment. Source and model files are readable by the non-root runtime user. The index volume must be writable by UID 10001. Configure a valid public snapshot pointer for cold startup with an empty volume. Docker sets `MODEL_DIR=/app/models/embedding` and `INDEX_DIR=/app/index`; `PORT` controls the listening port.

On Railway, change the service source root to the repository root, select the root Dockerfile and set service variable `MODEL_REVISION` to the same pinned SHA. The Dockerfile declares its corresponding build `ARG`. Set runtime variables, health-check path `/readyz`, timeout 180 seconds, failure restart policy with maximum retries 3 and a writable `/app/index` volume if available. Railway currently deprecates Config as Code for new services. Use the dashboard/current IaC workflow and verify the hosting settings before rollout. See [Dockerfile variables](https://docs.railway.com/builds/dockerfiles), [Config as Code status](https://docs.railway.com/config-as-code) and [health checks](https://docs.railway.com/deployments/healthchecks).

Test the actual 2 vCPU/1 GiB Linux container with long documents, simultaneous parse/match, repeated refresh and cold startup. Earlier Windows measurements are not a Linux memory guarantee. Real-world held-out English/Bangla ranking quality and scanned-CV OCR accuracy remain important pre-release evaluations. Geographic IDs/hierarchy and distributed quotas are not implemented. The current implementation was neither deployed nor published during this task.
