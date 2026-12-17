# Backend rewrite

The `rewrite` branch implements the reviewed backend directly in `backend/*.py` (with static Bangladesh taxonomies under `backend/data/taxonomy/`). Each file contains the implementation; there is no forwarding layer or `src` package. Maintenance commands live in `scripts/` and active tests in `tests/`. Superseded backend files have been removed. The root `pyproject.toml` and `uv.lock` are authoritative. Run commands from the repository root. The `frontend/` application integrates with the v2 API contract and can regenerate wire types from `docs/backend/openapi.json` via `bun run api:types`.

```text
backend/
  app.py              # FastAPI factory and document worker management
  config.py           # Pydantic Settings
  schemas.py          # CV, matching and snapshot contracts
  extraction.py       # bounded layout-aware PDF/DOCX worker (+ optional local RapidOCR)
  local_parser.py     # deterministic EN/BN rules + optional dual-head INT8 ONNX CV parser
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
  prepare_model.py
  publish_pointer.py
  check_publication.py
  export_openapi.py
  benchmark.py
  load_probe.py
tests/
```

## Local setup

Use Python 3.13 and uv 0.12.22. Install development/indexing dependencies only on your development machine or in CI:

```bash
uv sync --locked --group index
uv run --locked --group index pytest -q
uv run --locked ruff check .
uv run --locked ruff format --check .
```

Copy `.env.example` to the repository-root `.env`. By default, RecruitBD-AI runs fully offline with zero API keys (`CV_PARSER_PROVIDER=local` and `ADVISOR_PROVIDER=local`). To enable optional cloud escalation or LLM-generated advice, set `CV_PARSER_PROVIDER=hybrid` (or `gemini`) and `ADVISOR_PROVIDER=gemini` with `GOOGLE_API_KEY` and a supported `GEMINI_MODEL` for your account. For offline OCR on scanned PDFs/images, install the optional OCR group (`uv sync --locked --group ocr`). The example file contains placeholders. The previous `backend/.env` is preserved but is not automatically loaded by the root command. Never put the key in the frontend or commit it. Pydantic Settings rejects unknown keys in the dedicated backend environment file; use `CV_PARSER_PROVIDER` for new configuration (`PARSER_PROVIDER` remains accepted).

Prepare the pinned embedding model once:

```bash
uv run --locked --group index python -m scripts.prepare_model --revision faf4aa4225822f3bc6376869cb1164e8e3feedd0 --output backend/models/embedding
```

Model preparation refuses to overwrite an existing directory. A model/recipe/runtime-version change requires a new bundle and compatible job snapshot. The serving process does not download a model or build the corpus index at startup.

Build a local snapshot from the existing CSV, using a new output directory/build ID on every run:

```bash
uv run --locked python -m backend.indexer --csv backend/data/jobs.csv --model-dir backend/models/embedding --output backend/index/snapshots/first-local --archive work/first-local.zip --build-id first-local
```

Activate it in PowerShell:

```powershell
[IO.File]::WriteAllText((Join-Path (Get-Location) 'backend/index/current.txt'), 'first-local')
```

Or on Linux/macOS:

```bash
printf %s first-local > backend/index/current.txt
```

Build and activate a compatible snapshot before serving matches. Start the API:

```bash
uv run --locked recruitbd-ai --host 127.0.0.1 --port 8000
```

`uv run --locked python -m backend.main` also launches the new API. For development reload, add `--reload`. Production uses one worker, two ONNX intra-op threads and one tokenizer. Missing model/index/provider configuration is visible through health responses; it does not trigger index building or local Ollama startup.

## API contract

![CV Parse and Match Request Lifecycle](../diagrams/request-lifecycle.svg)

*Source: [request-lifecycle.html](../diagrams/request-lifecycle.html)*

`GET /health` returns liveness (200) and readiness details. `GET /readyz` returns 503 until a compatible encoder, fresh index and configured parser exist. Provider reachability is `not_checked`: health checks do not send paid model requests.

`POST /parse-cv` accepts multipart field `file` with PDF, DOCX, or image CVs (PNG, JPG, WebP). Limits are 10 MiB upload, 20 PDF pages, 30,000 extracted characters, 20 MiB expanded DOCX and 15 seconds extraction time. The extraction subprocess has no manually imposed memory or CPU resource limits. Temporary uploads are deleted after success or failure. Text-based PDFs use word-coordinate 2-column reading-order recovery before local parsing (`RuleBasedCVParser` + optional dual-head INT8 ONNX model in `backend/models/parser/`). Scanned/image-only PDFs and image uploads use local RapidOCR (`--group ocr`) when installed, or automatically route through Gemini multimodal parsing when `CV_PARSER_PROVIDER=hybrid` or `gemini` (non-vision providers like text-only Ollama without local OCR return 422).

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

The v2 workflow retains the existing midnight UTC schedule (06:00 Asia/Dhaka); change its cron to `0 18 * * *` if Bangladesh midnight is intended. The original workflow has been removed, leaving a single active publisher. Schedules start on the default branch after merging; validate a manual v2 publication before merging or deploying. No GitHub workflow was executed by this implementation task.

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
