# RecruitBD-AI

[![Website status](https://img.shields.io/website?url=https%3A%2F%2Frecruit-bd-ai.vercel.app&label=Website)](https://recruit-bd-ai.vercel.app)
[![API readiness](https://img.shields.io/website?url=https%3A%2F%2Fatifchy-recruitbd-ai.hf.space%2Freadyz&label=API)](https://atifchy-recruitbd-ai.hf.space/readyz)
[![Backend checks](https://img.shields.io/github/actions/workflow/status/RecruitBD-AI/RecruitBD-AI/backend-checks.yml?branch=main&label=Backend)](https://github.com/RecruitBD-AI/RecruitBD-AI/actions/workflows/backend-checks.yml)
[![Frontend checks](https://img.shields.io/github/actions/workflow/status/RecruitBD-AI/RecruitBD-AI/frontend-checks.yml?branch=main&label=Frontend)](https://github.com/RecruitBD-AI/RecruitBD-AI/actions/workflows/frontend-checks.yml)

RecruitBD-AI helps job seekers match a CV to active jobs in Bangladesh. Upload a CV, review the extracted skills and experience, then compare openings and get career advice in English or বাংলা.

**[Open RecruitBD](https://recruit-bd-ai.vercel.app)** · [API docs](https://atifchy-recruitbd-ai.hf.space/docs) · [Hugging Face Space](https://huggingface.co/spaces/AtifChy/RecruitBD-AI)

The website badge checks the Vercel homepage. The API badge checks `/readyz`, which returns HTTP 503 when the backend isn't ready to serve matches. Badge updates may lag during deployments.

## What you can do

- **Parse a CV:** Extract text from PDF and DOCX files, including two-column layouts. Optional local OCR handles scanned PDFs and images.
- **Find relevant jobs:** Combine keyword search (BM25) with semantic search using ONNX embeddings. The matcher recognizes Bangla and English aliases for skills and locations, and salaries in BDT.
- **Compare offers:** Inspect job details, compare up to three listings side by side, and export results as CSV.
- **Plan applications:** Ask the career advisor about a match. With Supabase configured, sign in to save jobs and track applications across devices.

## Run locally

Use Python 3.14 (3.13 is also supported), [uv](https://docs.astral.sh/uv/) and [Bun](https://bun.sh/). The default parser and advisor run locally without API keys. Initial setup needs internet access to download the embedding model and fetch job listings.

### 1. Start the FastAPI backend

From the repository root:

```bash
uv sync --locked --group index
uv run --locked --group index python -m scripts.setup_local
uv run --locked recruitbd-ai
```

Setup creates `.env` from [`.env.example`](.env.example) if missing, downloads the pinned model, fetches up to 200 listings and builds a searchable index. Pass `--skip-scrape` to reuse `backend/data/jobs.csv`.

Check [readiness](http://127.0.0.1:8000/readyz) or explore the [interactive API docs](http://127.0.0.1:8000/docs). Add `--reload` to `recruitbd-ai` for development.

### 2. Start the React frontend

In a second terminal, from the repository root:

```bash
cd frontend
bun install --frozen-lockfile
bun run dev
```

Open [localhost:5173](http://localhost:5173). The frontend calls `http://localhost:8000` by default. For a different API, set `VITE_API_URL` in `frontend/.env.local` and allow the frontend origin in the backend's `CORS_ORIGINS`.

### Optional features

| Feature | Configuration |
| --- | --- |
| Offline OCR | Start the server with `uv run --locked --group ocr recruitbd-ai`. |
| Gemini | Set `GOOGLE_API_KEY` in the root `.env`. Choose `CV_PARSER_PROVIDER=hybrid` for low-confidence fallback, `gemini` for direct parsing, or `ADVISOR_PROVIDER=gemini` for advice. These modes can send CV data to Google. |
| Ollama | Set either provider to `ollama` and configure `OLLAMA_URL` and `OLLAMA_MODEL`. |
| Saved jobs and tracking | Apply the [Supabase migration](backend/migrations/001_initial.sql). Set `SUPABASE_URL` and `SUPABASE_PUBLISHABLE_KEY` in `.env`, and the corresponding `VITE_SUPABASE_URL` and `VITE_SUPABASE_PUBLISHABLE_KEY` in `frontend/.env.local`. |

## Architecture and deployment

![RecruitBD-AI system architecture](docs/diagrams/system-architecture.svg)

The React/Vite frontend runs on Vercel. The [Space deployment workflow](.github/workflows/deploy-hf-space.yml) uploads the FastAPI backend and Gradio entry point to Hugging Face. The Space uses Python 3.12 and a separate [requirements file](requirements.txt) to accommodate Gradio's MCP dependencies. Local development and Docker use `uv.lock`.

The [nightly workflow](.github/workflows/nightly-v2.yml) builds and validates a job index snapshot. See the [snapshot refresh diagram](docs/diagrams/snapshot-refresh.svg) and [backend guide](docs/backend/IMPLEMENTATION.md) for publication and serving details.

**Upgrading ONNX Runtime or tokenizers:** Back up `backend/models/embedding`, then run `uv run --locked --group index python -m scripts.setup_local --force-model`. This replaces the existing model directory and rebuilds the index with the installed versions.

## Development checks

Run the backend checks from the repository root:

```bash
uv audit --locked
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked --group index pytest -q
```

Run the frontend checks from `frontend/`:

```bash
bun run typecheck
bun run lint:check
bun run test
bun run build
```

After updating the [OpenAPI schema](docs/backend/openapi.json), run `bun run api:types` from `frontend/` to regenerate TypeScript types.

## Further reading

- [Backend validation](docs/backend/VALIDATION.md) · [Request lifecycle](docs/diagrams/request-lifecycle.svg) · [Frontend workflow](docs/diagrams/frontend-workflow.svg)
- [Model training](docs/ml/TRAINING.md) · [CV parser experiments](docs/ml/PARSER_RESEARCH.md) · [Model card and evaluation](docs/ml/MODEL_CARD.md) · [Training notebooks](ml/notebooks/)
- [Database schema](docs/diagrams/database-schema.svg) · [License](LICENSE)
