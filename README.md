# RecruitBD-AI

RecruitBD-AI parses CVs (PDF, DOCX, scanned PDFs, and images) and ranks active Bangladesh job listings using hybrid quantized ONNX retrieval, Bangladesh domain taxonomies, optional LightGBM Learning-to-Rank reranking, and an on-demand EN/BN AI Career Advisor.

## Architecture

![RecruitBD-AI System Architecture](docs/diagrams/system-architecture.svg)

*Source: [system-architecture.html](docs/diagrams/system-architecture.html)*

## Key Capabilities

- **Zero-API-Cost Local CV Parsing (Default)**: Layout-aware 2-column PDF/DOCX extraction + prompt-injection-immune EN/BN parser (`RuleBasedCVParser` + custom dual-head INT8 ONNX Line Classifier & BIO NER), optional offline RapidOCR (`--group ocr`), and confidence-gated `hybrid` Gemini multimodal escalation (`CV_PARSER_PROVIDER=local | hybrid | gemini | ollama`).
- **Bangladesh Domain Intelligence**: 64 districts / 8 divisions / Dhaka & Chattogram metro zones, 300+ multi-sector skills (IT, Banking/Finance, RMG/Textiles, Engineering, Sales/Marketing, HR/NGO/Healthcare/Education), Bangla/English aliases, and BDT salary parsing.
- **Hybrid Retrieval & ML Pipeline**: CPU INT8 ONNX bi-encoder + BM25 retrieval, shared 18-feature extractor, optional LightGBM LambdaRank ONNX reranker (`ltr-v2`), distilled student job extractor, bilingual IR/CV-parse evaluation harness (`eval/`), and turnkey Colab/Kaggle training notebooks (`ml/notebooks/`).
- **Grounded Career Advisor & Candidate Workflow**: Instant local EN/BN Career Advisor (`ADVISOR_PROVIDER=local`, or optional `gemini`/`ollama`) via `POST /advise-match`, full job detail inspection (`GET /jobs/{job_id}`), side-by-side comparison, UTF-8 CSV export, EN/বাংলা UI toggle, and an optional Supabase-synced Saved Jobs & Application Tracker with Postgres RLS.

## Backend Setup

Run from the repository root with Python 3.14 (3.13 also supported) and `uv`. Runs fully offline by default (`CV_PARSER_PROVIDER=local`, `ADVISOR_PROVIDER=local`) with zero API keys required:

```bash
uv sync --locked --group dev --group index
uv run --locked --group index python -m scripts.setup_local
uv run --locked recruitbd-ai
```

`scripts.setup_local` copies `.env.example` to `.env` (if missing), prepares the pinned embedding model, scrapes 200 active jobs, and builds/activates a local snapshot. Pass `--skip-scrape` to reuse an existing `backend/data/jobs.csv`, or `--reload` on `recruitbd-ai` for development auto-reload.

After an ONNX Runtime or tokenizers upgrade, back up `backend/models/embedding` and run `uv run --locked --group index python -m scripts.setup_local --force-model` to rebuild the versioned bundle and index. This replaces the existing model directory.

Validation:

```bash
uv run --locked ruff check . && uv run --locked ruff format --check . && uv run --locked --group dev --group index pytest -q
```

Optional:
- **Offline scanned-CV OCR**: `uv sync --locked --group ocr`
- **Cloud Gemini escalation / advisor**: set `CV_PARSER_PROVIDER=hybrid`, `ADVISOR_PROVIDER=gemini`, and `GOOGLE_API_KEY` in `.env`

See [docs/backend/IMPLEMENTATION.md](docs/backend/IMPLEMENTATION.md) for deployment & nightly snapshot details, [docs/ml/TRAINING.md](docs/ml/TRAINING.md) for training the CV parser on your own GPU and building the job snapshot, [docs/ml/MODEL_CARD.md](docs/ml/MODEL_CARD.md) for ML evaluation workflows, and [backend/migrations/001_initial.sql](backend/migrations/001_initial.sql) for the optional Supabase Postgres + RLS schema.

## Frontend Setup

```bash
cd frontend
bun install --frozen-lockfile
bun run api:types
bun run dev
```

Validation:

```bash
cd frontend
bun run typecheck && bun run lint && bun run test && bun run build
```
