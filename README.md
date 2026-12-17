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

Run from the repository root with Python 3.13 and `uv`:

```bash
uv sync --locked --group dev --group index
uv run --locked ruff check .
uv run --locked ruff format --check .
uv run --locked --group dev --group index pytest -q
```

Copy `.env.example` to `.env`, set `GOOGLE_API_KEY`, prepare the pinned model, and build/activate a local snapshot:

```bash
uv run --locked --group index python -m scripts.prepare_model --revision faf4aa4225822f3bc6376869cb1164e8e3feedd0 --output backend/models/embedding
uv run --locked --group index python -m backend.scraper --output backend/data/jobs.csv --limit 200
uv run --locked python -m backend.indexer --csv backend/data/jobs.csv --model-dir backend/models/embedding --output backend/index/snapshots/local-v2 --archive work/local-v2.zip --build-id local-v2
printf %s local-v2 > backend/index/current.txt
uv run --locked recruitbd-ai --host 127.0.0.1 --port 8000
```

See [docs/backend/IMPLEMENTATION.md](docs/backend/IMPLEMENTATION.md) for deployment & nightly snapshot details, [docs/ml/MODEL_CARD.md](docs/ml/MODEL_CARD.md) for ML training/evaluation workflows, and [backend/migrations/001_initial.sql](backend/migrations/001_initial.sql) for the optional Supabase Postgres + RLS schema.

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
