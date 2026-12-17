# RecruitBD-AI

RecruitBD-AI parses CVs and ranks active Bangladesh job listings. The Python backend uses hosted structured parsing, bounded document extraction and local quantized ONNX retrieval. The React frontend uses Zustand and React Query to integrate with the v2 API.

## Backend setup

The rewrite uses FastAPI, Pydantic Settings, hosted Gemini CV parsing, a quantized ONNX matcher and immutable job snapshots built in nightly CI. Ollama is optional on a separate server. Production targets one worker on 2 vCPU / 1 GiB RAM.

Run from the repository root with Python 3.13 and uv 0.12.22:

```bash
uv sync --locked --group index
uv run --locked --group index pytest -q
uv run --locked ruff check .
```

Copy `.env.example` to the root `.env`, configure the parsing provider, prepare the pinned model and build/activate a compatible snapshot. Then run:

```bash
uv run --locked recruitbd-ai --host 127.0.0.1 --port 8000
```

See [the backend implementation guide](docs/backend/IMPLEMENTATION.md) for the exact model/index commands, API contract, nightly publication, Docker setup and migration checks. No model downloads or index builds occur at API startup. Build a compatible snapshot using the guide before serving matches.

The frontend supports the v2 profile/preferences request and matching response envelope, including warnings and nullable score components. Backend parsing can be tested through `/docs`; `/health` reports liveness and `/readyz` reports readiness.

## Frontend Setup

The frontend uses React, TypeScript, Zustand, React Query and shadcn/ui. See [its implementation and validation guide](frontend/README.md).

1. **Navigate to the Frontend Directory**

   ```bash
   cd frontend
   ```

2. **Install Dependencies**

   ```bash
   bun install --frozen-lockfile
   ```

3. **Configure Environment Variables**
   Ensure the frontend knows how to communicate with the backend. Check the `.env` file in the `frontend/` directory (or create one):

   ```env
   VITE_API_URL="http://localhost:8000"
   ```

   _(Note: The backend defaults to 8000, so ensure this matches)._

4. **Run the Frontend Server**

   ```bash
   bun run dev
   ```

   _The frontend will typically run at `http://localhost:5173`._

## Backend API

Upload PDF/DOCX CVs to `POST /parse-cv`, review the returned profile, then submit `{cv, preferences}` to `POST /match-jobs?top=10`. The response is an envelope containing matches, corpus/candidate counts, snapshot identity and warnings. Scores indicate relative fit; unknown requirements remain explicit.

The backend implementation lives directly in `backend/*.py`; maintenance commands live in `scripts/`. Root `pyproject.toml` and `uv.lock` define its dependencies. The nightly v2 workflow publishes validated snapshots, and the runtime validates/downloads them hourly.