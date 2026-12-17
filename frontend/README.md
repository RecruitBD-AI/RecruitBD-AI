# RecruitBD frontend

React 19, Vite, TypeScript and shadcn/ui, integrated with the FastAPI v2 backend.

```bash
bun install --frozen-lockfile
bun run dev
```

Set `VITE_API_URL` in `.env.development` to the backend origin (default `http://localhost:8000`). A production build can use `.env.production` or a build-time environment variable. Never put provider credentials in frontend environment variables. The backend CORS configuration must allow the frontend origin; local development defaults to `http://localhost:5173`.

Upload a PDF/DOCX CV of up to 10 MiB, review the extracted profile, choose preferences and run matching. Experience dates use `start_date` and `end_date`. Matching posts `{ cv, preferences }` with `top=1..100` and consumes the response envelope, including corpus counts, snapshot identity and warnings.

Zustand owns navigation, the selected file, editable profile draft, preferences and result controls. React Query owns backend health and the parse/match mutations. Health polling is shared and differentiates offline, degraded and ready states. Parsing and matching have separate availability checks, so a stale usable index can still serve matches with backend warnings. POST requests are not retried automatically. Cancelling or restarting aborts requests and invalidates earlier sessions.

## Workflow State Machine

![Frontend Workflow State Machine](../docs/diagrams/frontend-workflow.svg)

*Source: [frontend-workflow.html](../docs/diagrams/frontend-workflow.html)*

CVs and results stay in memory and are not persisted to browser storage. Scores represent relative fit; null components are displayed as unknown/inapplicable. Eligible/ranked counts precede the optional confirmed-gap filter. Missing skills mean the CV contains no evidence of them. Demo results are labeled illustrative and never link to live vacancies.

Validation:

```bash
bun run typecheck
bun run lint
bun run test
bun run build
```

Contract tests cover multipart uploads, v2 envelopes, structured backend errors, cancellation, validation limits, state reset, nullable scores and demo filtering. Live parsing/matching requires the backend's configured provider, model and job snapshot; see `../docs/backend/IMPLEMENTATION.md`.
