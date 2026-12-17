# Backend validation — 2026-10-04

The backend was implemented on the checked-out `rewrite` branch. Tests and package builds used an isolated scratch environment, preserving the existing project virtual environments and frontend files.

| Check | Result |
|---|---|
| Locked backend regression suite | 67 passed, including rejection of non-array and incompatible ONNX outputs |
| Ruff lint and formatting | Passed |
| ty diagnostics | `encoding.py`, `extraction.py`, `config.py` and `normalization.py` passed against the locked environment |
| Installable package | Wheel and source distribution built; installed wheel verified outside the checkout, with no local assets or secrets bundled |
| Launchers | Console entry point uses `backend.main:main`; module launchers are `python -m backend` and `python -m backend.main` |
| Layout | The maintained implementation is directly in `backend/*.py`; helpers are in `scripts/` |
| API schema | Exported to `docs/backend/openapi.json` without inference/provider calls |
| Extraction lifecycle | Timeout and cancellation kill/reap the worker; Bangla and non-ASCII DOCX text survives the subprocess pipe |
| Real local integration | `/health`, `/readyz`, `/parse-cv`, `/match-jobs` returned 200 |

The extraction subprocess no longer sets memory/CPU resource limits; its memory CLI option and configuration field have been removed. Upload, archive, page, text and wall-clock timeout limits still apply. ONNX output is checked for a dense NumPy array before pooling, and CV experience consumers use the declared `experience` field.

The suite emits one existing Starlette warning about its HTTPX test-client transition. The locked dependency set retains HTTPX; this warning is not a failing check.

The local integration probe used the pinned quantized MiniLM ONNX bundle, a synthetic Bangla DOCX, real subprocess extraction and real Gemini SDK initialization. Generation was replaced by fixture output; no CV was sent to a provider. Five active listings were embedded for this smoke test, and three matches were returned. It verified the installed package and API wiring, not recommendation quality.

Observed elapsed time was 3.53 seconds with approximately 681.5 MiB peak process-tree RSS sampled every 25 ms. These measurements came from the Windows host without a CPU or cgroup limit, using only five indexed jobs. They do not establish production capacity on a 2 vCPU/1 GiB Linux container. The source CSV was read without modification; the model bundle and generated smoke snapshots stayed outside the delivered code changes. The incompatible indexes from the removed matcher were deleted at the user's request.

The Docker daemon was not running, so image build/run and the Linux memory/CPU boundary were not tested. Real provider generation/factual accuracy, live scraping/publication permissions, full-corpus resource tests and held-out English/Bangla relevance evaluation remain rollout checks. No deployment, GitHub publication or frontend migration was performed.

See [IMPLEMENTATION.md](IMPLEMENTATION.md) for setup and rollout instructions. Superseded backend source and configuration files have been removed from the repository.
