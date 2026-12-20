# Training Guide

The default `local-rules` parser uses a bundled project classifier and needs no local training. The optional encoder adds line classification and entity extraction. See [CV parser experiments](PARSER_RESEARCH.md) for the project classifier, matched MiniLM and XLM-R fine-tuning runs, padding benchmarks, reproduction commands and deployment decision.

See [Parser V3](PARSER_V3.md) for the subsequent extraction and validation changes, private PDF evaluation and the criteria for the next training run.

The [document context pilot](DOCUMENT_CONTEXT.md) covers V3.2 data generation, the CUDA comparison, training-only augmentation and private transfer measurements. These experimental heads are separate from the production bundle.

Use the [calibration and annotation protocol](CALIBRATION.md) to compare the frozen heads on unfamiliar templates or validate paired local annotations. The challenge generator is evaluation-only.

The [PDF training pilot](PDF_TRAINING.md) compares logical profile lines with the same examples rendered and re-extracted through the production PDF reader.

| Model | Purpose | Trained locally? | Output (gitignored) |
|---|---|---|---|
| Dual-head CV parser | Line roles + BIO entity spans for CVs | Yes, GPU or Colab | `backend/models/parser/` |
| Bi-encoder (E5) | Dense job/CV retrieval | Colab/Kaggle notebook | `backend/models/embedding/` |
| LightGBM reranker | Stage-2 `ltr-v2` scoring | Colab/Kaggle notebook | `ranker.onnx` + `ranker_meta.json` |
| Distilled job extractor | Offline skill extraction at index time | Colab/Kaggle notebook | `student_extractor.json` |

Model weights and bundles under `backend/models/` are not committed. Retrain or copy them onto each machine. The small `backend/project_roles.onnx` classifier ships with the source.

### Release the MiniLM parser to the existing Hugging Face Space

The Space sync workflow copies `app.py`, `backend/` and `scripts/` from `main`, excluding local weights. Deploy the updated code before setting the release pin. The embedding model and job index use their existing configuration. This release path accepts the quantized dual-head parser only. Experimental `context.pt` heads require a different runtime.

1. From the repository root, validate the local bundle and run sample inference. Authenticate locally with a Hugging Face account allowed to create and write the private model repository. Keep credentials out of Git.

   ```powershell
   uv run --locked --group index python -m scripts.parser_release
   hf auth login
   uv run --locked --group index python -m scripts.parser_release --publish
   ```

2. The publisher creates or reuses `AtifChy/RecruitBD-Parser`, refuses a public destination, and uploads only `parser_bundle.json`, `parser_quantized.onnx`, `tokenizer.json` and `tokenizer_config.json`. Use `--repo owner/name` for a different private repository. Record the printed `PARSER_MODEL_REPO` and `PARSER_RELEASE` values with the release.
3. Add `PARSER_HF_TOKEN` as a GitHub Actions repository secret with read access to the model. The deployment workflow on `main` copies it to the Space secrets using the separate `HF_TOKEN` with Space write access. Run the workflow manually on `main` after rotating the token. Removing the GitHub secret skips synchronization; revoke the old token and remove it from the Space as well. In [Space settings](https://huggingface.co/spaces/AtifChy/RecruitBD-AI/settings), add the two printed values as **variables**, setting `PARSER_RELEASE` last. It combines the immutable 40-character model commit and the 64-character manifest SHA-256 with a colon. Keep `CV_PARSER_PROVIDER=hybrid` to retain the current retry policy.
4. After restart, check the active revision and mode:

   ```powershell
   Invoke-RestMethod https://atifchy-recruitbd-ai.hf.space/health |
       Select-Object parser_mode, parser_model_revision, ready
   ```

   Expect `hybrid(local-onnx)` and the exact pinned commit. A local-only provider reports `local-onnx`. Readiness also depends on the embedding model and a fresh job index. Verify a synthetic CV before using the release.

Startup prefers the Hub cache and checks the manifest, payload digests and sample inference before serving. If loading fails, the Space logs the exception type, uses rules and reports a null revision. A corrupted cache may need clearing. For rollback, restore the prior `PARSER_RELEASE` and corresponding repository, or remove the pin to restore normal local bundle discovery. Restart and verify `/health` again.

## 1. Dual-head CV parser

One shared encoder (default `paraphrase-multilingual-MiniLM-L12-v2`, configurable via `--base-model`) feeds two heads:

- **Line head**: classifies each CV line into one of 13 roles (`HEADER_NAME`, `CONTACT`, `SUMMARY`, `SECTION_HEADER`, `EXP_HEADER`, `EXP_BODY`, `PROJECT_HEADER`, `EDU_ENTRY`, `SKILL_LINE`, `CERT_LINE`, `LANG_LINE`, `REF_LINE`, `OTHER`).
- **NER head**: tags tokens with 21 BIO labels (`NAME`, `TITLE`, `COMPANY`, `DATE_START`, `DATE_END`, `DEGREE`, `INSTITUTION`, `YEAR`, `LOCATION`, `SKILL`).

Spans are decoded as verbatim substrings of the input, snapped to whole-word boundaries. The model cannot invent text. At runtime `ONNXCVParser` layers the model on top of `RuleBasedCVParser` and filters to taxonomy skills in prose lines.

### 1.1 Local GPU training (Windows or Linux)

Training dependencies (PyTorch, Transformers) are large, so use an isolated venv instead of the serving environment. The commands below use PowerShell paths; use `.venv/bin/python` on Linux.

```powershell
# 1. Isolated training environment (CUDA wheels are picked automatically)
uv venv work/.train-venv --python 3.13
uv pip install --python work/.train-venv/Scripts/python.exe --torch-backend=auto `
    torch transformers scikit-learn onnx onnxscript onnxruntime tokenizers numpy pydantic pydantic-settings

# 2. Generate the synthetic EN/BN/Banglish dataset (uses the serving env)
uv run --no-sync python -m ml.train_parser.generate_dataset --count 5000 --output-dir work/parser_dataset_v2

# 3. Train (about 8 minutes on an RTX 3070 Laptop GPU, 8 GiB)
work/.train-venv/Scripts/python.exe -m ml.train_parser.train_parser `
    --data-dir work/parser_dataset_v2 --output-dir work/parser_ckpt_v2 `
    --epochs 3 --batch-size 64 --lr 4e-5 --max-length 96

# 4. Export to dynamic INT8 ONNX (refuses to overwrite an existing directory)
work/.train-venv/Scripts/python.exe -m ml.train_parser.export_parser_onnx `
    --checkpoint work/parser_ckpt_v2/best --output backend/models/parser_v2

# 5. Activate: replace the live bundle and restart the API
Remove-Item -Recurse -Force backend/models/parser
Rename-Item backend/models/parser_v2 parser
```

Notes:

- Training uses BF16 autocast when the GPU supports it and falls back to CPU otherwise (much slower). Tokenization happens once up front, so the GPU stays busy.
- `train_parser` evaluates the best checkpoint on the held-out `test.jsonl` and writes `test_metrics` into `train_config.json`.
- The exporter builds an FP32 ONNX graph (opset 17, dynamic batch and sequence axes), quantizes it to INT8, writes SHA-256 hashes into `parser_bundle.json`, and smoke-tests the bundle through `ONNXCVParser`.
- Use `uv run --no-sync ...` for serving-env commands while a backend server is running. Otherwise `uv` tries to replace the locked `recruitbd-ai.exe`.
- `/health` reports `"parser_mode": "local-onnx"` once the bundle loads. If the folder is missing or a checksum fails, the API falls back to `local-rules`.

### 1.2 Colab / Kaggle (no local GPU)

Open [train_cv_parser_colab.ipynb](../../ml/notebooks/train_cv_parser_colab.ipynb) on a free T4. It runs the same three scripts and produces the same bundle. Download it and unzip into `backend/models/parser/`.

### 1.3 Training data

[generate_dataset.py](../../ml/train_parser/generate_dataset.py) writes `train/val/test.jsonl` with exact line roles and character-offset entity labels. The split is a deterministic hash of the CV index (80/10/10).

| Template family | What it teaches |
|---|---|
| Classic single-column | `Skills:` prefixes, `Title at Company (dates)`, pipe and dash headers |
| Bangla and Banglish | Bangla digits and dates (`বর্তমান`), Bangla section headers |
| Headerless CVs (about 18%) | Roles inferred without section headings |
| RenderCV / modern layout | `Languages: ...` inside Technical Skills, 2-line Education with CGPA and coursework bullets, multi-line projects with a tech-stack line, `Last updated ...` and `Name – 1/1` footers labelled `OTHER`, student CVs with no jobs |

The v2 dataset has 5,000 CVs across 7 sectors (`4,049 train / 477 val / 474 test`).

### 1.4 Results

Hardware: NVIDIA GeForce RTX 3070 Laptop GPU (8 GiB), PyTorch 2.16 + CUDA 13.2, BF16.

| Run | Dataset | Epochs | Final train loss | Val and test line macro-F1 | Val and test NER micro-F1 | Bundle |
|---|---|---:|---:|---:|---:|---|
| v1 | 4,500 CVs | 4 | 0.0064 | 1.000 | 1.000 | 112.7 MB INT8 |
| v2 (active) | 5,000 CVs, RenderCV templates | 3 | 0.0050 | 1.000 | 1.000 | 112.7 MB INT8 |

> [!WARNING]
> A score of 1.000 on the synthetic split shows the model learned the templates. It does not show real-world accuracy. v1 scored 1.000 and then failed on a real RenderCV resume (it took `Last updated in Nov 2026` as the name and put all skills under `languages`), which is why v2 and the rule fixes exist. Judge quality on real CVs.

### 1.5 Checking quality on real CVs

1. Run the fixture eval:
   ```bash
   uv run --no-sync python -m eval.cv_parse_eval --provider local
   ```
2. Parse a real PDF through the API and inspect the JSON: name, skills (no coursework or prose), one entry per project or job, one education entry per degree.
3. When a layout fails, add that template to `generate_dataset.py` and a regression test to `tests/test_local_parser.py`, then retrain. Do not rely on more epochs.

## 2. Job snapshot (retrieval corpus)

Matching quality depends on the indexed jobs as much as on the models. A snapshot of 49 jobs from one listing page held no software roles, so a CS resume matched school-teacher listings at 34%.

```bash
# Scrape live Bdjobs listings (rate-limited, roughly 6 jobs/s)
uv run --no-sync python -m backend.scraper --output backend/data/jobs.csv --limit 600

# Build a new immutable snapshot (new build ID every time)
uv run --no-sync python -m backend.indexer --csv backend/data/jobs.csv \
    --model-dir backend/models/embedding --output backend/index/snapshots/local-v3 \
    --archive work/local-v3.zip --build-id local-v3

# Activate (PowerShell)
[IO.File]::WriteAllText((Join-Path (Get-Location) 'backend/index/current.txt'), 'local-v3')
```

Observed with a 600-job snapshot: a full-stack TypeScript/Next.js/NestJS/C# resume matched full-stack and software-engineer listings at about 58–69%, with unrelated roles dropping below 50%. The nightly workflow (`.github/workflows/nightly-v2.yml`) automates this in CI.

## 3. Skill taxonomy

Skill recognition comes from `backend/data/taxonomy/skills_taxonomy.json` (aliases plus per-sector skill lists). It is the main lever for matching quality:

- Add new tools to the right sector list, plus aliases such as `nestjs` → `nest.js` or `asp.net core mvc` → `asp.net core`.
- Re-run `pytest -q`, then rebuild the snapshot so job skills use the same vocabulary as parsed CVs.
- Short ambiguous terms (`go`, `r`, `it`) are only accepted in explicit skill lists, never in prose (`PROSE_STOP_SKILLS` in `backend/normalization.py`).

## 4. Other models

The bi-encoder, LTR reranker, and distilled extractor all need GPU time or labelled data. Run them from the notebooks in [ml/notebooks/](../../ml/notebooks/); the ablation table in [MODEL_CARD.md](MODEL_CARD.md) stays empty until those evaluations run. The ranker needs human relevance labels in `eval/ground_truth_v2.json`; see the commands in the Model Card.
