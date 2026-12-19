# RecruitBD-AI — ML System & Model Card

## 1. Architecture Overview

![Offline ML Training, Distillation and Two-Stage Ranking Pipeline](../diagrams/ml-pipeline.svg)

*Source: [ml-pipeline.html](../diagrams/ml-pipeline.html)*

RecruitBD-AI uses a two-stage hybrid retrieval and ranking pipeline tailored to the Bangladesh job market (English, Bangla, and code-switched Banglish) while fitting within a **2 vCPU / 1 GiB RAM** CPU-only serving budget:

1. **Document Ingestion & CV Parsing** (`backend/extraction.py`, `backend/providers.py`)
   - Disposable subprocess extraction for PDF/DOCX with magic-byte validation, page/char/zip-bomb bounds, and wall-clock timeout.
   - Automatic multimodal fallback (`GeminiParser.parse_document`) for scanned/image-only PDFs and PNG/JPG/WebP CV uploads using strict Pydantic JSON schema validation (`CV`).
2. **Offline Job Enrichment & Distillation** (`backend/job_extractor.py`, `ml/distill_extractor/`)
   - Curated Bangladesh taxonomy covering **64 districts / 8 divisions / Dhaka & Chattogram zones**, **300+ multi-sector skills** (IT, Data/AI, Banking/Finance, RMG/Textiles, Engineering, Sales/Marketing, HR/NGO/Healthcare/Education), and BDT salary parsing.
   - Optional distilled pure-NumPy student model (`student_extractor.json`) trained from Gemini structured teacher labels, running **offline in nightly CI indexing** (zero runtime API/memory overhead).
3. **Stage 1 — Hybrid Retrieval** (`backend/encoding.py`, `backend/matching.py`)
   - Dense bi-encoder via CPU INT8 **ONNX Runtime** (`paraphrase-multilingual-MiniLM-L12-v2` default; `intfloat/multilingual-e5-small` fine-tuning + INT8 ONNX export supported via `ml/train_biencoder/`).
   - Lexical **BM25** over normalized Bangla/English tokens.
   - Candidate union (`top 100 semantic ∪ top 100 BM25`) protects exact skill/keyword matches against dense recall misses.
4. **Stage 2 — Reranking & Calibration** (`backend/features.py`, `backend/reranker.py`, `ml/train_ranker/`)
   - Shared 18-feature extractor eliminating training-serving skew (`semantic_full`, `bm25_norm`, `semantic_rrf`, `bm25_rrf`, `skill_recall`, `skill_jaccard`, `skill_matched_log`, `skill_missing_log`, `skill_known`, `title_sim`, `title_known`, `exp_ratio`, `exp_gap`, `exp_known`, `edu_ratio`, `edu_field_match`, `location_sim`, `sector_overlap`).
   - Default fallback (`rules-v2`) anchors missing `skill_match` at a conservative prior (`0.30`) rather than inflating listings with missing requirements.
   - Optional **LightGBM LambdaRank** ONNX reranker (`ranker.onnx`, <1 MB, Platt-calibrated `0–100` scores, `score_version: "ltr-v2"`).

## 2. Training & Reproducibility Pipelines

Step-by-step commands, hardware notes, dataset templates, and training results are in [TRAINING.md](TRAINING.md).

| Component | CLI Script | Colab/Kaggle Notebook | Output Artifact |
|---|---|---|---|
| EN/BN Contrastive Pair Builder | `python -m ml.train_biencoder.build_pairs` | `ml/notebooks/train_biencoder_colab.ipynb` | `train/val/test.jsonl` (company-stratified, zero company leakage) |
| Bilingual Bi-Encoder Fine-Tuning | `python -m ml.train_biencoder.train` | `ml/notebooks/train_biencoder_colab.ipynb` | Fine-tuned checkpoint (`multilingual-e5-small`) |
| INT8 ONNX Exporter | `python -m ml.train_biencoder.export_onnx` | `ml/notebooks/train_biencoder_colab.ipynb` | Checksummed `bundle.json` + `model_quantized.onnx` |
| Gemini Teacher Distillation | `python -m ml.distill_extractor.teacher_label` | `ml/notebooks/train_ltr_and_distill_colab.ipynb` | `teacher_job_labels.jsonl` |
| Pure-NumPy Student Extractor | `python -m ml.distill_extractor.train_student` | `ml/notebooks/train_ltr_and_distill_colab.ipynb` | `student_extractor.json` |
| LightGBM LambdaRank LTR | `python -m ml.train_ranker.train_ltr` | `ml/notebooks/train_ltr_and_distill_colab.ipynb` | `ranker.onnx` + `ranker_meta.json` |
| Dual-Head EN/BN CV Parser | `python -m ml.train_parser.train_parser` | `ml/notebooks/train_cv_parser_colab.ipynb` | `parser_quantized.onnx` + `parser_bundle.json` |
| Contextual project classifier | `python -m ml.train_parser.train_project_roles` | Local PyTorch training | `backend/project_roles.onnx` |

## 3. Evaluation & Benchmarks

### CV parser: current decision

Both local modes share the bundled 23,878-byte ONNX project classifier. MiniLM v2 remains the optional encoder. The full-parameter XLM-R Base pilot improved raw line classification but introduced a false project on one fixture and increased CPU latency. See [CV parser experiments](PARSER_RESEARCH.md) for the six-fixture evaluation, five-PDF checks, limitations, model hashes and reproduction instructions.

### Historical local CV parser benchmark (four fixtures, before the project classifier)

| Mode | Model / Size | Schema Pass | Hallucination-Free | Skill Recall | Mean Skill F1 | Headerless Exp/Edu Extraction | Median Latency (CPU) |
|---|---|---:|---:|---:|---:|---|---:|
| `local-rules` | Deterministic EN/BN rules (`0 MB`) | `100%` | `100%` | `100%` | `0.8523` | Fails without headers (`0 / 0`) | **`1.14 ms`** |
| `local-onnx` | Dual-head `paraphrase-multilingual-MiniLM-L12-v2` INT8 ONNX (`112.7 MB`, v2: trained 3 epochs BF16 on an RTX 3070 over 5,000 EN/BN/Banglish and RenderCV-style CVs; held-out synthetic `test_line_macro_f1 = 1.0`, `test_ner_micro_f1 = 1.0`, which reflects template coverage and not real-world accuracy, see [TRAINING.md](TRAINING.md#14-results)) | `100%` | `100%` | `100%` | `0.8523` | Recovers experience & education cleanly (`conf = 1.0`) | **`198.1 ms`** |

### Local Serving Latency & Memory Probe (Live 49-Job Snapshot, Windows Host)
- **Model**: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` (384d INT8 ONNX)
- **Cold start**: `1.59 s`
- **Match latency**: `p50 = 19.85 ms`, `p95 = 23.99 ms`
- **Peak process-tree RSS**: `593.3 MiB`

### Running Ablation & CV-Parse Benchmarks
```bash
# 1. Generate pooled candidates from your active snapshot for human relevance grading
uv run --locked python -m scripts.annotate_eval --output eval/ground_truth_template.json

# 2. After grading relevance (0/1/2) into eval/ground_truth_v2.json, run full IR ablation
uv run --locked python -m eval.evaluate --ground-truth eval/ground_truth_v2.json

# 3. Evaluate CV parser schema validity, skill F1, and prompt-injection resistance
uv run --locked python -m eval.cv_parse_eval --fixtures eval/cv_fixtures/fixtures.json
```

### Ablation Results Template (Populate After GPU Fine-Tuning Run)

| Method | Overall NDCG@10 | EN NDCG@10 | BN NDCG@10 | MRR | Avg ms |
|---|---:|---:|---:|---:|---:|
| BM25-only | _run eval_ | _run eval_ | _run eval_ | _run eval_ | _run eval_ |
| Semantic-only (MiniLM) | _run eval_ | _run eval_ | _run eval_ | _run eval_ | _run eval_ |
| Hybrid `rules-v2` (MiniLM) | _run eval_ | _run eval_ | _run eval_ | _run eval_ | _run eval_ |
| Hybrid `rules-v2` (Fine-Tuned E5) | _run eval_ | _run eval_ | _run eval_ | _run eval_ | _run eval_ |
| Hybrid `ltr-v2` (Fine-Tuned E5 + LightGBM ONNX) | _run eval_ | _run eval_ | _run eval_ | _run eval_ | _run eval_ |

## 4. Fairness, Privacy & Safety Guardrails

- **No Prestige or PII in Ranking**: Candidate name, email, phone, and university prestige are excluded from `cv_text(cv)` semantic embeddings and LTR features (`backend/encoding.py`, `backend/features.py`).
- **Explicit Uncertainty**: Unknown job requirements (experience, salary, skills) remain `null` in score breakdowns and emit explicit user-facing uncertainties rather than fabricated zeros or free bonuses.
- **Prompt Injection Defense**: Both `providers.py` and `advisor.py` treat CV/job text as untrusted data and enforce strict Pydantic JSON output schemas, validated by `eval/cv_fixtures/fixtures.json`.
- **Privacy-by-Default**: Anonymous users store zero personal data on disk or browser storage. Optional Supabase account sync enforces strict per-user Postgres RLS (`(select auth.uid()) = user_id`) without ever exposing or needing `service_role` in the API.
