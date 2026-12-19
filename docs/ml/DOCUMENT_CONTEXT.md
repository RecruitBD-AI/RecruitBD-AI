# Document context experiments: V3.2 dataset and V3.3 pilot

**Decision:** retain V3.1. These heads predict a section and a line role. They cannot produce a complete CV, and transfer to real documents is still weak. No private CVs entered training. The local V3.1 snapshot `work/context_v32/v31_baseline.zip` contains backend and evaluation sources, taxonomy, public fixtures and the bundled project classifier (archive SHA-256 `3862763843f542ecc17db15c43724eaaf8fc376d510f106f1da4b5af15d18e1c`). The optional encoder is separate; see the [research log](PARSER_RESEARCH.md) for its fingerprint and frozen PDF checks.

## Data

`documents.py` version 3.2.0, seed 42, generates each profile before rendering it twice. The 50,000 views contain 1,336,344 lines. We validated every canonical target against `CV`, verified the uncompressed hashes in `manifest.json` and checked that identity sets were disjoint. Shared vocabulary includes names, institutions, employers, degree names and prose templates. A synthetic identity includes a unique suffix. These are correlated views of 25,000 profiles.

| Split | Profiles | Views | Rendering families | SHA-256 of raw JSONL |
|---|---:|---:|---|---|
| Train | 20,000 | 40,000 | stacked, compact, sidebar, timeline | `56052964a59848934923a71c3fe50c2a166a6e0a090c39b667ca33fdbe2e5372` |
| Development | 2,500 | 5,000 | ledger | `fc72b9701c2a6aefb2572390113d074e273bc7d2a960d2bdb04d09dd2951bf52` |
| Test | 2,500 | 5,000 | reverse, rail | `6a39941399e944fa5d3f5a816c0c2983533572033a46c7dee52ef692ad6faf9f` |

Each line has a section, role, owner, synthetic column and bold flag. Half-open Unicode character spans refer to canonical fields through paths such as `experience/1/tech/0`. Owners link lines to entries. Surface dates, spacing and digits may differ from canonical values. Publications and awards are distractors outside the CV schema. Language labels describe rendering choices; Bangla and mixed views still contain English terms. Industry and tool combinations are synthetic and can be implausible. Layout is simulated in reading order; this experiment did not render PDFs or measure OCR.

## Controlled experiments

Both runs used the first 2,400 train, 400 development and 400 test views (1,200/200/200 identities). All heads used the same frozen XLM-R checkpoint from the earlier line-classification pilot (`weights.pt` SHA-256 `88216d5a8cc11bd4d56dfe60a6ffb109446f15a86469e58c19f9906af99eff50`). We cached mean-pooled embeddings of unique strings in evaluation mode with dynamic padding, 96-token truncation and CUDA autocast. Only training labels enter optimization. Neither head sees layout metadata, owners or entity paths.

The line baseline uses a feed-forward network (159,083 parameters); the contextual head uses a bidirectional GRU with 64 units per direction (175,883 parameters). Both project to 128 dimensions with dropout 0.15. AdamW, learning rate 0.002, batch 64, gradient norm limit 1, eight epochs, seed 42; loss sums section and role cross-entropies excluding padding. Model selection maximizes development section macro F1 plus start F1. The start label includes the candidate header and the first line of each job, project and degree.

After seeing the first run's weaknesses, we varied one view per training identity. `variation.py` shuffles entry field lines, varies stack placement and generates longer descriptions, citations and awards with random wraps. These training-only views discard entity spans and are unsuitable for token supervision. The intervention changes several factors together and adds English prose. Development and test documents stayed fixed. The second run reuses an inspected test split, so it measures regression progress; reserve fresh templates and authors for confirmation.

| Training | Head | Best epoch | Section macro F1 | Start F1 | Heading F1 | All line labels correct per document |
|---|---|---:|---:|---:|---:|---:|
| Original | Line | 5 | .8260 | .7413 | .9605 | 0.75% |
| Original | Context | 5 | .9967 | .7698 | .9861 | 48.00% |
| Varied | Line | 7 | .8168 | .7285 | .9656 | 0.50% |
| Varied | Context | 7 | .9969 | .9878 | .9875 | 84.50% |

Contextual start F1 on the reversed field family rose from .5488 to .9757. On the rail family it stayed at 1.0. Varied contextual start F1 was .9838 English, .9914 Bangla and .9874 mixed. Exact document scores cover only these two labeling tasks.

NVIDIA GeForce RTX 3070 Laptop GPU, PyTorch 2.16.0+cu132. Original: 21,434 unique lines, 23.10 s embedding, 4.30/8.55 s line/context head training and evaluation, 36.23 s total, 1,291 MiB peak allocated. Varied: 37,730 lines, 24.41 s embedding, 3.13/10.47 s heads, 38.27 s total, 1,310 MiB peak allocated. Single runs; timings include initialization and evaluation.

## Transfer diagnostic

We locally annotated six regions of the known seventh PDF, including headings, excluding the contact block, summary and community section. The models processed all 134 lines. We scored 112 lines and ten entry starts (two degrees, six projects, two jobs). The original probe informed augmentation. This sample cannot support an independent generalization claim.

| Training | Head | Correct sections | True starts | Extra starts |
|---|---|---:|---:|---:|
| Original | Line | 33/112 | 5/10 | 46 |
| Original | Context | 26/112 | 5/10 | 24 |
| Varied | Line | 32/112 | 9/10 | 14 |
| Varied | Context | 69/112 | 10/10 | 8 |

The varied contextual model correctly assigned 41/42 project, 16/18 employment, 5/7 education, 5/10 skills, 2/22 publication and 0/13 award lines. Start precision was only 10/18. Synthetic regularities still dominate. Before promotion, collect consented, independently annotated validation documents, expand realistic negative examples and open-set sections, test relationship and span recovery, and compare end-to-end field accuracy, contact isolation, calibration and CPU latency against V3.1.

## Reproduce

Use the prior training environment and cached XLM-R configuration. Keep all generated data and weights under ignored `work/`.

```powershell
$py = 'work/.train-venv/Scripts/python.exe'
$base = 'work/xlmr_pilot/checkpoint/best'
$run = 'work/context_v32'
.venv/Scripts/python.exe -m ml.train_parser.documents --output "$run/data" --count 50000 --seed 42
& $py -m ml.train_parser.context_pilot --data "$run/data" --checkpoint $base --output "$run/pilot"
& $py -m ml.train_parser.context_pilot --data "$run/data" --checkpoint $base --output "$run/varied" --augment
```

For a private probe, use a local annotation file with `line_count`, zero-based `[section, start, endExclusive]` triples in `ranges`, and zero-based entry indices in `starts`. Count nonempty stripped lines after extraction. Verify alignment manually if extraction changes. The command prints aggregate scores only.

```powershell
& $py -m ml.train_parser.probe_context --python .venv/Scripts/python.exe --pdf $privatePdf `
  --annotations "$run/case07.json" --checkpoint $base "$run/pilot" "$run/varied"
```

## Layout experiment after `6a3373f`

**Question:** do font size, boldness and column changes help the contextual head transfer to PDFs? We repeated the varied training run with the same split, seed, embedding checkpoint, optimizer and selection criterion. The control reproduced the previous contextual scores. The experimental head adds a bias-free linear projection of three features to each projected line before the GRU (384 additional weights). The masked evaluation disables this projection at inference on the same trained weights.

The three features are majority-bold text, four times the relative font-size difference from the document median clipped to ±1, and a change in column from the previous line. Training and synthetic evaluation simulate typography based on the line role, with random perturbation and 15% plain documents. The augmented training views lack column annotations. The synthetic scores can therefore benefit from correlations built into the generator. For private evaluation, `layout.py` uses PDF glyphs and checks the ordered line digest against production extraction before combining features and embeddings. If a wrapped heading changes the alignment, the probe stops. The probe prints aggregate counts only.

| Model | Section macro F1 | Start F1 | Heading F1 | All line labels correct per synthetic document |
|---|---:|---:|---:|---:|
| Text control | .9969 | .9878 | .9875 | 84.5% |
| Layout | .9978 | .9801 | .9959 | 82.5% |
| Layout, features masked | .9956 | .9576 | .9881 | 67.5% |

| Private diagnostic | Correct section lines | Correct starts | False starts |
|---|---:|---:|---:|
| PDF 6, text | 43/82 | 6/10 | 12 |
| PDF 6, layout | 40/82 | 8/10 | 13 |
| PDF 6, masked | 38/82 | 6/10 | 13 |
| PDF 7, text | 69/112 | 10/10 | 8 |
| PDF 7, layout | 66/112 | 10/10 | 7 |
| PDF 7, masked | 65/112 | 9/10 | 9 |

PDF 6 covers education, professional experience, projects, skills, awards, publications and references. PDF 7 uses the earlier regions. Neither had a detected column transition. Across these known examples layout recovered two additional starts, with unchanged false starts and six fewer correct section lines. No evidence here establishes multi-column transfer. Keep the text control for future comparisons and retain V3.1 in production. The next useful test is whether realistic negative examples and a learned link from each body line to an entry reduce false starts without losing recall. Include real multi-column documents in a fresh evaluation.

RTX 3070 Laptop GPU, PyTorch 2.16.0+cu132, 37,730 unique strings. Control selected epoch 7, layout epoch 6. Embedding 25.22 s; control 11.03 s; layout 9.98 s before masking; total 46.95 s; peak allocated 1,310 MiB. Single seed. Reproduce with the environment and variables above, using a separate output directory:

```powershell
& $py -m ml.train_parser.context_pilot --data "$run/data" --checkpoint $base --output "$run/layout" --augment --layout
& $py -m ml.train_parser.probe_context --python .venv/Scripts/python.exe --pdf $privatePdf `
  --annotations $privateAnnotations --checkpoint $base "$run/layout"
```

## Entry ownership pilot

We preserved owner IDs through training augmentation. For jobs, projects and education, a start line links to itself and a continuation links to its entry's first line. Other sections and headings use a separate outside class. These labels are training targets only. The model sees text embeddings, without owner IDs, section labels or layout inputs.

`--links` compares the varied contextual control and a joint model using the same data, optimizer and checkpoint criterion as above. The new head compares 64-dimensional queries and keys from the bidirectional GRU, scales their dot product by 1/8, adds a learned distance bias capped at 32 lines and subtracts 0.25 per line of distance. The pointer can select only the current or an earlier line, or the outside class. The encoder still sees future context. Pointer cross-entropy has the same weight as each existing loss. Self-links give a second estimate of entry boundaries, excluding the candidate header. Exact document accuracy continues to cover only sections and roles. Pointer scoring is quadratic in line count.

For the private diagnostic we assume contiguous entries from each annotated start to the next start or the end of its annotated region. This approximates ownership and does not validate individual entity spans. The baseline attaches each continuation to the most recent predicted start, resetting at predicted headings. Scoring counts only gold continuations for ownership, and all annotated lines for false starts.

```powershell
& $py -m ml.train_parser.context_pilot --data "$run/data" --checkpoint $base --output "$run/links" --augment --links
& $py -m ml.train_parser.probe_context --python .venv/Scripts/python.exe --pdf $privatePdf `
  --annotations $privateAnnotations --checkpoint $base "$run/links"
```

The same RTX 3070 Laptop GPU and PyTorch environment processed 37,730 unique lines. Embedding took 51.49 s; the control selected epoch 7 in 12.62 s and the joint model selected epoch 5 in 12.20 s. Total 77.01 s, peak 1,310 MiB allocated. The control reproduced the varied results. Joint synthetic scores: .9952 section macro F1, .9797 role start F1, .9861 heading F1, .7625 exact document, .9597 continuation ownership accuracy and .9813 self-link start F1.

| Diagnostic | Correct section lines | Correct starts | False starts | Correct continuation links |
|---|---:|---:|---:|---:|
| PDF 6, control + nearest start | 43/82 | 6/10 | 12 | 13/36 |
| PDF 6, joint roles + nearest start | 47/82 | 7/10 | 15 | 17/36 |
| PDF 6, joint pointers | 47/82 | 5/10 | 10 | 15/36 |
| PDF 7, control + nearest start | 69/112 | 10/10 | 8 | 50/54 |
| PDF 7, joint roles + nearest start | 68/112 | 10/10 | 11 | 47/54 |
| PDF 7, joint pointers | 68/112 | 9/10 | 8 | 43/54 |

**Decision:** keep the control. Direct pointers lost five correct continuations relative to the control and two true starts. The joint role predictions with nearest-start attachment gained one correct continuation but added six false starts. Two known documents are insufficient to select a deployment threshold. Future comparisons should measure long entries and non-entry prose separately on new, independently annotated documents.
