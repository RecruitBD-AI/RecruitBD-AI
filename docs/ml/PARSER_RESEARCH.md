# CV parser experiments · 19 December 2026

**Decision:** keep the bundled project classifier and MiniLM v2 as the optional encoder. XLM-R Base classified more unfamiliar lines correctly but added a false project to one CV. All three encoders produced the same entry counts on the supplied PDFs. The experimental weights remain under `work/xlmr_pilot/`; the active bundle was unchanged.

Earlier MiniLM v1/v2 runs and the original RenderCV failure are recorded in [Training Guide §1.4](TRAINING.md#14-results). The project classifier and parser changes are in `1aae61c`.

## 1. What failed and what changed

The original three-project résumé produced nine projects. A short wrapped sentence could start a new entry, and an incorrect column split moved parts of descriptions below Languages. A later four-project version exposed separate issues: two repository links separated by a pipe became a title, and comma-separated prose became skills. The optional encoder also added address fragments as skills. Improving line classification alone could not recover text placed in the wrong reading order.

The extractor checks for a clear gutter, including on sparse final pages. The section decoder handles explicit project blocks, education and dates. It skips standalone links because the schema has no project URL field. Skill spans in prose require taxonomy support. The optional encoder can recover unheaded entries before the first recognized section; the project decoder controls explicitly headed projects in both modes.

## 2. Contextual project classifier

`backend/project_roles.py` computes 18 features per line, including punctuation, bullet and link markers, casing, lengths, script and common prose cues. A window of previous, current and next lines gives 54 inputs. The network has two ReLU layers (64 and 32 units) and five outputs: title, body, stack, stack continuation and link. Structural checks also apply during reconstruction. This model sees line features, not PDF coordinates or token embeddings.

Training used CUDA, AdamW at 0.004, batches of 1,024, 18 epochs and seed 42. Evaluation used seed 73 and different names, descriptions and tools. The two splits share layout templates. The export checks CPU ONNX scores against PyTorch with absolute tolerance `1e-5`.

| Run | Training sections / lines | Evaluation sections / lines | Correct lines | Errors |
|---|---:|---:|---:|---|
| Initial | 8,000 / 121,743 | 800 / 12,394 | 99.96% | 5 stack continuations called titles |
| Bundled | 15,000 / 219,876 | 800 / 12,428 | 99.94% | 4 body lines and 3 stack continuations called titles |

The initial model missed standalone bulleted titles, short Bangla titles and wrapped unlabelled stacks in manual checks. The second generator added those formats, more short prose and additional names. The generated evaluation sets changed too, so the two percentages do not establish a ranking. Explicit stack markers and section boundaries still matter.

### Local PDF checks

The five supplied PDFs were used for debugging and verification only. Two had identical extracted text. They are neither an independent test set nor five distinct layouts. No document content went into training, the public fixtures or this report. The original three-project résumé was also checked separately after the parser changes.

| Sample in upload order | Projects before → after | Jobs and internships | Education |
|---|---:|---:|---:|
| 1. Inline projects, photograph | 3 → 4 | 0 | 2 |
| 2. Same text, alternate PDF | 3 → 4 | 0 | 2 |
| 3. Two-page work history | 0 → 0 | 5 | 1 |
| 4. Uppercase titles and research section | 5 → 3 | 0 | 3 |
| 5. Repository links, wrapped bullets | 5 → 4 | 0 | 1 |

Checks under both local modes covered title prefixes, nonempty descriptions and technology lists, selected false skill fragments, and presence of degree, institution and year. Matching counts do not certify every field. Regression tests use invented examples. The six public fixtures include two annotated project cases: exact counts passed on all six, and title F1, per-project technology precision/recall and the required description substring checks scored 1.0 on the two positive cases with the active bundle. This is a small regression suite.

## 3. Full-parameter encoder experiment

We fine-tuned pretrained encoders end to end, including embeddings and all transformer layers, with the existing 13-class line head and 21-label BIO head. No layers were frozen. XLM-R Base had 278,069,794 parameters including the heads. This pilot used the existing single-line encoder design. Neighboring lines enter only through the separate project classifier.

The matched MiniLM control and XLM-R each trained for **one epoch**, seed 42, batch size 24, maximum 96 tokens, BF16 autocast, fused AdamW (learning rate `3e-5`, weight decay 0.01), dropout 0.1 and gradient norm limit 1. Loss was line cross-entropy plus 1.5 times token cross-entropy. Both used the same 1,200 generated documents. The active MiniLM v2 trained separately on 5,000 documents.

| Split | CVs | Lines | English / Bangla / Banglish |
|---|---:|---:|---:|
| Training | 971 | 18,191 | 529 / 251 / 191 |
| Validation | 122 | 2,125 | 64 / 36 / 22 |
| Test | 107 | 2,135 | 61 / 24 / 22 |

The split hashes document IDs. **1,235 of 2,135 test lines (57.8%)** also occurred verbatim in training. Both models scored 1.0000 on validation line macro-F1 and non-`O` token micro-F1. The token metric measures BIO tags, not exact entity spans. The synthetic test scores below were measured before quantization.

| Encoder | Train loss | Test line macro-F1 | Test token micro-F1 | Training call including evaluation | Peak allocated CUDA memory |
|---|---:|---:|---:|---:|---:|
| MiniLM control | 0.7485 | 1.0000 | 0.9999 | 67.6 s | 1,898 MiB |
| XLM-R Base | 0.4015 | 1.0000 | 1.0000 | 116.3 s | 4,525 MiB |

### INT8 CPU inference

`ml/train_parser/compare_encoders.py` tests 30 manually labelled lines before reconstruction, six per class. None exactly matched a pilot training line. `OTHER` represents repository and demo metadata. These probes focus on known failure modes and cover five of thirteen classes. The same script runs the six fixtures and parses each supplied PDF twice using two ONNX intra-op threads. Median times cover the ten warm `parse_with_confidence` calls, excluding PDF extraction and model loading. The control was timed in a separate invocation. All bundles used the same decoder.

| Bundle | Project titles | Body | Links | Skills | Job titles | Correct | Fixture counts passed | Median per CV | ONNX weights |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Active MiniLM v2 | 3 | 3 | 1 | 5 | 6 | 18/30 | 6/6 | 1,882 ms | 112.70 MiB |
| MiniLM control | 3 | 5 | 3 | 4 | 6 | 21/30 | 6/6 | 1,760 ms | 112.70 MiB |
| XLM-R Base | 4 | 6 | 4 | 4 | 6 | 24/30 | 5/6 | 4,787 ms | 265.42 MiB |

All three achieved mean fixture skill F1 of 0.9015. Fixture counts require the job, project and education checks to pass together; the original education fixtures specify a minimum. On `banglish_rmg_merchandiser`, XLM-R labelled the candidate name and professional title `PROJECT_HEADER`. Unheaded recovery added a spurious project. MiniLM labelled it `EXP_HEADER`, also incorrect, but the explicit employment section prevented duplication. All three matched the PDF counts in §2. A three-line advantage over the matched control is insufficient to justify changing the default.

### Padding sensitivity

The serving tokenizer currently pads to 96 tokens with ID 0. The benchmark's `--dynamic-padding` option pads to the longest sequence per batch and uses tokenizer `<pad>` ID 1. This changes **two variables**. It cannot attribute the effect to length alone. Preliminary standalone checks scored 19/30 for active MiniLM and 23/30 for XLM-R. The repeated PDF benchmark gave:

| Bundle | Correct lines | Fixture counts passed | Median per CV |
|---|---:|---:|---:|
| Active MiniLM v2 | 19/30 | 6/6 | 528 ms |
| MiniLM control | 20/30 | 6/6 | 535 ms |
| XLM-R Base | 23/30 | 5/6 | 1,774 ms |

PDF counts and fixture skill F1 stayed the same. Some raw predictions changed. The serving tokenizer remains unchanged. Next, isolate pad ID from sequence length, check batch-order sensitivity, label candidate headers as hard negatives and evaluate on consented CVs split by template and author. Track false projects, exact entities, technology attribution, description coverage and latency across repeated seeds.

## 4. Reproduction

Windows host: RTX 3070 Laptop GPU (8 GiB), Ryzen 7 5800H. Training: Python 3.13.14, PyTorch 2.16.0+cu132, Transformers 5.27.1, tokenizers 0.23.3, NumPy 2.5.5, scikit-learn 1.10.0, ONNX 1.23.2 and ONNX Runtime 1.32.0. See [environment setup](TRAINING.md#11-local-gpu-training-windows-or-linux). The cached Hugging Face revisions were `FacebookAI/xlm-roberta-base@e73636d4f797dec63c3081bb6ed5c7b0bb3f2089` and `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2@e8f8c211226b894fcb81acc59f3b34ba3efd5f42`. For exact source selection, pass the corresponding local snapshot directory to `--base-model`. Seeds do not guarantee identical GPU results across environments.

Run from the repository root in PowerShell. Use a new output directory for each run. The project classifier command replaces the tracked ONNX file; run it in a clean checkout when intentionally regenerating that artifact.

```powershell
$py = 'work/.train-venv/Scripts/python.exe'
& $py -m ml.train_parser.train_project_roles
```

```powershell
$py = 'work/.train-venv/Scripts/python.exe'
$run = 'work/xlmr_reproduction'
& $py -m ml.train_parser.generate_dataset --count 1200 --seed 42 --output-dir "$run/data"
& $py -m ml.train_parser.train_parser --base-model FacebookAI/xlm-roberta-base `
  --data-dir "$run/data" --output-dir "$run/checkpoint" --epochs 1 --batch-size 24 --lr 3e-5 --max-length 96 --seed 42
& $py -m ml.train_parser.train_parser --base-model sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2 `
  --data-dir "$run/data" --output-dir "$run/minilm_control" --epochs 1 --batch-size 24 --lr 3e-5 --max-length 96 --seed 42
& $py -m ml.train_parser.export_parser_onnx --checkpoint "$run/checkpoint/best" --output "$run/int8"
& $py -m ml.train_parser.export_parser_onnx --checkpoint "$run/minilm_control/best" --output "$run/control_int8"
$bundles = @('backend/models/parser', "$run/control_int8", "$run/int8")
uv run --no-sync python -m ml.train_parser.compare_encoders @bundles --repeats 2
uv run --no-sync python -m ml.train_parser.compare_encoders @bundles --repeats 2 --dynamic-padding
```

Append `--pdf <path>` once per authorized PDF to each comparison command. Without PDFs the timing and document counts use the public fixtures. The active bundle must already exist; omit its argument if unavailable. The benchmark emits aggregate scores and count triples in input order, without CV text. Local checkpoints, PDF inputs and optional encoder bundles are excluded from this report.

### Artifact fingerprints (SHA-256 of ONNX files)

| File | SHA-256 |
|---|---|
| `backend/project_roles.onnx` | `955d32f0246defe1ce11c24e846aa272e33068527881fded12b6bed09061603c` |
| `backend/models/parser/parser_quantized.onnx` | `83da5fb68585888a4747e97951f3101aee7e147f381023f5b1efb285b80775f9` |
| `work/xlmr_pilot/control_int8/parser_quantized.onnx` | `6ed57b011e7f97fe2253fd1b3fa3dcdc8e031b507ddebe336ac11b69f368258f` |
| `work/xlmr_pilot/int8/parser_quantized.onnx` | `4b8a26645c798d2d615d65257e875229413c2503da4b9addc512767cebe1a71b` |

## 5. Unseen two-page CV: frozen evaluation

After `0695bcc`, a new English CV combining academic research, industry work and references was supplied for evaluation. It was outside the original five PDFs, training sets and probes. No model, rule, tokenizer or production extraction setting changed for this test. The source and personal details remain private. Keep this result separate from the earlier development checks.

Before parsing, we counted entries by section: three professional entries (two industry/client engagements and one research job), four projects including one thesis, three education records and two certificates. These are section labels, not a claim that every engagement constitutes employment.

`extract_text` followed by `parse_with_confidence` gave the same results below for `local-rules`, active MiniLM v2, matched MiniLM and XLM-R Base:

| Check | Observed |
|---|---|
| Candidate contact | Correct name. A referee's email replaced the candidate email. The phone list mixed the candidate's number with two reference numbers. |
| Professional entries | 0/3 recovered as non-project entries |
| Projects | Four returned, but only 2/4 expected identifiers appeared in titles after whitespace and case normalization. The thesis split into multiple entries, including a sentence fragment. |
| Project technology | All four returned entries had empty technology lists. |
| Education | Three records, all missing the year; two institution fields contained a study stream. |
| Certificates | 0/2 recovered |
| Global skills | Reached the 100-item cap, including prose fragments and project names. |
| Confidence | 0.90 for every configuration despite these failures |

**Diagnostic after scoring:** `pdfplumber` with the default horizontal tolerance (3 points) yielded 324 whitespace-separated tokens using `_group_words_into_lines`. At 1.5 and 1 point it yielded 1,076. Three previously joined multi-word headings became readable. Replaying these lines through the section parser still selected a reference email and yielded only two projects. This diagnostic bypassed column detection and did not change serving defaults.

**Interpretation:** identical counts concealed content errors. The contact parser prioritizes explicit inline fields anywhere in the document, including references. The professional heading is outside the current aliases, and a `Technologies:` line can switch the active section from projects to skills. Evaluate contact ownership, project identifiers, stack attribution, dates and section coverage alongside counts. Treat this document as a known failure case in future tuning and use a fresh holdout for subsequent generalization claims.

## 6. V3.0–V3.1 reconstruction follow-up

We kept the four configurations from §5 fixed, changed extraction, segmentation and validation, then rechecked all six supplied PDFs locally. This is a regression check on known examples. The previously unseen document now guides development. No new training or production encoder switch occurred.

| Check on the sixth PDF | Frozen result | After reconstruction changes |
|---|---|---|
| Candidate contact | Referee email, three phone numbers | Candidate email and one candidate number |
| Professional entries | 0/3 | 3/3 with correct start and end months or present status |
| Expected project identifiers | 2/4 | 4/4 |
| Nonempty project stacks | 0/4 | 4/4, containing 4, 7, 6 and 8 technologies in source order by project |
| Education dates | 0/3 | 3/3, with institutions in the corresponding fields |
| Certificates | 0/2 | 2/2 |
| Global skills | 100, at the cap | 54–56 depending on the encoder |

All 24 combinations passed the checks for project identifiers, presence of descriptions and technology lists, job counts and date presence, education field presence, header email occurrence and phone count. The sixth PDF also had specific checks for contact values, dates, institution keywords, stack sizes, certificate issuers and spoken languages. These checks do not establish complete field accuracy, and the first two PDFs have duplicate text.

One production extraction subprocess run on the sixth PDF took 0.65 s, followed by 1.06 s for local MiniLM parsing. This single observation is not a latency benchmark. The [implementation notes](PARSER_V3.md) describe the public regression fixtures, privacy controls and remaining uncertainties.

## 7. Seventh PDF: frozen V3.1 evaluation

We evaluated a fresh English CV locally against the unchanged V3.1 working tree from §6. Extraction produced 1,493 whitespace-separated tokens. The source contains six projects, two professional roles and two degrees. No private material was added to fixtures or training data.

| Configuration | Skills returned | Confidence | Flagged issues |
|---|---:|---:|---|
| Local rules | 100 | 0.45 | Skill limit reached |
| Active MiniLM v2 | 91 | 1.00 | None |
| Matched MiniLM | 91 | 1.00 | None |
| XLM-R Base | 90 | 1.00 | None |

All four recovered the name, email and international phone number. The rules missed the city; the encoders included it with a stray symbol. All six project identifiers and one description fragment per project matched after case and whitespace normalization. Every title retained link labels. Five projects passed a representative technology check; the sixth lost its single unlabeled technology.

All four merged the internship into the first role's description. The surviving role lacked an employer and lost the start month. The second degree split across two records, with a month abbreviation in the institution field and the actual institution in a third record. The date pattern requires whitespace immediately after the month and misses abbreviations ending in periods.

The skills section captured 53 lines, of which only the first nine belonged there. A publication heading with an inline legend and subsequent awards and leadership headings went unrecognized. Citation fragments appeared in all four skill lists. Only the rules reached the cap. The other three configurations would bypass hybrid review at the default 0.55 threshold: one dated role satisfies the employment check, two populated education dates mask the extra record, and the stack check counts explicit labels.

Prioritize date punctuation, section boundaries, inline link removal and per-entry validation before another encoder comparison. Preserve this result as the pre-change baseline and use a fresh holdout after tuning.

## 8. Document context and training diversity

We generated 50,000 synthetic views of 25,000 profiles and compared four heads on frozen XLM-R representations. Varying field order and prose during training increased the contextual model's entry-start F1 from 0.7698 to 0.9878 on the same synthetic test split. On a separate diagnostic using the known seventh PDF, correctly assigned lines increased from 26 to 69 of 112, with eight false entry starts remaining. Keep V3.1 in production. The [experiment record](DOCUMENT_CONTEXT.md) includes reproduction steps, limitations and the decision criteria for future runs.

## 9. Layout features

Adding typography and column transitions improved synthetic heading F1 but reduced exact labeling of synthetic documents from 84.5% to 82.5%. Across two known PDFs, the model detected 18/20 entry starts versus 16/20 for text alone. Both produced 20 extra starts. Section assignments declined from 112/194 to 106/194 correct lines. Neither PDF exercised the column feature. Keep the experimental weights local; see the [controlled comparison and masked evaluation](DOCUMENT_CONTEXT.md#layout-experiment-after-6a3373f).

## 10. Entry ownership

The [entry ownership pilot](DOCUMENT_CONTEXT.md#entry-ownership-pilot) trained a pointer to each continuation's source entry. Synthetic ownership accuracy reached 95.97%. Across the same two private diagnostics the pointer recovered 58/90 continuation links versus 63/90 for the text control with nearest-start attachment. Retain the control and keep the experimental model out of serving.

## 11. Confidence under distribution shift

The frozen contextual head labeled 10,649/10,695 section lines correctly on new views from the original generator, versus 2,894/5,066 on separately written templates. Fitting a temperature on the original generator increased high-confidence section errors on two known private documents from 37 to 54. At equal review volume, ranking by agreement with two other heads left 39 errors. Keep the current production scoring and collect independent human annotations before selecting a threshold. See [calibration results and annotation protocol](CALIBRATION.md).

## 12. Rendered PDF training and misleading entry cues

The [PDF pilot](PDF_TRAINING.md) verified 500 synthetic PDF round trips. PDF-trained context recovered 19/20 entry starts on two known private cases with 33 extras. Adding dated citations, awards and other non-entry lines retained 19/20 and reduced extras to 14, but challenge start recall declined. No experimental weights were promoted.

## 13. Matched training seeds

Across [three matched repeats and six known CVs](PDF_TRAINING.md#matched-repeats-and-expanded-regression-checks), extra negative examples raised mean entry-start F1 from .6026 to .7021. Precision improved, recall declined, and the independent synthetic challenge lost start F1 on every seed. Most of the gain came from the original two private cases. Keep V3.1 active pending independent real-document validation.
