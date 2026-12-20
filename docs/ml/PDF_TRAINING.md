# Training on rendered CVs

## Question and controls

Does training on the text recovered from actual PDF files improve transfer beyond adding the same synthetic profiles as plain text? We kept the production parser and the [context pilot](DOCUMENT_CONTEXT.md) encoder fixed. The two new models each replace the same first 400 English training slots in the 2,400-view augmented pilot. Bangla and mixed examples remain unchanged. The control is the existing varied contextual head. The source arm uses the logical profile lines. The extracted arm uses the same identities after rendering, column ordering, wrapping and production text extraction.

Each arm trains a new 175,883-parameter bidirectional GRU head over frozen XLM-R embeddings. We reused seed 42, eight epochs, batch 64, AdamW at 0.002, gradient clipping at 1 and the original 400-view development slice for checkpoint selection. Only the original development section macro F1 and start F1 select the epoch. The PDF development split remains unused. Fixed document count does not fix the number of lines or unique identities versus the old control.

## Dataset

`pdf_profiles.py` generates original English profiles. `pdf_render.py` uses ReportLab 4.5.1 to write temporary PDFs. `pdf_dataset.py` calls `backend.extraction.extract_text` with pdfplumber 0.11.11, the 20-page limit and 30,000-character limit. It checks each owner's word order and start count, then aligns the extractor's ordered lines with the physical lines recorded during rendering. It can tolerate spacing changes within a line and rejects mismatched text or line boundaries. Temporary PDFs are deleted. Only synthetic text pairs and a manifest are retained.

| Split | Layout | Profiles | Logical lines | Extracted lines |
|---|---|---:|---:|---:|
| Train | 200 Helvetica single-column and 200 two-column | 400 | 9,047 | 10,710 |
| Development | Single-column | 50 | 1,127 | 1,150 |
| Test | Narrower Times print layout | 50 | 1,229 | 1,384 |

Seed 81, five workers, 9.73 seconds. All 500 outputs matched the physical line text exactly. The paired JSONL SHA-256 before compression was `23cff5ebfa9aef7f27a5ff7e90b918b3998d6ec69e828d35031cca2d20bdb911`. The test split changes section headings, ordering and employment formatting as well as typography. It shares vocabulary and prose templates with training. This benchmark measures a limited family of selectable-text PDFs. Sidebar content begins below a fixed banner. The profiles do not cover Bangla rendering, scans, OCR corruption or arbitrary column layouts.

We repeated the full generation run after strengthening the word inventory check to verify word order separately for every section and owner. All 500 profiles passed again and the uncompressed checksum was unchanged. This verifies the paired records and labels, not byte identity of PDF metadata.

## Reproduction

Use the original [pilot environment](DOCUMENT_CONTEXT.md#reproduce) and its local checkpoints. ReportLab is an optional training dependency. Neither PDFs nor weights are required in the production package.

```powershell
$run = 'work/pdf_v34'
$py = 'work/.train-venv/Scripts/python.exe'
uv run --locked --group pdf-training python -m ml.train_parser.pdf_dataset --output "$run/data" --count 500 --seed 81 --workers 5
& $py -m ml.train_parser.pdf_pilot --data work/context_v32/data --pdf-data "$run/data" `
  --control work/context_v32/varied/context.pt --checkpoint work/xlmr_pilot/checkpoint/best --output "$run/pilot"
```

Append `--private $pdf $annotations` once per authorized diagnostic. Use [digest-bound annotations](CALIBRATION.md#independent-annotation-protocol). Add `--score-only` to reuse the trained heads. Scoring compares all three heads on identical inputs, using the binary start convention from the calibration experiment. Test, challenge and private examples are excluded from training. The two known private cases and existing challenge templates have been inspected before; reserve fresh authors for generalization claims.

## Results

| Model | Original sections / 10,695 | Challenge sections / 5,066 | Print sections / 1,384 | Private sections / 194 | Private starts / 20 | Private false starts |
|---|---:|---:|---:|---:|---:|---:|
| Varied control | 10,649 | 2,894 | 862 | 112 | 16 | 20 |
| New source text | 10,647 | 3,133 | 1,377 | 116 | 18 | 28 |
| Extracted PDFs | 10,668 | 3,158 | 1,377 | 117 | 19 | 33 |

Both source and extracted training recovered 285/286 starts with zero extra starts on the print split. Most of the improvement there was already present with source text. On the challenge, PDF training found 608/945 starts with 72 false starts versus 577/945 with 63 false starts for the control. The two known private cases show a recall/precision tradeoff: the extracted head's 19 correct starts came from 52 predicted starts. The control found 16 from 36. At 95% section confidence the control accepted 37 wrong labels in 109 decisions and the extracted model accepted 42 in 117.

Single runs, RTX 3070 Laptop GPU and PyTorch 2.16.0+cu132. Timing includes embedding and head training/evaluation but excludes the separate comparison pass.

| View | Unique strings | Selected epoch | Seconds | Peak allocated MiB | Head SHA-256 |
|---|---:|---:|---:|---:|---|
| Source | 35,140 | 8 | 36.56 | 1,310 | `948aab95d6175d092e03f4d5eb70a3a9032b3fef2780adab8afe27b7c6fa6575` |
| Extracted | 35,283 | 8 | 28.05 | 1,313 | `783d521b8af61a4ff6da0fd4b94f9597a2cf92d8863ac3443de50d2046ccf6f1` |

## Follow-up: lines that resemble entries

Repeat the pilot command with `--negatives` after the first run. This reuses the first two checkpoints and trains a third head with 8,384 extra lines across the 708 English training views, inserted at section boundaries after PDF extraction. These include dated awards, publication citations and continuations, referee affiliations and skill lists. Only the training mix changes. The experiment follows inspection of errors on the same diagnostics, so the comparison is exploratory.

The model selected epoch 7 (38,612 unique strings, 114.45 s, 1,313 MiB peak allocated, SHA-256 `5b014a924d066d03913581cd5ecc575a0576154acb6176dc7ce9d2546d3f75a0`). On PDF 6 it found 9/10 starts with 9 extras and assigned 56/82 section lines correctly. On PDF 7 it found 10/10 starts with 5 extras and assigned 67/112 section lines correctly. The total was 19/20 with 14 extras, down from 33 extras with extracted training alone. Section accuracy rose to 123/194 overall but declined on PDF 7. At 95% confidence it accepted 41 wrong section labels in 138 decisions.

On the challenge, section assignments improved to 3,725/5,066, but starts fell from 608 to 570 of 945 with the same 72 extras. On the print holdout the model correctly labeled 1,372/1,384 section lines and found 286/286 starts with zero extras. On the original generator it labeled 10,650/10,695 sections correctly and found 2,323/2,346 starts with 40 extras.

**Decision:** retain V3.1. The negative examples warrant a repeat across multiple seeds and independently annotated real CVs. The remaining false starts and high-confidence errors prevent deployment.

## Matched repeats and expanded regression checks

We repeated both extracted and negative-example training with seeds 42, 73 and 101. Only initialization, dropout and batch shuffling vary. PDF seed 81 and augmentation seed 42 stay fixed. Each arm encodes its own fixed lines once and reuses them across seeds. Checkpoint selection stays on the original development set. Seed 42 reproduced both previous checkpoint hashes. This measures sensitivity to training randomness on one dataset; the runs are not independent document samples.

We annotated four more previously supplied PDFs before scoring them. We omitted the duplicate extraction, yielding six distinct texts, 360 labeled lines and 43 starts. We used a single annotation pass, without independent review. Headers and summaries were excluded. For education, the first institution or degree line starts the record; coursework and duration lines continue it. The annotations cover 140 project, 61 experience, 50 education, 47 skill, 33 publication, 22 award and seven reference lines. These are regression checks on familiar CVs. No private examples were used to fit the heads or select epochs.

| Seed | Arm | Correct starts / 43 | False starts | Correct sections / 360 | Selected epoch | Head seconds | SHA-256 prefix |
|---|---|---:|---:|---:|---:|---:|---|
| 42 | PDF | 38 | 44 | 242 | 8 | 11.92 | `783d521b8af6` |
| 42 | PDF + negatives | 37 | 22 | 251 | 7 | 11.24 | `5b014a924d06` |
| 73 | PDF | 37 | 44 | 246 | 8 | 11.19 | `c59e1becfb8d` |
| 73 | PDF + negatives | 34 | 22 | 241 | 8 | 10.75 | `2d67e6379f6c` |
| 101 | PDF | 38 | 45 | 253 | 6 | 11.65 | `c017a29029b9` |
| 101 | PDF + negatives | 34 | 21 | 248 | 7 | 11.97 | `8e9d66f60d44` |

The RTX 3070 Laptop GPU used 1,313 MiB peak allocated memory. Shared embedding time was 27.01 seconds for PDF and 21.15 seconds for PDF + negatives, excluded from the head times above. These timings exclude the separate scoring pass.

Mean metrics below pool line counts within each seed, then average the three seeds. Start F1 is the harmonic mean of precision and recall. The challenge uses the same 189 evaluation-only views as before.

| Evaluation | PDF start F1 | With negatives | PDF section accuracy | With negatives |
|---|---:|---:|---:|---:|
| Six private documents | .6026 | .7021 | .6861 | .6852 |
| Independent challenge templates | .7365 | .7012 | .5942 | .7313 |
| Original synthetic slice | .9743 | .9607 | .9965 | .9968 |
| Print holdout | .9965 | .9983 | .9882 | .9921 |

Private precision rose from .4593 to .6175; recall fell from .8760 to .8140. The paired F1 gain ranged from .0901 to .1175. On the original two cases, false starts fell from 33/33/32 to 14/13/12 in seed order. On the four additional cases they fell from 11/11/13 to 8/9/9, and correct starts fell from 19/19/19 to 18/18/17 out of 23. Publication false starts on the six cases fell from 13/12/12 to 1/1/2. Education remained the largest source of false starts after augmentation (8/9/9). The challenge lost start F1 under all three seeds.

**Decision:** keep the serving model unchanged. More negative examples improve precision on these documents, with a measurable recall cost. The next evaluation needs fresh, consented documents and independent annotations. Include multiple education and employment formats and report both missed and spurious entries.

```powershell
$out = 'work/pdf_v34/repeats'
& $py -m ml.train_parser.pdf_pilot --data work/context_v32/data --pdf-data "$run/data" `
  --checkpoint work/xlmr_pilot/checkpoint/best --output $out --seeds 42 73 101
.venv/Scripts/python.exe -m ml.train_parser.seed_metrics "$out/seed_comparison.json" --output "$out/summary.json"
```

For the expanded pass, repeat the pilot command with `--score-only` and one `--private $pdf $annotations` pair per distinct case, then rerun the summary. The private groups follow argument order. The scoring pass rejects exact duplicate extracted texts and overwrites the previous comparison in the specified output directory.
