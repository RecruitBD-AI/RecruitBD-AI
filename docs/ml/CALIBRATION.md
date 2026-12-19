# Confidence on unfamiliar CVs

**Decision:** keep both experiments offline. The production parser, fallback threshold and weights are unchanged. This evaluation concerns individual lines from the experimental contextual head. Its scores do not measure whole-CV correctness.

## Evaluation design

We froze the [varied contextual model](DOCUMENT_CONTEXT.md) and used zero-based views `[400:800]` from each V3.2 development and test file. The original pilot used `[0:400]`. Each new split contains 400 views of 200 identities. Calibration and test use separate identities and rendering families, but share the original generator's vocabulary and structure.

`challenge.py` supplies 189 evaluation-only views (seed 119). It independently combines three invented profile narratives, three formatting styles and three language treatments, with randomized ordering and wrapping. The treatments cover English, Bangla headings over English prose, and mixed lines. These are **three underlying profiles**, with repeated distractors. They test sensitivity to template changes; they cannot estimate deployment accuracy. Two known private CVs provide additional diagnostics. Neither their text nor labels are used for fitting.

We fitted separate scalar temperatures for section classification and binary entry starts by minimizing negative log likelihood on the development slice. Search: 61 log-spaced values from 0.25 to 8, including 1. For starts we combine heading and body probabilities into a single negative class before scaling. The resulting decision can differ from the three-way role argmax. The fitted temperatures were 0.5 for sections and 1.05946 for starts. Scaling preserves each task's decisions.

The report includes mean negative log likelihood, multiclass Brier score (sum across classes), ten-bin top-label expected calibration error (ECE), and counts at a fixed 95% confidence threshold. A wrong accepted prediction is a mistake that would skip review. The follow-up experiment ranked predictions by the mean probability assigned to the control's choice by the control, line-only head and joint ownership head. This keeps the original decisions and raw acceptance count fixed within each group. It is an offline ranking diagnostic, not a deployable cutoff.

| Group and task | Correct / scored | Raw errors / accepted | Scaled errors / accepted | Peer ranking errors / accepted |
|---|---:|---:|---:|---:|
| Original generator, section | 10,649 / 10,695 | 5 / 10,381 | 13 / 10,578 | 7 / 10,381 |
| Independent templates, section | 2,894 / 5,066 | 335 / 2,685 | 990 / 3,620 | 323 / 2,685 |
| Two private PDFs, section | 112 / 194 | 37 / 109 | 54 / 151 | 39 / 109 |
| Original generator, start | 10,634 / 10,695 | 13 / 10,485 | 13 / 10,442 | 39 / 10,485 |
| Independent templates, start | 4,635 / 5,066 | 304 / 4,543 | 296 / 4,511 | 328 / 4,543 |
| Two private PDFs, start | 170 / 194 | 14 / 165 | 14 / 165 | 14 / 165 |

Section ECE improved from 0.00513 to 0.00214 on the original generator, but worsened from 0.27496 to 0.34680 on the independent templates. The fitted section temperature sharpened already overconfident scores. Peer ranking caught 12 extra section mistakes on the independent templates but missed two more on the PDFs. No method consistently improved review quality.

## Reproduce

Use the [pilot setup](DOCUMENT_CONTEXT.md#reproduce), including the varied and links checkpoints. We used an RTX 3070 Laptop GPU. Single runs with the two private cases took 24.05 s for calibration alone and 22.63 s with peers; peak allocated GPU memory was 1,333 MiB each. Times include extraction and model loading and are unsuitable for comparing inference speed. JSON output includes weight hashes. The primary head SHA-256 was `fb65dadfbb2e0e2f2e8c51ad121d5affccac8aec2642fdd483b6b72aaf8595dd`.

```powershell
$py = 'work/.train-venv/Scripts/python.exe'
$run = 'work/context_v32'
& $py -m ml.train_parser.calibration --data "$run/data" --weights "$run/varied/context.pt" `
  --checkpoint work/xlmr_pilot/checkpoint/best --peers "$run/varied/line.pt" "$run/links/links.pt" `
  --output "$run/calibration/peers.json"
```

Omit `--peers` and its paths for the first experiment. Add `--private $pdf $annotation` once per authorized local case. Reports contain anonymous group names and aggregate metrics. Keep inputs, annotations, reports and local terminal history confidential.

## Independent annotation protocol

No new human ratings were collected in this experiment. For future evaluations, reserve unseen authors and template families before tuning. Obtain permission for local evaluation. Keep reviewer files in ignored, access-controlled storage. Give two reviewers the same ordered, trimmed, nonempty extraction lines, numbered from zero, and a blank template. Withhold model predictions and the other reviewer's answers.

```powershell
.venv/Scripts/python.exe -m ml.train_parser.annotation_qa --template $pdf
.venv/Scripts/python.exe -m ml.train_parser.annotation_qa $reviewerA $reviewerB
```

The template contains a digest of the ordered lines and a line count. Keep both fields unchanged. In `ranges` use `[section, firstIndex, exclusiveEnd]`, including the heading. Supported sections are `contact`, `experience`, `projects`, `education`, `skills`, `references`, `publications` and `awards`. Leave unsupported regions unscored. In `starts` mark the first line of the candidate header and each job, project or degree. Exclude section headings, continuation lines and citations. The comparison checks digest, coverage, overlaps, duplicate starts, section agreement and boundary intersection over union on the common scope. Undefined rates are null. Resolve disagreements against the original document before creating an adjudicated file. Preserve both initial ratings. Reserve separate documents for calibration and final evaluation.
