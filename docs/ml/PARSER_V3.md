# CV parser V3.0–V3.1

These stages address extraction, section ownership and reconstruction before another encoder experiment. They preserve the public `CV` schema and the active encoder. The [research log](PARSER_RESEARCH.md) records the frozen evaluation and follow-up.

## Extraction and reconstruction

1. Each PDF page is evaluated at horizontal word tolerances of 3, 2, 1.5 and 1 point and a font-relative ratio of 0.18. Scoring considers text coverage, joined words, fragments, uppercase headings and vertical spacing. One segmentation supplies the gutter detector and both columns. Coordinates, glyph size and boldness stay inside the extraction process. The parser receives ordered text, including supported wrapped headings. DOCX and OCR continue through their existing text paths.
2. The section parser recognizes normalized headings, including compact forms without spaces. An inline technology list in an experience or project stays attached to that entry. Research interests, awards, publications, volunteering and leadership establish boundaries but have no dedicated response fields.
3. Candidate contact extraction uses pre-section lines, explicit contact sections and their inline fields. It normalizes Bangla digits and common phone formats and deduplicates phone numbers. Referees may appear in `references`; they must not become candidate contacts. Names, email and phone remain empty when missing from trusted candidate material.
4. Date-only lines attach to preceding employment headings. Dated client projects and industry collaborations map to `freelance` under the current enum, with a relationship label in the description. This mapping does not establish compensation or contract status. Education records accept grade lines carrying years and expected graduation dates. `Education.year` can retain a month and year; the API has no separate expected/completed status or GPA field.
5. Thesis subtitles, numeric results and wrapped descriptions remain with the project. Labeled author and supervisor lines are skipped. An explicit stack takes precedence over taxonomy inference; projects without a stack can still recover known skills from prose. Parallel course/issuer pairs can produce separate certificates.

## Confidence and fallback

`LocalCVParserEngine.parse_with_report(text)` returns `(cv, assessment)`. `assessment.fields` contains heuristic evidence scores, and `assessment.issues` contains reason codes. `parse_with_confidence` still returns the scalar score. The existing coverage weights are capped at 0.45 for one contradiction and 0.25 for multiple contradictions. Checks include joined words, missing dates, dropped sections or stacks, suspicious titles, contact mismatches and saturation of the skills limit. A score of 1.0 does not certify correctness. Probability calibration requires independent labels.

Local mode uses no network providers. Hybrid text parsing uses the configured threshold and provider. A single isolated section issue can trigger a request containing only that section. The repair is restricted to the requested field or entry type and must clear the flagged issue. Unresolved or multi-section cases can use broader fallback. Recognized reference blocks are withheld from broad hybrid text retries and candidate contact values are retained locally in that case. Provider errors preserve local output. Direct hosted parsing and image/vision fallback have different privacy boundaries; they can receive the whole document.

## Evaluation

Run from the repository root:

```powershell
uv run --no-sync python -m pytest tests -q
uv run --no-sync python -m eval.cv_parse_eval --provider local --output work/cv_v3_eval.json
```

The seven public fixtures include three with annotated projects. The local MiniLM run scored 1.0 on exact project count, mean project title F1, project technology precision and recall, and required description substrings. Mean skill F1 was 0.9156. The fixture mix changed since the encoder pilot. Only one fixture includes the complete field annotations and a confidence threshold expectation.

Private cases belong under `work/private_cv_eval/`, which is ignored by Git. Use a JSON array, an anonymous case name, and a `pdf_path` relative to the JSON file. Private PDF evaluation rejects remote and hybrid providers. Use the field annotations in `eval/cv_fixtures/fixtures.json` as a guide.

```powershell
uv run --no-sync python -m eval.cv_parse_eval --provider local `
  --fixtures work/private_cv_eval/cases.json --output work/private_cv_eval/scores.json
```

The `expected_fields` object supports contact, employment, projects, education, certificates and confidence threshold checks. Entries are paired one-to-one by normalized title, with company and date tie breakers. The older aggregate scores still use `expected_skills`, `expected_projects`, `expected_jobs` and education counts. Populate those keys for complete comparisons. Keep case names and forbidden-skill annotations free of personal details because the report includes those values.

Next evaluation needs fresh CVs separated by author and template. Measure field accuracy, false acceptance and false rejection by language before fitting thresholds or starting context-aware encoder training.
