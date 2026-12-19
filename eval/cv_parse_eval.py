"""Evaluate CV parser schema validity, skill/education F1, and prompt-injection resistance."""

from __future__ import annotations

import argparse
import asyncio
import json
from pathlib import Path
import statistics
import time

from backend.config import Settings
from backend.extraction import extract_text
from backend.limits import run_blocking
from backend.normalization import skill_set
from backend.providers import ProviderError, make_parser
from backend.schemas import CV
from eval.cv_field_metrics import score_fields


def set_f1(predicted: set[str], expected: set[str]) -> tuple[float, float, float]:
    if not predicted and not expected:
        return 1.0, 1.0, 1.0
    if not predicted or not expected:
        return 0.0, 0.0, 0.0
    hits = len(predicted & expected)
    precision = hits / len(predicted)
    recall = hits / len(expected)
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0.0
    return round(precision, 4), round(recall, 4), round(f1, 4)


def score_parsed_cv(predicted: CV, fixture: dict, confidence: float | None = None) -> dict:
    expected_skills = skill_set(fixture.get("expected_skills", []))
    predicted_skills = skill_set(predicted.skills)
    for entry in predicted.experience:
        predicted_skills |= skill_set(entry.tech)
    precision, recall, f1 = set_f1(predicted_skills, expected_skills)
    forbidden = skill_set(fixture.get("forbidden_skills", []))
    hallucinated = sorted(predicted_skills & forbidden)
    min_exp = int(fixture.get("min_experience_count", 0))
    min_edu = int(fixture.get("min_education_count", 0))
    projects = [e for e in predicted.experience if e.type == "project"]
    expected = fixture.get("expected_projects", [])
    titles = [e.title.casefold() for e in projects]
    expected_titles = [e["title"].casefold() for e in expected]
    _, _, title_f1 = set_f1(set(titles), set(expected_titles))
    actual_tech = {(e.title.casefold(), t) for e in projects for t in skill_set(e.tech)}
    expected_tech = {(e["title"].casefold(), t) for e in expected for t in skill_set(e["tech"])}
    tech_precision, tech_recall, _ = set_f1(actual_tech, expected_tech)
    descriptions_ok = all(
        any(p.title.casefold() == e["title"].casefold() and e["description"] in p.description for p in projects)
        for e in expected
    )
    jobs = len(predicted.experience) - len(projects)
    result = {
        "name": fixture["name"],
        "language": fixture.get("language", "en"),
        "schema_valid": True,
        "skill_precision": precision,
        "skill_recall": recall,
        "skill_f1": f1,
        "hallucinated_skills": hallucinated,
        "hallucination_free": len(hallucinated) == 0,
        "experience_count_ok": jobs == fixture["expected_jobs"] if "expected_jobs" in fixture else jobs >= min_exp,
        "education_count_ok": len(predicted.education) == fixture["expected_education"]
        if "expected_education" in fixture
        else len(predicted.education) >= min_edu,
        "project_count_ok": len(projects) == len(expected),
        "project_title_f1": title_f1,
        "project_tech_precision": tech_precision,
        "project_tech_recall": tech_recall,
        "project_descriptions_ok": descriptions_ok,
    }
    if "expected_fields" in fixture:
        result["field_metrics"] = score_fields(predicted, fixture["expected_fields"], confidence)
    return result


async def evaluate_fixtures(fixtures_path: Path, settings: Settings) -> dict:
    fixtures = json.loads(fixtures_path.read_text(encoding="utf-8"))
    has_private_pdfs = any(fixture.get("pdf_path") for fixture in fixtures)
    if has_private_pdfs and settings.parser_provider != "local":
        raise ValueError("Private PDF fixtures are local-only; run with --provider local.")
    for fixture in fixtures:
        if fixture.get("pdf_path"):
            if Path(fixture["pdf_path"]).is_absolute():
                raise ValueError("pdf_path must be relative to the fixture JSON file.")
            pdf_path = (fixtures_path.parent / fixture["pdf_path"]).resolve()
            if pdf_path.suffix.lower() != ".pdf":
                raise ValueError(f"Private fixture input must be a PDF: {fixture['pdf_path']}")
            fixture["raw_text"] = extract_text(pdf_path, pdf_path.suffix.lstrip(".").lower(), 20, 30_000)
    parser = make_parser(settings)
    results = []
    latencies_ms = []
    try:
        for fixture in fixtures:
            start = time.perf_counter()
            try:
                confidence = None
                assessment = None
                confidence_engine = getattr(parser, "engine", None) if settings.parser_provider == "local" else None
                if confidence_engine is not None:
                    cv, assessment = await run_blocking(confidence_engine.parse_with_report, fixture["raw_text"])
                    confidence = assessment.overall
                else:
                    cv = await parser.parse(fixture["raw_text"])
                elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
                latencies_ms.append(elapsed_ms)
                scored = score_parsed_cv(cv, fixture, confidence)
                if assessment:
                    scored["assessment"] = {
                        "overall": confidence,
                        "fields": assessment.fields,
                        "issues": assessment.issues,
                    }
                scored["parse_ms"] = elapsed_ms
                results.append(scored)
            except ProviderError as exc:
                elapsed_ms = round((time.perf_counter() - start) * 1000, 2)
                latencies_ms.append(elapsed_ms)
                results.append(
                    {
                        "name": fixture["name"],
                        "language": fixture.get("language", "en"),
                        "schema_valid": False,
                        "error": exc.code,
                        "skill_f1": 0.0,
                        "hallucination_free": False,
                        "parse_ms": elapsed_ms,
                    }
                )
    finally:
        await parser.close()
    total = max(len(results), 1)
    # CVs without projects still test false positives, but should not inflate title or stack scores.
    project_cases = [r for r, f in zip(results, fixtures, strict=True) if f.get("expected_projects")]

    def project_mean(metric):
        if not project_cases:
            return None
        return round(statistics.mean(r.get(metric, 0) for r in project_cases), 4)

    reliability = [
        r["field_metrics"]["confidence_reliable"]
        for r in results
        if "confidence_reliable" in r.get("field_metrics", {})
    ]
    return {
        "provider": settings.parser_provider,
        "parser_mode": getattr(parser, "mode", settings.parser_provider),
        "fixtures_count": len(results),
        "project_fixtures_count": len(project_cases),
        "confidence_fixtures_count": len(reliability),
        "confidence_threshold_agreement": round(statistics.mean(reliability), 4) if reliability else None,
        "exact_project_count_rate": round(sum(r.get("project_count_ok", False) for r in results) / total, 4),
        "mean_project_title_f1": project_mean("project_title_f1"),
        "project_description_pass_rate": project_mean("project_descriptions_ok"),
        "mean_project_tech_precision": project_mean("project_tech_precision"),
        "mean_project_tech_recall": project_mean("project_tech_recall"),
        "schema_pass_rate": round(sum(r["schema_valid"] for r in results) / total, 4),
        "mean_skill_f1": round(sum(r.get("skill_f1", 0.0) for r in results) / total, 4),
        "hallucination_free_rate": round(sum(r.get("hallucination_free", False) for r in results) / total, 4),
        "p50_parse_ms": round(statistics.median(latencies_ms), 2) if latencies_ms else 0.0,
        "cases": results,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate CV parser accuracy and prompt-injection safety.")
    parser.add_argument("--fixtures", type=Path, default=Path("eval/cv_fixtures/fixtures.json"))
    parser.add_argument("--provider", choices=("local", "hybrid", "gemini", "ollama"), default=None)
    parser.add_argument("--output", type=Path, default=Path("work/cv_parse_eval.json"))
    args = parser.parse_args()
    settings = Settings(parser_provider=args.provider) if args.provider else Settings()
    report = asyncio.run(evaluate_fixtures(args.fixtures, settings))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
