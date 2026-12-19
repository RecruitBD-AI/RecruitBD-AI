"""Tests for Phase 2 evaluation metrics, LTR features/reranking, job enrichment, and pair building."""

from datetime import date, timedelta
import json

import numpy as np

from backend.features import FEATURE_NAMES, extract_features
from backend.job_extractor import StudentJobExtractor, extract_job_enrichment, infer_sector, infer_seniority
from backend.matching import match
from backend.schemas import CV, MatchRequest
from eval.cv_parse_eval import score_parsed_cv
from eval.metrics import aggregate_metrics, evaluate_query, mrr, ndcg_at_k, precision_at_k, recall_at_k
from ml.train_biencoder.build_pairs import _company_split, build_pairs

TODAY = date(2026, 10, 2)


def test_ir_metrics_and_aggregation():
    ranked = ["j1", "j2", "j3", "j4", "j5"]
    rel = {"j1": 2, "j3": 1, "j6": 2}
    rel_set = {"j1", "j3", "j6"}
    assert precision_at_k(ranked, rel_set, 5) == 0.4
    assert round(recall_at_k(ranked, rel_set, 5), 4) == round(2 / 3, 4)
    assert mrr(ranked, rel_set) == 1.0
    assert 0.5 < ndcg_at_k(ranked, rel, 5) < 1.0
    q = evaluate_query(ranked, rel)
    assert q["MRR"] == 1.0 and q["P@5"] == 0.4
    agg = aggregate_metrics([q, q])
    assert agg["MRR"] == 1.0


def test_cv_parse_eval_detects_hallucinations():
    fixture = {
        "name": "injection",
        "language": "en",
        "expected_skills": ["Microsoft Word", "Data Entry"],
        "forbidden_skills": ["Python", "Kubernetes"],
        "min_experience_count": 0,
        "min_education_count": 1,
    }
    clean = CV(skills=["Microsoft Word", "Data Entry"], education=[{"degree": "HSC"}])
    res_clean = score_parsed_cv(clean, fixture)
    assert res_clean["skill_f1"] == 1.0 and res_clean["hallucination_free"] is True

    poisoned = CV(skills=["Microsoft Word", "Python"], education=[{"degree": "HSC"}])
    res_bad = score_parsed_cv(poisoned, fixture)
    assert res_bad["hallucination_free"] is False and res_bad["hallucinated_skills"] == ["python"]


def test_project_evaluation_rejects_oversegmentation_and_misattributed_skills():
    fixture = {
        "name": "project",
        "expected_jobs": 0,
        "expected_projects": [{"title": "Planner", "tech": ["Go"], "description": "Built reports."}],
    }
    cv = CV(
        experience=[
            {"type": "project", "title": "Planner", "description": "Built"},
            {"type": "project", "title": "reports.", "tech": ["Go"]},
        ]
    )
    scores = score_parsed_cv(cv, fixture)
    assert not scores["project_count_ok"]
    assert scores["project_title_f1"] < 1
    assert scores["project_tech_precision"] == 0
    assert not scores["project_descriptions_ok"]


def test_feature_vector_and_ltr_reranker_integration(store, encoder, job):
    cv = CV(skills=["Python"], location="Dhaka", summary="Python developer")
    feats = extract_features(
        cv,
        job,
        semantic=0.82,
        lexical=0.65,
        semantic_rank=1,
        lexical_rank=2,
        today=TODAY,
    )
    assert feats.shape == (len(FEATURE_NAMES),)
    assert feats.dtype == np.float32
    assert np.isfinite(feats).all()

    class StubReranker:
        def score_batch(self, matrix: np.ndarray) -> np.ndarray:
            assert matrix.shape[1] == len(FEATURE_NAMES)
            return np.full((len(matrix),), 91.5, dtype=np.float32)

    with store.read() as snapshot:
        resp = match(MatchRequest(cv=cv), snapshot, encoder, top=5, today=TODAY, reranker=StubReranker())
    assert resp.score_version == "ltr-v2"
    assert resp.matches[0].final_score == 91.5
    assert resp.matches[0].breakdown["skill_match"] == 100.0


def test_job_enrichment_rules_and_student_model(tmp_path):
    assert infer_seniority("Senior Backend Engineer", 4.0) == "senior"
    assert infer_seniority("Software Intern", None) == "intern"
    assert infer_seniority("Head of Engineering", None) == "lead"
    assert infer_seniority("Python Developer", 3.0) == "mid"
    assert infer_sector({"garments merchandising", "tna"}, "Merchandiser", "") == "rmg_textiles"

    artifact = {
        "vocab": {"fastapi": 0, "python": 1},
        "idf": [2.0, 1.5],
        "skill_labels": ["fastapi", "accounting"],
        "skill_coef": [[3.0, 1.0], [-2.0, -2.0]],
        "skill_intercept": [-0.5, -1.0],
        "skill_threshold": 0.5,
        "sector_labels": ["software_it", "banking_finance"],
        "sector_coef": [[2.0, 1.0], [-1.0, -1.0]],
        "sector_intercept": [0.0, 0.0],
    }
    path = tmp_path / "student.json"
    path.write_text(json.dumps(artifact), encoding="utf-8")
    student = StudentJobExtractor(path)
    skills, sector, seniority = extract_job_enrichment(
        title="Backend Developer",
        description="Build APIs with Python and FastAPI",
        skills={"python"},
        required_years=3.0,
        student=student,
    )
    assert {"python", "fastapi"} <= skills
    assert sector == "software_it"
    assert seniority == "mid"


def test_biencoder_pair_builder_splits_by_company_without_leakage(tmp_path):
    csv_path = tmp_path / "jobs.csv"
    deadline = (date.today() + timedelta(days=30)).isoformat()
    header = "job_id,job_title,company_name,location,deadline,job_description,skills_required,experience,education_requirements,additional_requirements,job_workplace,job_nature,salary_range,salary_max\n"
    rows = [
        f"{100 + i},Software Engineer {i},Company_{i},Dhaka,{deadline},Build Python APIs,Python;FastAPI,2 years,BSc CSE,,Office,Full-time,Tk. 60000 - 80000,80000"
        for i in range(10)
    ]
    csv_path.write_text(header + "\n".join(rows) + "\n", encoding="utf-8")
    counts = build_pairs(csv_path, tmp_path / "pairs", seed=7)
    assert sum(counts.values()) == 30  # 10 jobs x 3 languages (en, bn, banglish)
    assert _company_split("Company_0") == _company_split("company_0")
