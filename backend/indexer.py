import argparse
import csv
from datetime import date, datetime, timezone
import json
from pathlib import Path
import re
import uuid
import zipfile

import numpy as np

from .encoding import Encoder, ONNXEncoder, file_sha256, job_text
from .job_extractor import StudentJobExtractor, extract_job_enrichment
from .normalization import (
    degree_fields,
    known_skills,
    parse_deadline,
    parse_salary_range,
    required_degree,
    required_years,
    split_skills,
)
from .progress import ProgressReporter
from .schemas import FileDigest, Job, Manifest
from .snapshots import load_snapshot


def normalize_rows(rows: list[dict], today: date, student: StudentJobExtractor | None = None) -> tuple[list[Job], dict]:
    stats = {
        "input_rows": len(rows),
        "duplicates": 0,
        "expired": 0,
        "invalid": 0,
        "unknown_experience": 0,
        "missing_skills": 0,
    }
    jobs = {}
    for row in rows:
        job_id = str(row.get("job_id", "")).strip()
        deadline = parse_deadline(row.get("deadline", ""))
        if not re.fullmatch(r"\d{1,20}", job_id) or not deadline or not row.get("job_title", "").strip():
            stats["invalid"] += 1
            continue
        if deadline < today:
            stats["expired"] += 1
            continue
        if job_id in jobs:
            stats["duplicates"] += 1
            continue
        description = row.get("job_description", "") or ""
        additional = row.get("additional_requirements", "") or ""
        education = row.get("education_requirements", "") or ""
        dedicated_experience = row.get("experience", "") or ""
        years = required_years(dedicated_experience, dedicated=True) if dedicated_experience else None
        if years is None:
            years = required_years(description + "\n" + additional)
        skills = known_skills(description + "\n" + additional)
        skills |= known_skills(row.get("skills_required", "") or "")
        skills |= {s for s in split_skills(row.get("skills_required", "") or "") if len(s) <= 60}
        full_description = (description + "\n" + additional).strip()[:2000]
        skills, sector, seniority = extract_job_enrichment(
            title=row["job_title"][:200],
            description=full_description,
            skills=skills,
            required_years=years,
            student=student,
        )
        workplace_text = (row.get("job_workplace", "") or "").casefold()
        remote = "home" in workplace_text or "remote" in workplace_text
        office = "office" in workplace_text
        workplace = (
            "hybrid"
            if remote and office or "hybrid" in workplace_text
            else "remote"
            if remote
            else "office"
            if office
            else "unknown"
        )
        salary_range_text = (row.get("salary_range", "") or "")[:200]
        parsed_min, parsed_max = parse_salary_range(salary_range_text)
        raw_salary = str(row.get("salary_max", "")).strip().replace(",", "")
        salary_max = int(raw_salary) if raw_salary.isdecimal() and int(raw_salary) > 0 else parsed_max
        salary_min = (
            parsed_min if (parsed_min is not None and (salary_max is None or parsed_min <= salary_max)) else None
        )
        job = Job(
            job_id=job_id,
            job_title=row["job_title"][:200],
            company=(row.get("company_name", "") or "")[:200],
            location=(row.get("location", "") or "")[:200],
            salary_range=salary_range_text,
            salary_min=salary_min,
            salary_max=salary_max,
            deadline=deadline,
            description=full_description,
            skills=sorted(skills)[:100],
            required_years=years,
            degree_level=required_degree(education),
            degree_fields=sorted(degree_fields(education)),
            education_requirements=education[:2000],
            workplace=workplace,
            nature=(row.get("job_nature", "") or "")[:200],
            sector=sector[:200],
            seniority=seniority,
        )
        jobs[job_id] = job
        stats["unknown_experience"] += years is None
        stats["missing_skills"] += not skills
    return sorted(jobs.values(), key=lambda j: j.job_id), stats


def build_snapshot(jobs: list[Job], encoder: Encoder, output: Path, build_id: str | None = None) -> Path:
    if not jobs or len(jobs) > 20_000:
        raise ValueError("The snapshot needs between 1 and 20,000 valid jobs")
    build_id = build_id or datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ_") + uuid.uuid4().hex[:8]
    output.mkdir(parents=True, exist_ok=False)
    from pydantic import TypeAdapter

    (output / "jobs.json").write_bytes(TypeAdapter(list[Job]).dump_json(jobs))
    array = np.lib.format.open_memmap(
        output / "embeddings.npy", mode="w+", dtype=np.float32, shape=(len(jobs), encoder.spec.dimension)
    )
    truncated = 0
    encode_progress = ProgressReporter("Encoding jobs", len(jobs))
    for i, job in enumerate(jobs):
        if encoder.spec.passage_prefix:
            vector, limited = encoder.encode(job_text(job), is_query=False)
        else:
            vector, limited = encoder.encode(job_text(job))
        array[i] = vector
        truncated += limited
        encode_progress.update(i + 1)
    encode_progress.finish()
    array.flush()
    del array
    files = {
        name: FileDigest(sha256=file_sha256(output / name), bytes=(output / name).stat().st_size)
        for name in ("jobs.json", "embeddings.npy")
    }
    manifest = Manifest(
        build_id=build_id, built_at=datetime.now(timezone.utc), jobs_count=len(jobs), encoder=encoder.spec, files=files
    )
    (output / "manifest.json").write_text(manifest.model_dump_json(indent=2), encoding="utf-8")
    load_snapshot(output, encoder.spec).close()  # Verify, then release the temporary mmap.
    print(json.dumps({"build_id": build_id, "jobs": len(jobs), "semantic_truncations": truncated}))
    return output


def package_snapshot(directory: Path, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(destination, "w", compression=zipfile.ZIP_DEFLATED) as archive:
        for name in ("manifest.json", "jobs.json", "embeddings.npy"):
            archive.write(directory / name, arcname=name)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, default=Path("backend/models/embedding"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--build-id", required=True)
    parser.add_argument("--student-model", type=Path, default=None, help="Optional distilled student_extractor.json")
    args = parser.parse_args()
    with args.csv.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    from .normalization import bd_today

    student = StudentJobExtractor(args.student_model) if args.student_model and args.student_model.is_file() else None
    jobs, stats = normalize_rows(rows, bd_today(), student=student)
    print(json.dumps(stats))
    if stats["invalid"] > max(5, len(rows) * 0.02):
        raise ValueError("Too many invalid source rows; investigate before publishing")
    encoder = ONNXEncoder(args.model_dir)
    build_snapshot(jobs, encoder, args.output, args.build_id)
    package_snapshot(args.output, args.archive)


if __name__ == "__main__":
    main()
