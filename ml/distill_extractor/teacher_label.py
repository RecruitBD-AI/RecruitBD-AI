"""Teacher labeling pipeline: use Gemini structured output offline to label BD job postings for distillation."""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, Field

from backend.config import Settings
from backend.providers import gemini_json_schema

SECTORS = Literal[
    "software_it",
    "data_ai",
    "banking_finance",
    "rmg_textiles",
    "engineering",
    "sales_marketing_creative",
    "hr_ngo_healthcare_edu",
    "other",
]
SENIORITY = Literal["intern", "junior", "mid", "senior", "lead", "unknown"]

TEACHER_PROMPT = """Extract factual structured job requirements from this Bangladesh job posting.
Return canonical lowercase skills explicitly required or strongly implied by the role,
the sector, seniority level, and minimum required experience years (null if unstated).
Do not hallucinate skills not supported by the text. Return JSON only."""


class TeacherJobLabel(BaseModel):
    skills: list[str] = Field(default_factory=list, max_length=40)
    sector: SECTORS = "other"
    seniority: SENIORITY = "unknown"
    required_years: float | None = Field(default=None, ge=0, le=40)


async def label_csv(
    csv_path: Path, output_jsonl: Path, settings: Settings, limit: int = 2000, concurrency: int = 4
) -> None:
    from google import genai
    from google.genai import types

    api_key = settings.google_api_key.get_secret_value()
    if not api_key:
        raise ValueError("GOOGLE_API_KEY must be configured in .env for offline teacher labeling")

    done_ids: set[str] = set()
    if output_jsonl.is_file():
        for line in output_jsonl.read_text(encoding="utf-8").splitlines():
            if line.strip():
                done_ids.add(str(json.loads(line)["job_id"]))

    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = [row for row in csv.DictReader(f) if str(row.get("job_id", "")).strip() not in done_ids][:limit]

    if not rows:
        print("All rows already labeled.")
        return

    client = genai.Client(api_key=api_key)
    sem = asyncio.Semaphore(concurrency)
    output_jsonl.parent.mkdir(parents=True, exist_ok=True)
    written = 0

    async def label_one(row: dict):
        text = (
            f"Title: {row.get('job_title', '')}\n"
            f"Skills: {row.get('skills_required', '')}\n"
            f"Experience: {row.get('experience', '')}\n"
            f"Education: {row.get('education_requirements', '')}\n"
            f"Description: {(row.get('job_description', '') + ' ' + row.get('additional_requirements', ''))[:2500]}"
        )
        async with sem:
            try:
                response = await client.aio.models.generate_content(
                    model=settings.gemini_model,
                    contents=text,
                    config=types.GenerateContentConfig(
                        system_instruction=TEACHER_PROMPT,
                        response_mime_type="application/json",
                        response_json_schema=gemini_json_schema(TeacherJobLabel),
                        temperature=0,
                        automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True),
                    ),
                )
                parsed = TeacherJobLabel.model_validate_json(response.text)
                return {
                    "job_id": str(row.get("job_id", "")).strip(),
                    "title": row.get("job_title", ""),
                    "text": text,
                    "label": parsed.model_dump(),
                }
            except Exception as exc:
                print(f"Skipped job {row.get('job_id')}: {type(exc).__name__}")
                return None

    try:
        with output_jsonl.open("a", encoding="utf-8") as out:
            for start in range(0, len(rows), 20):
                batch = await asyncio.gather(*(label_one(r) for r in rows[start : start + 20]))
                for item in batch:
                    if item is not None:
                        out.write(json.dumps(item, ensure_ascii=False) + "\n")
                        written += 1
                out.flush()
    finally:
        await client.aio.aclose()
        client.close()
    print(f"Labeled {written} jobs into {output_jsonl}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate Gemini teacher labels for BD job skill distillation.")
    parser.add_argument("--csv", type=Path, default=Path("backend/data/jobs.csv"))
    parser.add_argument("--output", type=Path, default=Path("work/teacher_job_labels.jsonl"))
    parser.add_argument("--limit", type=int, default=2000)
    parser.add_argument("--concurrency", type=int, default=4)
    args = parser.parse_args()
    asyncio.run(label_csv(args.csv, args.output, Settings(), limit=args.limit, concurrency=args.concurrency))


if __name__ == "__main__":
    main()
