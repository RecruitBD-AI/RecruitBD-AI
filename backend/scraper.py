"""Bounded scraping adapter for the endpoints currently used by RecruitBD."""

import argparse
import asyncio
import csv
from pathlib import Path

import httpx

LIST_URL = "https://gateway.bdjobs.com/recruitment-account-test/api/JobSearch/GetJobSearch"
DETAIL_URL = "https://gateway.bdjobs.com/ActtivejobsTest/api/JobSubsystem/jobDetails"


def clean(value) -> str:
    from bs4 import BeautifulSoup

    return BeautifulSoup(str(value or ""), "html.parser").get_text(" ", strip=True)


def adapt(detail: dict) -> dict:
    # Only verified source keys are used; additional-requirement fallback is in the indexer.
    mappings = {
        "job_id": "JobId",
        "job_title": "JobTitle",
        "company_name": "CompnayName",
        "location": "JobLocation",
        "deadline": "Deadline",
        "job_description": "JobDescription",
        "job_nature": "JobNature",
        "job_workplace": "JobWorkPlace",
        "education_requirements": "EducationRequirements",
        "skills_required": "SkillsRequired",
        "experience": "Experience",
        "additional_requirements": "AdditionJobRequirements",
        "salary_range": "JobSalaryRange",
        "salary_max": "JobSalaryMaxSalary",
    }
    return {destination: clean(detail.get(source)) for destination, source in mappings.items()}


async def fetch(client: httpx.AsyncClient, url: str, params: dict) -> dict:
    for attempt in range(4):
        try:
            response = await client.get(url, params=params)
            response.raise_for_status()
            return response.json()
        except (httpx.HTTPError, ValueError):
            if attempt == 3:
                raise
            await asyncio.sleep(min(2**attempt, 8))
    raise RuntimeError("Unreachable")


async def scrape(output: Path, limit: int | None = None) -> None:
    async with httpx.AsyncClient(
        timeout=20, limits=httpx.Limits(max_connections=4), headers={"User-Agent": "RecruitBD-indexer/2.0"}
    ) as client:
        initial = await fetch(client, LIST_URL, {"isPro": 1, "rpp": 50, "pg": 1})
        if str(initial.get("statuscode")) != "1":
            raise ValueError("Listing API schema/status changed")
        pages = int(initial["common"]["totalpages"])
        if not 1 <= pages <= 1000:
            raise ValueError("Unexpected listing page count")
        ids = set()

        def collect(page):
            if str(page.get("statuscode")) != "1":
                raise ValueError("A listing page failed")
            for item in page.get("data", []) + page.get("premiumData", []):
                ids.add(str(item["Jobid"]))

        collect(initial)
        max_pages = min(pages, max(1, (limit // 40) + 1)) if limit else pages
        for start in range(2, max_pages + 1, 4):
            responses = await asyncio.gather(
                *(
                    fetch(client, LIST_URL, {"isPro": 1, "rpp": 50, "pg": page})
                    for page in range(start, min(start + 4, max_pages + 1))
                )
            )
            for response in responses:
                collect(response)
            if limit and len(ids) >= limit:
                break
        if not ids or len(ids) > 20_000:
            raise ValueError("Unexpected job ID count")
        selected = sorted(ids)[:limit] if limit else sorted(ids)
        iterator = iter(selected)
        rows = []
        failures = 0

        async def worker():
            nonlocal failures
            while (job_id := next(iterator, None)) is not None:
                try:
                    response = await fetch(client, DETAIL_URL, {"jobID": job_id})
                    if str(response.get("statuscode")) != "0" or not response.get("data"):
                        raise ValueError("Missing job details")
                    rows.append(adapt(response["data"][0]))
                except (httpx.HTTPError, ValueError, KeyError):
                    failures += 1
                await asyncio.sleep(0.25)

        await asyncio.gather(*(worker() for _ in range(4)))
        if failures / len(selected) > 0.05 or not rows:
            raise ValueError("Too many detail failures; retain the previous snapshot")
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=sorted(rows[0]))
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["job_id"]))
    temporary.replace(output)
    print(f"Fetched {len(rows)} unique job details; {failures} detail failures")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/jobs.csv"))
    parser.add_argument("--limit", type=int, default=None, help="Optional max jobs for local smoke testing")
    args = parser.parse_args()
    asyncio.run(scrape(args.output, limit=args.limit))
