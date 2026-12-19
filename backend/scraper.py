"""Bounded scraping adapter for the endpoints currently used by RecruitBD."""

import argparse
import asyncio
import csv
from email.utils import parsedate_to_datetime
import hashlib
import json
from pathlib import Path
from time import monotonic, time

import httpx

from .progress import ProgressReporter

LIST_URL = "https://gateway.bdjobs.com/recruitment-account-test/api/JobSearch/GetJobSearch"
DETAIL_URL = "https://gateway.bdjobs.com/ActtivejobsTest/api/JobSubsystem/jobDetails"
DETAIL_CONCURRENCY = 6
MAX_CONSECUTIVE_ERRORS = 64
REQUEST_INTERVAL = 0.4
MAX_INTERVAL = 4.0
RECOVERY_RESPONSES = 100
LIST_BATCH_SIZE = 8

FIELD_MAPPINGS = {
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
EXPECTED_FIELDS = tuple(sorted(FIELD_MAPPINGS))
CACHE_FIELDS = ("listing_hash", "fetched_at")


def listing_hash(item: dict) -> str:
    # Ignore display placement, logos and relative countdowns.
    content = {k: v for k, v in item.items() if k not in {"AdType", "standout", "logo", "logoUrl", "deadline"}}
    if not item.get("deadlineDB"):
        content["deadline"] = item.get("deadline")
    return hashlib.sha256(json.dumps(content, sort_keys=True).encode()).hexdigest()


def reusable(row: dict, fingerprint: str, now: int) -> bool:
    if row.get("listing_hash") != fingerprint:
        return False
    try:
        age = now - int(row["fetched_at"])
    except (KeyError, TypeError, ValueError):
        return False
    # Spread detail-only refreshes across the week, even after a cold start.
    lifetime = (3 + int(fingerprint[:8], 16) % 5) * 86400
    return 0 <= age < lifetime


def clean(value) -> str:
    from bs4 import BeautifulSoup

    return BeautifulSoup(str(value or ""), "html.parser").get_text(" ", strip=True)


def adapt(detail: dict) -> dict:
    # Only verified source keys are used; additional-requirement fallback is in the indexer.
    return {destination: clean(detail.get(source)) for destination, source in FIELD_MAPPINGS.items()}


def _retry_delay(attempt: int, response: httpx.Response | None = None) -> float:
    if response is not None and response.status_code == 429:
        retry_after = response.headers.get("Retry-After", "").strip()
        if retry_after.isascii() and retry_after.isdigit():
            return float(retry_after)
        try:
            return max(0.0, parsedate_to_datetime(retry_after).timestamp() - time())
        except (TypeError, ValueError, OverflowError):
            return 60.0 * (2**attempt)
    return min(0.5 * (2**attempt), 4.0)


class RequestPacer:
    """Share one request schedule across listing pages, detail workers and retries."""

    def __init__(self):
        self.lock = asyncio.Lock()
        self.next_request = 0.0
        self.interval = REQUEST_INTERVAL
        self.successes = 0
        self.cooldown_until = 0.0

    async def before_request(self, request: httpx.Request) -> None:
        async with self.lock:
            # An in-flight request can extend the cooldown while we sleep.
            while (delay := self.next_request - monotonic()) > 0:
                await asyncio.sleep(delay)
            self.next_request = monotonic() + self.interval

    async def after_response(self, response: httpx.Response) -> None:
        now = monotonic()
        if response.status_code == 429:
            delay = _retry_delay(0, response)
            if now >= self.cooldown_until:
                self.interval = min(MAX_INTERVAL, self.interval * 2)
            self.successes = 0
            self.cooldown_until = max(self.cooldown_until, now + delay, now + self.interval)
            self.next_request = max(self.next_request, self.cooldown_until)
            print(f"Rate limited; cooldown {delay:.0f}s, request interval {self.interval:.2f}s", flush=True)
        elif response.is_success and now >= self.cooldown_until and self.interval > REQUEST_INTERVAL:
            self.successes += 1
            if self.successes >= RECOVERY_RESPONSES:
                self.interval = max(REQUEST_INTERVAL, self.interval * 0.9)
                self.successes = 0


async def fetch(client: httpx.AsyncClient, url: str, params: dict) -> dict:
    for attempt in range(4):
        try:
            response = await client.get(url, params=params)
            response.raise_for_status()
            return response.json()
        except httpx.HTTPStatusError as exc:
            status = exc.response.status_code
            if status != 429 and status < 500:
                raise
            if attempt == 3:
                raise
            await asyncio.sleep(_retry_delay(attempt, exc.response))
        except (httpx.TransportError, ValueError):
            if attempt == 3:
                raise
            await asyncio.sleep(_retry_delay(attempt))
    raise RuntimeError("Unreachable")


def _load_existing_rows(output: Path) -> dict[str, dict]:
    if not output.is_file():
        return {}
    try:
        with output.open(encoding="utf-8", newline="") as f:
            reader = csv.DictReader(f)
            if not reader.fieldnames or not set(EXPECTED_FIELDS).issubset(reader.fieldnames):
                return {}
            fields = EXPECTED_FIELDS + CACHE_FIELDS
            return {
                row["job_id"]: {field: row.get(field, "") for field in fields}
                for row in reader
                if row.get("job_id") and all(row.get(field) is not None for field in EXPECTED_FIELDS)
            }
    except (OSError, csv.Error, KeyError, ValueError):
        return {}


def _write_rows_atomic(output: Path, rows: list[dict]) -> None:
    output.parent.mkdir(parents=True, exist_ok=True)
    temporary = output.with_suffix(".tmp")
    with temporary.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EXPECTED_FIELDS + CACHE_FIELDS)
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: r["job_id"]))
    temporary.replace(output)


async def scrape(output: Path, limit: int | None = None) -> None:
    timeout = httpx.Timeout(10.0, connect=5.0)
    limits = httpx.Limits(max_connections=DETAIL_CONCURRENCY, max_keepalive_connections=DETAIL_CONCURRENCY)
    pacer = RequestPacer()
    async with httpx.AsyncClient(
        timeout=timeout,
        limits=limits,
        headers={"User-Agent": "RecruitBD-indexer/2.0"},
        event_hooks={"request": [pacer.before_request], "response": [pacer.after_response]},
    ) as client:
        print("Fetching job listings (page 1)...", flush=True)
        initial = await fetch(client, LIST_URL, {"isPro": 1, "rpp": 50, "pg": 1})
        if str(initial.get("statuscode")) != "1":
            raise ValueError("Listing API schema/status changed")
        pages = int(initial["common"]["totalpages"])
        if not 1 <= pages <= 1000:
            raise ValueError("Unexpected listing page count")
        listings = {}
        early_access_skipped = 0

        def collect(page):
            nonlocal early_access_skipped
            if str(page.get("statuscode")) != "1":
                raise ValueError("A listing page failed")
            for item in page.get("data", []) + page.get("premiumData", []):
                if item.get("isEarlyAccess"):
                    early_access_skipped += 1
                    continue
                listings[str(item["Jobid"])] = listing_hash(item)

        collect(initial)
        max_pages = min(pages, max(1, (limit // 40) + 1)) if limit else pages
        if max_pages > 1:
            listing_progress = ProgressReporter("Listing pages", max_pages)
            listing_progress.update(1, f"{len(listings)} job IDs")
            for start in range(2, max_pages + 1, LIST_BATCH_SIZE):
                batch_end = min(start + LIST_BATCH_SIZE - 1, max_pages)
                responses = await asyncio.gather(
                    *(
                        fetch(client, LIST_URL, {"isPro": 1, "rpp": 50, "pg": page})
                        for page in range(start, batch_end + 1)
                    )
                )
                for response in responses:
                    collect(response)
                listing_progress.update(batch_end, f"{len(listings)} job IDs")
                if limit and len(listings) >= limit:
                    break
            listing_progress.finish()
        if not listings or len(listings) > 20_000:
            raise ValueError("Unexpected job ID count")
        selected = sorted(listings)[:limit] if limit else sorted(listings)
        existing = _load_existing_rows(output)
        now = int(time())
        rows = []
        to_fetch = []
        for jid in selected:
            row = existing.get(jid)
            if row and reusable(row, listings[jid], now):
                rows.append(row)
            else:
                to_fetch.append(jid)
        reused = len(rows)
        notes = []
        if early_access_skipped:
            notes.append(f"skipped {early_access_skipped} early-access")
        if reused:
            notes.append(f"reusing {reused} cached")
        note_text = f" ({', '.join(notes)})" if notes else ""
        print(f"Collected {len(selected)} job IDs{note_text}; fetching {len(to_fetch)} job details...", flush=True)

        skipped = 0
        errors = 0
        if to_fetch:
            iterator = iter(to_fetch)
            completed = 0
            new_rows = 0
            consecutive_errors = 0
            detail_progress = ProgressReporter("Fetching job details", len(to_fetch))

            async def worker():
                nonlocal skipped, errors, completed, new_rows, consecutive_errors
                while consecutive_errors < MAX_CONSECUTIVE_ERRORS and (job_id := next(iterator, None)) is not None:
                    error = None
                    try:
                        response = await fetch(client, DETAIL_URL, {"jobID": job_id})
                        if str(response.get("statuscode")) != "0" or not response.get("data"):
                            skipped += 1
                        else:
                            row = adapt(response["data"][0])
                            if row["job_id"] != job_id:
                                raise ValueError("Detail ID differs from listing")
                            row.update(listing_hash=listings[job_id], fetched_at=str(int(time())))
                            rows.append(row)
                            new_rows += 1
                            if new_rows % 250 == 0:
                                _write_rows_atomic(output, rows)
                    except httpx.HTTPStatusError as exc:
                        if exc.response.status_code in (404, 410):
                            skipped += 1
                        else:
                            error = f"HTTP {exc.response.status_code}"
                    except (httpx.HTTPError, ValueError, KeyError) as exc:
                        error = type(exc).__name__
                    if error:
                        errors += 1
                        consecutive_errors += 1
                        if errors == 1 or errors % 50 == 0:
                            print(f"Job detail request failed: {error} ({errors} errors)", flush=True)
                    elif consecutive_errors < MAX_CONSECUTIVE_ERRORS:
                        consecutive_errors = 0
                    completed += 1
                    status_parts = []
                    if skipped:
                        status_parts.append(f"{skipped} unavailable")
                    if errors:
                        status_parts.append(f"{errors} errors")
                    detail_progress.update(completed, ", ".join(status_parts))

            await asyncio.gather(*(worker() for _ in range(min(DETAIL_CONCURRENCY, len(to_fetch)))))
            if completed < len(to_fetch):
                if rows:
                    _write_rows_atomic(output, rows)
                raise RuntimeError(f"Repeated job detail failures; saved {len(rows)} rows for retry")
            detail_progress.finish()

        if not rows:
            raise ValueError("No job details fetched; retain the previous snapshot")
    _write_rows_atomic(output, rows)
    print(
        f"Fetched {len(rows)} unique job details ({reused} cached, {skipped} unavailable, {errors} errors)", flush=True
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, default=Path("data/jobs.csv"))
    parser.add_argument("--limit", type=int, default=None, help="Optional max jobs for local smoke testing")
    args = parser.parse_args()
    asyncio.run(scrape(args.output, limit=args.limit))
