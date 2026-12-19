import asyncio
import csv

import httpx
import pytest

from backend import scraper
from backend.scraper import EXPECTED_FIELDS, adapt, fetch, scrape


@pytest.fixture(autouse=True)
def disable_real_waits(monkeypatch):
    monkeypatch.setattr(scraper, "REQUEST_INTERVAL", 0)


def test_rate_limit_extends_wait_for_all_workers(monkeypatch):
    clock = 0.0
    starts = []
    monkeypatch.setattr(scraper, "REQUEST_INTERVAL", 1.5)
    pacer = scraper.RequestPacer()
    request = httpx.Request("GET", "https://example.test")

    async def sleep(delay):
        nonlocal clock
        if clock == 0:
            await pacer.after_response(httpx.Response(429, headers={"Retry-After": "120"}))
        clock += delay

    async def worker():
        await pacer.before_request(request)
        starts.append(clock)

    async def run():
        await asyncio.gather(worker(), worker(), worker())

    monkeypatch.setattr(scraper, "monotonic", lambda: clock)
    monkeypatch.setattr(scraper.asyncio, "sleep", sleep)
    asyncio.run(run())
    assert starts == [0, 120, 123]


def test_pacer_slows_once_per_cooldown_and_recovers_gradually(monkeypatch):
    monkeypatch.setattr(scraper, "REQUEST_INTERVAL", 0.4)
    monkeypatch.setattr(scraper, "monotonic", lambda: 100)
    pacer = scraper.RequestPacer()

    async def run():
        for _ in range(3):
            await pacer.after_response(httpx.Response(429, headers={"Retry-After": "20"}))
        assert pacer.interval == 0.8
        assert pacer.next_request == 120
        monkeypatch.setattr(scraper, "monotonic", lambda: 121)
        for _ in range(scraper.RECOVERY_RESPONSES):
            await pacer.after_response(httpx.Response(200))
        assert 0.4 < pacer.interval < 0.8
        for _ in range(scraper.RECOVERY_RESPONSES * 10):
            await pacer.after_response(httpx.Response(200))
        assert pacer.interval == 0.4

    asyncio.run(run())


def test_retry_after_http_date_and_missing_header(monkeypatch):
    monkeypatch.setattr(scraper, "time", lambda: 0)
    response = httpx.Response(429, headers={"Retry-After": "Thu, 01 Jan 1970 00:02:00 GMT"})
    assert scraper._retry_delay(0, response) == 120
    assert scraper._retry_delay(0, httpx.Response(429)) == 60


def test_source_adapter_preserves_missing_experience_and_cleans_html():
    row = adapt(
        {
            "JobId": 101,
            "JobTitle": "<b>Developer</b>",
            "CompnayName": "Company",
            "AdditionJobRequirements": "<p>At least 3 years of experience</p>",
        }
    )
    assert row["job_id"] == "101" and row["job_title"] == "Developer"
    assert row["experience"] == ""  # No invented zero; contextual fallback happens in the indexer.
    assert row["additional_requirements"] == "At least 3 years of experience"


def test_fetch_retries_only_transient_errors(monkeypatch):
    sleeps = []

    async def fake_sleep(delay):
        sleeps.append(delay)

    monkeypatch.setattr(scraper.asyncio, "sleep", fake_sleep)

    attempts_404 = 0

    def handler_404(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_404
        attempts_404 += 1
        return httpx.Response(404, request=request)

    async def run_404():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_404)) as client:
            with pytest.raises(httpx.HTTPStatusError):
                await fetch(client, "https://example.test/detail", {"jobID": "1"})

    asyncio.run(run_404())
    assert attempts_404 == 1
    assert sleeps == []

    attempts_transient = 0

    def handler_transient(request: httpx.Request) -> httpx.Response:
        nonlocal attempts_transient
        attempts_transient += 1
        if attempts_transient == 1:
            return httpx.Response(503, request=request)
        if attempts_transient == 2:
            return httpx.Response(429, headers={"Retry-After": "1"}, request=request)
        return httpx.Response(200, json={"ok": True}, request=request)

    async def run_transient():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler_transient)) as client:
            return await fetch(client, "https://example.test/detail", {"jobID": "1"})

    result = asyncio.run(run_transient())
    assert result == {"ok": True}
    assert attempts_transient == 3
    assert sleeps == [0.5, 1.0]


def test_scrape_skips_early_access_and_unavailable_jobs_without_aborting(tmp_path, monkeypatch):
    detail_calls = []

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("GetJobSearch"):
            return httpx.Response(
                200,
                json={
                    "statuscode": "1",
                    "common": {"totalpages": 1},
                    "data": [
                        {"Jobid": 101, "isEarlyAccess": True},
                        {"Jobid": 102, "isEarlyAccess": False},
                        {"Jobid": 103, "isEarlyAccess": False},
                        {"Jobid": 104},
                    ],
                    "premiumData": [],
                },
                request=request,
            )
        job_id = request.url.params["jobID"]
        detail_calls.append(job_id)
        if job_id == "102":
            return httpx.Response(
                200, json={"statuscode": "1", "message": "data not found", "data": []}, request=request
            )
        if job_id == "103":
            return httpx.Response(404, request=request)
        return httpx.Response(
            200,
            json={
                "statuscode": "0",
                "data": [{"JobId": job_id, "JobTitle": "Backend Engineer", "CompnayName": "Acme"}],
            },
            request=request,
        )

    transport = httpx.MockTransport(handler)
    orig_client = httpx.AsyncClient
    monkeypatch.setattr(scraper.httpx, "AsyncClient", lambda **kwargs: orig_client(transport=transport, **kwargs))

    output = tmp_path / "jobs.csv"
    asyncio.run(scrape(output))

    assert sorted(detail_calls) == ["102", "103", "104"]
    with output.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [r["job_id"] for r in rows] == ["104"]
    assert rows[0]["job_title"] == "Backend Engineer"


def test_scrape_checkpoints_after_outage_and_resumes_missing_rows(tmp_path, monkeypatch):
    calls = []
    outage = True

    def handler(request):
        if request.url.path.endswith("GetJobSearch"):
            return httpx.Response(
                200, json={"statuscode": "1", "common": {"totalpages": 1}, "data": [{"Jobid": i} for i in range(4)]}
            )
        job_id = request.url.params["jobID"]
        calls.append(job_id)
        if outage and job_id != "0":
            return httpx.Response(403)
        return httpx.Response(200, json={"statuscode": "0", "data": [{"JobId": job_id}]})

    client = httpx.AsyncClient
    monkeypatch.setattr(scraper.httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(scraper, "MAX_CONSECUTIVE_ERRORS", 2)
    monkeypatch.setattr(scraper, "DETAIL_CONCURRENCY", 1)
    output = tmp_path / "jobs.csv"
    with pytest.raises(RuntimeError, match="saved 1 rows"):
        asyncio.run(scrape(output))
    assert calls == ["0", "1", "2"]

    outage = False
    calls.clear()
    asyncio.run(scrape(output))
    assert calls == ["1", "2", "3"]
    assert set(scraper._load_existing_rows(output)) == {"0", "1", "2", "3"}


def test_incremental_scrape_refreshes_changes_and_prunes_removed_jobs(tmp_path, monkeypatch):
    output = tmp_path / "jobs.csv"
    items = [{"Jobid": 1, "jobTitle": "A"}, {"Jobid": 2}, {"Jobid": 3}]
    calls = []

    def handler(request):
        if request.url.path.endswith("GetJobSearch"):
            return httpx.Response(200, json={"statuscode": "1", "common": {"totalpages": 1}, "data": items})
        job_id = request.url.params["jobID"]
        calls.append(job_id)
        return httpx.Response(200, json={"statuscode": "0", "data": [{"JobId": job_id}]})

    client = httpx.AsyncClient
    monkeypatch.setattr(scraper.httpx, "AsyncClient", lambda **kw: client(transport=httpx.MockTransport(handler), **kw))
    monkeypatch.setattr(scraper, "time", lambda: 100)
    asyncio.run(scrape(output))
    calls.clear()
    items[0]["jobTitle"] = "B"
    items[1]["logoUrl"] = "new.png"
    items[2] = {"Jobid": 4}
    asyncio.run(scrape(output))
    assert sorted(calls) == ["1", "4"]
    assert set(scraper._load_existing_rows(output)) == {"1", "2", "4"}
    calls.clear()
    monkeypatch.setattr(scraper, "time", lambda: 100 + 7 * 86400)
    asyncio.run(scrape(output))
    assert sorted(calls) == ["1", "2", "4"]


def test_scrape_reuses_existing_csv_and_raises_when_all_fail(tmp_path, monkeypatch):
    output = tmp_path / "jobs.csv"
    cached_row = {field: "" for field in EXPECTED_FIELDS}
    cached_row["job_id"] = "101"
    cached_row["job_title"] = "Cached Role"
    cached_row["listing_hash"] = scraper.listing_hash({"Jobid": 101})
    cached_row["fetched_at"] = str(int(scraper.time()))
    with output.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=EXPECTED_FIELDS + scraper.CACHE_FIELDS)
        writer.writeheader()
        writer.writerow(cached_row)

    detail_calls = []

    def handler_reuse(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("GetJobSearch"):
            return httpx.Response(
                200,
                json={
                    "statuscode": "1",
                    "common": {"totalpages": 1},
                    "data": [{"Jobid": 101}, {"Jobid": 102}],
                    "premiumData": [],
                },
                request=request,
            )
        job_id = request.url.params["jobID"]
        detail_calls.append(job_id)
        return httpx.Response(
            200,
            json={"statuscode": "0", "data": [{"JobId": job_id, "JobTitle": "Fresh Role"}]},
            request=request,
        )

    orig_client = httpx.AsyncClient
    monkeypatch.setattr(
        scraper.httpx,
        "AsyncClient",
        lambda **kwargs: orig_client(transport=httpx.MockTransport(handler_reuse), **kwargs),
    )

    asyncio.run(scrape(output))
    assert detail_calls == ["102"]
    with output.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(r["job_id"], r["job_title"]) for r in rows] == [("101", "Cached Role"), ("102", "Fresh Role")]

    def handler_all_fail(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("GetJobSearch"):
            return httpx.Response(
                200,
                json={
                    "statuscode": "1",
                    "common": {"totalpages": 1},
                    "data": [{"Jobid": 999}],
                    "premiumData": [],
                },
                request=request,
            )
        return httpx.Response(200, json={"statuscode": "1", "data": []}, request=request)

    monkeypatch.setattr(
        scraper.httpx,
        "AsyncClient",
        lambda **kwargs: orig_client(transport=httpx.MockTransport(handler_all_fail), **kwargs),
    )
    empty_output = tmp_path / "empty.csv"
    with pytest.raises(ValueError, match="No job details fetched"):
        asyncio.run(scrape(empty_output))
