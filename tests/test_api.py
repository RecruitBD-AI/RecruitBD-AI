import asyncio
import threading

from fastapi.testclient import TestClient
import httpx

from backend.app import NeedsVisionError, create_app
from backend.config import Settings
from backend.limits import parse_trusted_networks, resolve_client_ip
from backend.providers import ProviderError
from backend.schemas import CV, MatchAdvice


class Parser:
    def __init__(self):
        self.closed = False

    async def parse(self, text):
        return CV(skills=[text])

    async def close(self):
        self.closed = True


def fixtures(store, encoder):
    settings = Settings(index_dir=store.root)
    parser = Parser()
    paths = []

    async def extract(path, extension, settings):
        paths.append(path)
        assert path.read_bytes() == b"fixture"
        return "Python"

    app = create_app(settings, lambda *_: encoder, lambda _: parser, extract)
    return app, parser, paths


def test_parse_match_health_and_cleanup(store, encoder):
    app, parser, paths = fixtures(store, encoder)
    with TestClient(app) as client:
        assert client.get("/readyz").status_code == 200
        assert client.get("/health").json()["provider_reachable"] == "not_checked"
        response = client.post("/parse-cv", files={"file": ("cv.pdf", b"fixture")})
        assert response.status_code == 200
        assert response.json()["skills"] == ["Python"]
        assert not paths[0].exists()
        matches = client.post("/match-jobs?top=1", json={"cv": response.json()})
        assert matches.status_code == 200
        assert matches.json()["total_indexed"] == 1
        assert matches.json()["matches"][0]["job_id"] == "101"
    assert parser.closed


def test_nested_validation_empty_profile_top_and_uploads(store, encoder):
    app, _, _ = fixtures(store, encoder)
    with TestClient(app) as client:
        for body in ({"cv": {"skills": [123]}}, {"cv": {"experience": [{"type": "job", "extra": "bad"}]}}):
            response = client.post("/match-jobs", json=body)
            assert response.status_code == 422
            assert "input" not in response.json()["error"]
        assert client.post("/match-jobs", json={"cv": {}}).status_code == 422
        assert client.post("/match-jobs", json={"cv": {"skills": ["   ", "---"]}}).status_code == 422
        assert client.post("/match-jobs?top=101", json={"cv": {"skills": ["Python"]}}).status_code == 422
        assert client.post("/parse-cv", files={"file": ("cv.exe", b"fixture")}).status_code == 400
        assert client.post("/parse-cv", files={"file": ("cv.pdf", b"")}).status_code == 422
        assert client.post("/match-jobs", content=b"{}", headers={"Content-Length": "200000"}).status_code == 413


def test_provider_error_cleans_temp_file(store, encoder):
    app, parser, paths = fixtures(store, encoder)

    async def fail(text):
        raise ProviderError("PROVIDER_TIMEOUT", "Please retry.", 504)

    parser.parse = fail
    with TestClient(app) as client:
        response = client.post("/parse-cv", files={"file": ("cv.docx", b"fixture")})
        assert response.status_code == 504
        assert response.json()["error"]["code"] == "PROVIDER_TIMEOUT"
        assert not paths[0].exists()


def test_missing_provider_is_degraded_but_matching_available(store, encoder):
    def unavailable(settings):
        raise ValueError("not configured")

    app = create_app(Settings(index_dir=store.root), lambda *_: encoder, unavailable)
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/readyz").status_code == 503
        assert client.post("/parse-cv", files={"file": ("cv.pdf", b"fixture")}).status_code == 503
        assert client.post("/match-jobs", json={"cv": {"skills": ["Python"]}}).status_code == 200


def test_rate_limit(store, encoder):
    app = create_app(Settings(index_dir=store.root, rate_per_minute=1), lambda *_: encoder, lambda _: Parser())
    with TestClient(app) as client:
        assert client.post("/match-jobs", json={"cv": {"skills": ["Python"]}}).status_code == 200
        assert client.post("/match-jobs", json={"cv": {"skills": ["Python"]}}).status_code == 429


def test_busy_matching_keeps_health_responsive(store, encoder):
    entered, release = threading.Event(), threading.Event()
    original = encoder.encode

    def slow(text):
        entered.set()
        release.wait(3)
        return original(text)

    encoder.encode = slow
    app = create_app(Settings(index_dir=store.root), lambda *_: encoder, lambda _: Parser())

    async def check():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                request = asyncio.create_task(client.post("/match-jobs", json={"cv": {"skills": ["Python"]}}))
                try:
                    assert await asyncio.to_thread(entered.wait, 2)
                    assert (await client.get("/health")).status_code == 200
                    assert (await client.post("/match-jobs", json={"cv": {"skills": ["Python"]}})).status_code == 503
                finally:
                    release.set()
                assert (await request).status_code == 200

    asyncio.run(check())


def test_chunked_body_is_bounded(store, encoder):
    app = create_app(Settings(index_dir=store.root), lambda *_: encoder, lambda _: Parser())

    async def chunks():
        yield b" " * (128 * 1024)
        yield b"{}"

    async def check():
        async with app.router.lifespan_context(app):
            async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://test") as client:
                response = await client.post(
                    "/match-jobs", content=chunks(), headers={"Content-Type": "application/json"}
                )
                assert response.status_code == 413

    asyncio.run(check())


def test_stale_index_returns_warning(store, encoder):
    settings = Settings(index_dir=store.root, max_index_age_hours=0)
    app = create_app(settings, lambda *_: encoder, lambda _: Parser())
    with TestClient(app) as client:
        assert client.get("/readyz").status_code == 503
        response = client.post("/match-jobs", json={"cv": {"skills": ["Python"]}})
        assert response.status_code == 200
        assert any("older" in w for w in response.json()["warnings"])


def test_scanned_pdf_and_image_cv_route_through_vision_parser(store, encoder):
    class VisionParser(Parser):
        supports_vision = True

        async def parse_document(self, data: bytes, mime_type: str):
            return CV(skills=[f"vision:{mime_type}:{len(data)}"])

    async def scanned_extractor(path, extension, settings):
        raise NeedsVisionError("Scanned document")

    app = create_app(Settings(index_dir=store.root), lambda *_: encoder, lambda _: VisionParser(), scanned_extractor)
    with TestClient(app) as client:
        pdf = client.post("/parse-cv", files={"file": ("scan.pdf", b"%PDF-1.4 bytes")})
        assert pdf.status_code == 200
        assert pdf.json()["skills"] == ["vision:application/pdf:14"]
        png = client.post("/parse-cv", files={"file": ("cv.png", b"\x89PNG\r\n\x1a\n1234")})
        assert png.status_code == 200
        assert png.json()["skills"] == ["vision:image/png:12"]

    app_no_vision = create_app(
        Settings(index_dir=store.root), lambda *_: encoder, lambda _: Parser(), scanned_extractor
    )
    with TestClient(app_no_vision) as client:
        res = client.post("/parse-cv", files={"file": ("scan.pdf", b"%PDF-1.4 bytes")})
        assert res.status_code == 422


def test_trusted_proxy_client_ip_resolution():
    networks = parse_trusted_networks(("127.0.0.1", "10.0.0.0/8"))
    scope_trusted = {
        "client": ("10.0.0.5", 443),
        "headers": [(b"x-forwarded-for", b"203.0.113.9, 10.0.0.2")],
    }
    assert resolve_client_ip(scope_trusted, networks) == "203.0.113.9"
    scope_untrusted = {
        "client": ("198.51.100.7", 443),
        "headers": [(b"x-forwarded-for", b"203.0.113.9")],
    }
    assert resolve_client_ip(scope_untrusted, networks) == "198.51.100.7"


def test_job_detail_and_career_advisor_endpoints(store, encoder):
    class StubAdvisor:
        def __init__(self):
            self.calls = 0
            self.closed = False

        async def advise(self, cv, job, match_summary, *, language, snapshot_version):
            self.calls += 1
            return MatchAdvice(
                job_id=job.job_id,
                language=language,
                fit_summary="Strong Python alignment.",
                strengths=match_summary.matched_skills,
                cv_improvements=["Highlight production API latency metrics."],
                skill_roadmap=["Add Docker deployment practice."],
            )

        async def close(self):
            self.closed = True

    advisor = StubAdvisor()
    app = create_app(
        Settings(index_dir=store.root),
        lambda *_: encoder,
        lambda _: Parser(),
        advisor_factory=lambda _: advisor,
    )
    with TestClient(app) as client:
        assert client.get("/health").json()["advisor_configured"] is True
        detail = client.get("/jobs/101")
        assert detail.status_code == 200
        assert detail.json()["job_title"] == "Python Developer"
        assert client.get("/jobs/99999").status_code == 404

        advice = client.post(
            "/advise-match",
            json={"cv": {"skills": ["Python"]}, "job_id": "101", "language": "bn"},
        )
        assert advice.status_code == 200
        body = advice.json()
        assert body["job_id"] == "101" and body["language"] == "bn"
        assert body["strengths"] == ["python"]
        assert client.post("/advise-match", json={"cv": {"skills": ["Python"]}, "job_id": "99999"}).status_code == 404
    assert advisor.closed and advisor.calls == 1
