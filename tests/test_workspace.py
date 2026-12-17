"""Tests for Phase 4 optional Supabase Auth, RLS JWT forwarding, saved profiles, and job tracker."""

from fastapi.testclient import TestClient
import httpx

from backend.app import create_app
from backend.config import Settings
from backend.workspace import SupabaseWorkspace


def make_mock_supabase_transport():
    profiles = {}
    saved_jobs = {}

    def handler(request: httpx.Request) -> httpx.Response:
        auth = request.headers.get("Authorization", "")
        if auth != "Bearer valid-jwt":
            return httpx.Response(401, json={"message": "Invalid JWT"})
        if request.headers.get("apikey") != "sb_publishable_test":
            return httpx.Response(401, json={"message": "Missing publishable key"})

        path = request.url.path
        if path == "/auth/v1/user":
            return httpx.Response(200, json={"id": "user-uuid-1", "email": "candidate@example.com"})

        if path == "/rest/v1/user_profiles":
            if request.method == "GET":
                row = profiles.get("user-uuid-1")
                return httpx.Response(200, json=[row] if row else [])
            if request.method == "POST":
                body = request.read().decode("utf-8")
                import json

                payload = json.loads(body)
                payload["updated_at"] = "2026-12-17T12:00:00Z"
                profiles["user-uuid-1"] = payload
                return httpx.Response(201, json=[payload])
            if request.method == "DELETE":
                profiles.pop("user-uuid-1", None)
                return httpx.Response(204)

        if path == "/rest/v1/saved_jobs":
            if request.method == "GET":
                return httpx.Response(200, json=list(saved_jobs.values()))
            if request.method == "POST":
                import json

                payload = json.loads(request.read().decode("utf-8"))
                payload["updated_at"] = "2026-12-17T12:00:00Z"
                saved_jobs[payload["job_id"]] = payload
                return httpx.Response(201, json=[payload])
            if request.method == "PATCH":
                import json

                job_id = request.url.params.get("job_id", "").removeprefix("eq.")
                if job_id not in saved_jobs:
                    return httpx.Response(200, json=[])
                saved_jobs[job_id].update(json.loads(request.read().decode("utf-8")))
                return httpx.Response(200, json=[saved_jobs[job_id]])
            if request.method == "DELETE":
                job_id = request.url.params.get("job_id", "").removeprefix("eq.")
                saved_jobs.pop(job_id, None)
                return httpx.Response(204)

        return httpx.Response(404)

    return httpx.MockTransport(handler)


def test_accounts_disabled_by_default_preserves_stateless_mode(store, encoder):
    app = create_app(Settings(_env_file=None, index_dir=store.root), lambda *_: encoder, lambda _: None)
    with TestClient(app) as client:
        assert client.get("/health").json()["accounts_enabled"] is False
        assert client.get("/me/saved-jobs").status_code == 503


def test_supabase_workspace_auth_profile_and_saved_jobs_crud(store, encoder):
    settings = Settings(
        _env_file=None,
        index_dir=store.root,
        supabase_url="https://example.supabase.co",
        supabase_publishable_key="sb_publishable_test",
    )
    transport = make_mock_supabase_transport()
    app = create_app(
        settings,
        lambda *_: encoder,
        lambda _: None,
        workspace_factory=lambda s: SupabaseWorkspace(s, transport=transport),
    )
    headers = {"Authorization": "Bearer valid-jwt"}
    with TestClient(app) as client:
        assert client.get("/health").json()["accounts_enabled"] is True
        assert client.get("/me/saved-jobs").status_code == 401
        assert client.get("/me/saved-jobs", headers={"Authorization": "Bearer bad"}).status_code == 401

        assert client.get("/me/profile", headers=headers).json() is None
        saved = client.put(
            "/me/profile",
            headers=headers,
            json={"cv": {"name": "Atif", "skills": ["Python"]}, "preferences": {"workplace": "remote"}},
        )
        assert saved.status_code == 200
        assert saved.json()["cv"]["name"] == "Atif"
        assert client.get("/me/profile", headers=headers).json()["preferences"]["workplace"] == "remote"

        created = client.post(
            "/me/saved-jobs",
            headers=headers,
            json={
                "job_id": "101",
                "job_title": "Python Developer",
                "company": "DataBridge",
                "location": "Dhaka",
                "match_score": 88.5,
            },
        )
        assert created.status_code == 200
        assert created.json()["status"] == "saved"

        updated = client.patch(
            "/me/saved-jobs/101",
            headers=headers,
            json={"status": "applied", "notes": "Applied via Bdjobs"},
        )
        assert updated.status_code == 200
        assert updated.json()["status"] == "applied"
        assert updated.json()["notes"] == "Applied via Bdjobs"
        assert len(client.get("/me/saved-jobs", headers=headers).json()) == 1

        assert client.delete("/me/saved-jobs/101", headers=headers).status_code == 204
        assert client.get("/me/saved-jobs", headers=headers).json() == []
        assert client.delete("/me/profile", headers=headers).status_code == 204
