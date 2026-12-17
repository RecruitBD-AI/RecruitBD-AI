"""Optional Supabase Auth + PostgREST workspace forwarding user JWTs so Postgres RLS enforces isolation."""

from __future__ import annotations

from datetime import date, datetime
from typing import Protocol

from fastapi import HTTPException
import httpx

from .config import Settings
from .schemas import (
    CV,
    Preferences,
    SavedJobRecord,
    SavedProfilePayload,
    SavedProfileResponse,
    SaveJobRequest,
    UpdateSavedJobRequest,
)


class WorkspaceStore(Protocol):
    async def verify_user(self, bearer_token: str) -> str: ...
    async def get_profile(self, bearer_token: str, user_id: str) -> SavedProfileResponse | None: ...
    async def upsert_profile(
        self, bearer_token: str, user_id: str, payload: SavedProfilePayload
    ) -> SavedProfileResponse: ...
    async def delete_profile(self, bearer_token: str, user_id: str) -> None: ...
    async def list_saved_jobs(self, bearer_token: str, user_id: str) -> list[SavedJobRecord]: ...
    async def upsert_saved_job(self, bearer_token: str, user_id: str, payload: SaveJobRequest) -> SavedJobRecord: ...
    async def update_saved_job(
        self, bearer_token: str, user_id: str, job_id: str, payload: UpdateSavedJobRequest
    ) -> SavedJobRecord | None: ...
    async def delete_saved_job(self, bearer_token: str, user_id: str, job_id: str) -> None: ...
    async def close(self) -> None: ...


class SupabaseWorkspace:
    """Forwards user Bearer JWT + publishable key to Supabase Auth/PostgREST (never uses service_role)."""

    def __init__(self, settings: Settings, transport: httpx.AsyncBaseTransport | None = None):
        url = settings.supabase_url.strip().rstrip("/")
        key = settings.supabase_publishable_key.get_secret_value().strip()
        if not url or not key:
            raise ValueError("SUPABASE_URL and SUPABASE_PUBLISHABLE_KEY are required for accounts")
        self.api_key = key
        self.client = httpx.AsyncClient(base_url=url, timeout=15.0, transport=transport)

    def _headers(self, bearer_token: str, *, prefer: str | None = None) -> dict[str, str]:
        headers = {
            "apikey": self.api_key,
            "Authorization": f"Bearer {bearer_token}",
            "Content-Type": "application/json",
        }
        if prefer:
            headers["Prefer"] = prefer
        return headers

    async def verify_user(self, bearer_token: str) -> str:
        try:
            response = await self.client.get("/auth/v1/user", headers=self._headers(bearer_token))
        except httpx.HTTPError as exc:
            raise HTTPException(502, "Authentication service is unavailable.") from exc
        if response.status_code in {401, 403}:
            raise HTTPException(401, "Invalid or expired session. Please sign in again.")
        if response.status_code != 200:
            raise HTTPException(502, "Authentication verification failed.")
        user_id = response.json().get("id")
        if not isinstance(user_id, str) or not user_id:
            raise HTTPException(401, "Invalid user session.")
        return user_id

    async def get_profile(self, bearer_token: str, user_id: str) -> SavedProfileResponse | None:
        response = await self.client.get(
            "/rest/v1/user_profiles",
            params={"user_id": f"eq.{user_id}", "select": "cv_json,preferences_json,updated_at"},
            headers=self._headers(bearer_token),
        )
        _check_rest(response)
        rows = response.json()
        if not rows:
            return None
        row = rows[0]
        return SavedProfileResponse(
            cv=CV.model_validate(row.get("cv_json") or {}),
            preferences=Preferences.model_validate(row.get("preferences_json") or {}),
            updated_at=_parse_dt(row.get("updated_at")),
        )

    async def upsert_profile(
        self, bearer_token: str, user_id: str, payload: SavedProfilePayload
    ) -> SavedProfileResponse:
        body = {
            "user_id": user_id,
            "cv_json": payload.cv.model_dump(),
            "preferences_json": payload.preferences.model_dump(),
        }
        response = await self.client.post(
            "/rest/v1/user_profiles",
            params={"on_conflict": "user_id"},
            json=body,
            headers=self._headers(bearer_token, prefer="resolution=merge-duplicates,return=representation"),
        )
        _check_rest(response)
        rows = response.json()
        updated_at = _parse_dt(rows[0].get("updated_at")) if rows else None
        return SavedProfileResponse(cv=payload.cv, preferences=payload.preferences, updated_at=updated_at)

    async def delete_profile(self, bearer_token: str, user_id: str) -> None:
        response = await self.client.delete(
            "/rest/v1/user_profiles",
            params={"user_id": f"eq.{user_id}"},
            headers=self._headers(bearer_token),
        )
        _check_rest(response)

    async def list_saved_jobs(self, bearer_token: str, user_id: str) -> list[SavedJobRecord]:
        response = await self.client.get(
            "/rest/v1/saved_jobs",
            params={
                "user_id": f"eq.{user_id}",
                "select": "job_id,job_title,company,location,salary_range,deadline,match_score,status,notes,updated_at",
                "order": "updated_at.desc",
            },
            headers=self._headers(bearer_token),
        )
        _check_rest(response)
        return [_row_to_saved_job(row) for row in response.json()]

    async def upsert_saved_job(self, bearer_token: str, user_id: str, payload: SaveJobRequest) -> SavedJobRecord:
        body = {
            "user_id": user_id,
            "job_id": payload.job_id,
            "job_title": payload.job_title,
            "company": payload.company,
            "location": payload.location,
            "salary_range": payload.salary_range,
            "deadline": payload.deadline.isoformat() if payload.deadline else None,
            "match_score": payload.match_score,
            "status": payload.status,
            "notes": payload.notes,
        }
        response = await self.client.post(
            "/rest/v1/saved_jobs",
            params={"on_conflict": "user_id,job_id"},
            json=body,
            headers=self._headers(bearer_token, prefer="resolution=merge-duplicates,return=representation"),
        )
        _check_rest(response)
        rows = response.json()
        return _row_to_saved_job(rows[0]) if rows else SavedJobRecord(**payload.model_dump())

    async def update_saved_job(
        self, bearer_token: str, user_id: str, job_id: str, payload: UpdateSavedJobRequest
    ) -> SavedJobRecord | None:
        patch = {k: v for k, v in payload.model_dump().items() if v is not None}
        if not patch:
            raise HTTPException(422, "Provide status or notes to update.")
        response = await self.client.patch(
            "/rest/v1/saved_jobs",
            params={"user_id": f"eq.{user_id}", "job_id": f"eq.{job_id}"},
            json=patch,
            headers=self._headers(bearer_token, prefer="return=representation"),
        )
        _check_rest(response)
        rows = response.json()
        return _row_to_saved_job(rows[0]) if rows else None

    async def delete_saved_job(self, bearer_token: str, user_id: str, job_id: str) -> None:
        response = await self.client.delete(
            "/rest/v1/saved_jobs",
            params={"user_id": f"eq.{user_id}", "job_id": f"eq.{job_id}"},
            headers=self._headers(bearer_token),
        )
        _check_rest(response)

    async def close(self) -> None:
        await self.client.aclose()


def _parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _parse_date(value: str | None) -> date | None:
    if not value:
        return None
    return date.fromisoformat(value[:10])


def _row_to_saved_job(row: dict) -> SavedJobRecord:
    return SavedJobRecord(
        job_id=row["job_id"],
        job_title=row["job_title"],
        company=row.get("company") or "",
        location=row.get("location") or "",
        salary_range=row.get("salary_range") or "",
        deadline=_parse_date(row.get("deadline")),
        match_score=row.get("match_score"),
        status=row.get("status", "saved"),
        notes=row.get("notes") or "",
        updated_at=_parse_dt(row.get("updated_at")),
    )


def _check_rest(response: httpx.Response) -> None:
    if response.status_code in {401, 403}:
        raise HTTPException(401, "Session is unauthorized for this resource.")
    if response.status_code >= 400:
        raise HTTPException(502, "Workspace storage request failed.")


def make_workspace(settings: Settings) -> WorkspaceStore | None:
    if not settings.supabase_url.strip() or not settings.supabase_publishable_key.get_secret_value().strip():
        return None
    return SupabaseWorkspace(settings)
