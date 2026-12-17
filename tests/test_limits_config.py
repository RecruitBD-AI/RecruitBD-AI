import asyncio
import threading

import pytest

from backend.config import Settings
from backend.limits import run_blocking
from backend.normalization import employment_years
from backend.schemas import CV
from datetime import date


def test_cancelled_thread_is_joined_before_releasing_slot():
    entered, release = threading.Event(), threading.Event()

    def blocking():
        entered.set()
        release.wait(2)
        return 1

    async def check():
        task = asyncio.create_task(run_blocking(blocking))
        assert await asyncio.to_thread(entered.wait, 1)
        task.cancel()
        await asyncio.sleep(0.01)
        assert not task.done()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(check())


def test_environment_limits_and_secret_redaction(monkeypatch):
    monkeypatch.setenv("EMBEDDING_THREADS", "1")
    monkeypatch.setenv("GOOGLE_API_KEY", "a-test-secret")
    settings = Settings(_env_file=None)
    assert settings.embedding_threads == 1 and "a-test-secret" not in repr(settings)
    monkeypatch.setenv("EMBEDDING_THREADS", "10")
    with pytest.raises(ValueError):
        Settings(_env_file=None)


def test_dotenv_environment_and_explicit_override_precedence(tmp_path, monkeypatch):
    path = tmp_path / ".env"
    path.write_text("EMBEDDING_THREADS=1\nCV_PARSER_PROVIDER=ollama\nINDEX_REFRESH_SECONDS=120\n", encoding="utf-8")
    assert Settings(_env_file=path).embedding_threads == 1
    monkeypatch.setenv("EMBEDDING_THREADS", "2")
    monkeypatch.setenv("CV_PARSER_PROVIDER", "gemini")
    assert Settings(_env_file=path).embedding_threads == 2
    settings = Settings(_env_file=path, embedding_threads=1, parser_provider="ollama", refresh_seconds=240)
    assert settings.embedding_threads == 1 and settings.parser_provider == "ollama" and settings.refresh_seconds == 240


def test_settings_aliases_paths_sequences_and_secret_serialization(monkeypatch, tmp_path):
    monkeypatch.setenv("CORS_ORIGINS", "https://one.test, https://two.test")
    monkeypatch.setenv("SNAPSHOT_ALLOWED_HOSTS", '["storage.test", "cdn.test"]')
    monkeypatch.setenv("INDEX_DIR", str(tmp_path))
    monkeypatch.setenv("GOOGLE_API_KEY", "a-test-secret")
    monkeypatch.setenv("CV_PARSER_PROVIDER", " OLLAMA ")
    settings = Settings(_env_file=None)
    assert settings.index_dir == tmp_path and settings.parser_provider == "ollama"
    assert settings.cors_origins == ("https://one.test", "https://two.test")
    assert settings.snapshot_hosts == ("storage.test", "cdn.test")
    assert settings.google_api_key.get_secret_value() == "a-test-secret"
    assert "a-test-secret" not in settings.model_dump_json()


def test_settings_reject_unknown_dotenv_keys_and_invalid_updates(tmp_path):
    from pydantic import ValidationError

    path = tmp_path / ".env"
    path.write_text("EMBEDDING_THREDS=1\n", encoding="utf-8")
    with pytest.raises(ValidationError):
        Settings(_env_file=path)
    with pytest.raises(ValidationError):
        Settings(_env_file=None, extraction_timeout_seconds=-1)
    with pytest.raises(ValidationError):
        Settings(_env_file=None).embedding_threads = 1


def test_future_employment_and_year_only_end_are_uncertain():
    future = CV(experience=[{"type": "job", "start_date": "2030-01", "end_date": "2031-01"}])
    assert employment_years(future, date(2026, 10, 2))[0] is None
    imprecise = CV(experience=[{"type": "job", "start_date": "2023-01", "end_date": "2024"}])
    assert employment_years(imprecise, date(2026, 10, 2))[1]
