"""Verify installed launchers and document worker lifecycle after layout changes."""

import asyncio
from pathlib import Path
import subprocess
import sys

from fastapi import HTTPException
import pytest

from backend.app import extract_process
from backend.config import Settings


def test_old_provider_environment_name_is_preserved(monkeypatch):
    monkeypatch.delenv("CV_PARSER_PROVIDER", raising=False)
    monkeypatch.setenv("PARSER_PROVIDER", "ollama")
    settings = Settings(_env_file=None)
    assert settings.parser_provider == "ollama"
    assert settings.google_api_key.get_secret_value() == ""
    assert settings.max_text_chars == 30_000


def test_installed_console_entry_point_and_module_launchers(tmp_path):
    launchers = [
        [sys.executable, "-m", "backend", "--help"],
        [sys.executable, "-m", "backend.main", "--help"],
    ]
    for command in launchers:
        result = subprocess.run(command, cwd=tmp_path, capture_output=True, text=True, timeout=15, check=True)
        assert "--host" in result.stdout and "--port" in result.stdout
    result = subprocess.run(
        [sys.executable, "-m", "scripts.prepare_model", "--help"],
        cwd=tmp_path,
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    assert "--revision" in result.stdout
    from importlib.metadata import distribution

    entry = next(e for e in distribution("recruitbd-ai").entry_points if e.name == "recruitbd-ai")
    assert callable(entry.load())


def test_extraction_timeout_kills_and_reaps_worker(monkeypatch):
    class Worker:
        returncode = None
        killed = False
        reaped = False

        async def communicate(self):
            await asyncio.Future()

        def kill(self):
            self.killed = True

        async def wait(self):
            self.reaped = True
            self.returncode = -1

    worker = Worker()
    arguments = []

    async def spawn(*args, **kwargs):
        arguments.extend(args)
        return worker

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)
    with pytest.raises(HTTPException, match="timed out") as error:
        asyncio.run(
            extract_process(Path("fixture.docx"), "docx", Settings(_env_file=None, extraction_timeout_seconds=1))
        )
    assert error.value.status_code == 422
    assert "backend.extraction" in arguments
    assert worker.killed and worker.reaped


def test_extraction_cancellation_also_reaps_worker(monkeypatch):
    started = None

    class Worker:
        returncode = None
        killed = False
        reaped = False

        async def communicate(self):
            started.set()
            await asyncio.Future()

        def kill(self):
            self.killed = True

        async def wait(self):
            self.reaped = True
            self.returncode = -1

    worker = Worker()

    async def spawn(*args, **kwargs):
        return worker

    monkeypatch.setattr(asyncio, "create_subprocess_exec", spawn)

    async def run():
        nonlocal started
        started = asyncio.Event()
        task = asyncio.create_task(extract_process(Path("fixture.docx"), "docx", Settings(_env_file=None)))
        await asyncio.wait_for(started.wait(), 1)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

    asyncio.run(run())
    assert worker.killed and worker.reaped
