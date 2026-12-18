import csv
from datetime import date, timedelta
import subprocess
import sys

import pytest

from backend.snapshots import IndexStore
from scripts.setup_local import (
    build_and_activate_snapshot,
    ensure_env_file,
    ensure_jobs_csv,
    ensure_model,
)


def test_ensure_env_file_copies_and_preserves_existing(tmp_path):
    env_example = tmp_path / ".env.example"
    env_example.write_text("CV_PARSER_PROVIDER=local\n", encoding="utf-8")
    env_file = tmp_path / ".env"

    assert ensure_env_file(env_file, env_example) is True
    assert env_file.read_text(encoding="utf-8") == "CV_PARSER_PROVIDER=local\n"

    env_file.write_text("CV_PARSER_PROVIDER=hybrid\n", encoding="utf-8")
    assert ensure_env_file(env_file, env_example) is False
    assert env_file.read_text(encoding="utf-8") == "CV_PARSER_PROVIDER=hybrid\n"


def test_ensure_model_behavior(tmp_path):
    calls = []

    def fake_prepare(revision, output):
        calls.append((revision, output))
        output.mkdir(parents=True, exist_ok=True)
        (output / "bundle.json").write_text("{}", encoding="utf-8")

    model_dir = tmp_path / "embedding"
    assert ensure_model(model_dir, "rev1", prepare_fn=fake_prepare) is True
    assert calls == [("rev1", model_dir)]

    # Existing valid bundle skips preparation
    assert ensure_model(model_dir, "rev1", prepare_fn=fake_prepare) is False
    assert len(calls) == 1

    # Partial directory without bundle.json fails unless force=True
    partial_dir = tmp_path / "partial"
    partial_dir.mkdir()
    (partial_dir / "stale.txt").write_text("x", encoding="utf-8")
    with pytest.raises(ValueError, match="bundle.json"):
        ensure_model(partial_dir, "rev2", force=False, prepare_fn=fake_prepare)

    assert ensure_model(partial_dir, "rev2", force=True, prepare_fn=fake_prepare) is True
    assert not (partial_dir / "stale.txt").exists()
    assert (partial_dir / "bundle.json").is_file()


def test_ensure_jobs_csv_skip_and_limits(tmp_path):
    csv_path = tmp_path / "jobs.csv"
    with pytest.raises(FileNotFoundError):
        ensure_jobs_csv(csv_path, limit=200, skip_scrape=True)

    csv_path.write_text("job_id,job_title,deadline\n", encoding="utf-8")
    assert ensure_jobs_csv(csv_path, limit=200, skip_scrape=True) == csv_path

    recorded = []

    async def fake_scrape(output, limit=None):
        recorded.append((output, limit))
        output.write_text("job_id,job_title,deadline\n", encoding="utf-8")

    ensure_jobs_csv(csv_path, limit=50, skip_scrape=False, scrape_fn=fake_scrape)
    ensure_jobs_csv(csv_path, limit=0, skip_scrape=False, scrape_fn=fake_scrape)
    assert recorded == [(csv_path, 50), (csv_path, None)]


def test_build_and_activate_snapshot_and_rejects_bad_id(tmp_path, encoder):
    csv_path = tmp_path / "jobs.csv"
    future_deadline = (date.today() + timedelta(days=30)).isoformat()
    with csv_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["job_id", "job_title", "deadline", "skills_required", "location"],
        )
        writer.writeheader()
        writer.writerow(
            {
                "job_id": "101",
                "job_title": "Python Engineer",
                "deadline": future_deadline,
                "skills_required": "Python, FastAPI",
                "location": "Dhaka",
            }
        )

    index_dir = tmp_path / "index"
    model_dir = tmp_path / "model"

    with pytest.raises(ValueError, match="build_id"):
        build_and_activate_snapshot(
            csv_path,
            model_dir,
            index_dir,
            build_id="../bad",
            encoder_factory=lambda _dir: encoder,
        )

    build_id, count = build_and_activate_snapshot(
        csv_path,
        model_dir,
        index_dir,
        encoder_factory=lambda _dir: encoder,
    )
    assert count == 1
    assert build_id.startswith("local-")
    assert (index_dir / "current.txt").read_text(encoding="utf-8") == build_id

    reloaded = IndexStore(index_dir, encoder.spec)
    reloaded.initialize()
    assert reloaded.health(48)["jobs_indexed"] == 1


def test_setup_local_cli_help():
    result = subprocess.run(
        [sys.executable, "-m", "scripts.setup_local", "--help"],
        capture_output=True,
        text=True,
        timeout=15,
        check=True,
    )
    assert "--skip-scrape" in result.stdout
    assert "--limit" in result.stdout
