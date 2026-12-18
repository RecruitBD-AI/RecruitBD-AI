"""Bootstrap local RecruitBD backend (.env, embedding model, and job index snapshot)."""

import argparse
import asyncio
import csv
from datetime import datetime, timezone
from pathlib import Path
import re
import shutil
import uuid

from backend.encoding import ONNXEncoder
from backend.indexer import build_snapshot, normalize_rows
from backend.normalization import bd_today
from backend.scraper import scrape
from backend.snapshots import IndexStore
from scripts.prepare_model import prepare_model

DEFAULT_MODEL_REVISION = "faf4aa4225822f3bc6376869cb1164e8e3feedd0"
DEFAULT_MODEL_DIR = Path("backend/models/embedding")
DEFAULT_CSV = Path("backend/data/jobs.csv")
DEFAULT_INDEX_DIR = Path("backend/index")
DEFAULT_ENV_FILE = Path(".env")
DEFAULT_ENV_EXAMPLE = Path(".env.example")
DEFAULT_LIMIT = 200
BUILD_ID_RE = re.compile(r"^[a-zA-Z0-9_-]{1,80}$")


def ensure_env_file(env_file: Path, env_example: Path) -> bool:
    """Copy .env.example to .env when absent, preserving any existing .env."""
    if env_file.exists():
        print(f"Keeping existing {env_file}")
        return False
    if env_example.is_file():
        shutil.copyfile(env_example, env_file)
        print(f"Created {env_file} from {env_example} (offline local defaults; no API key required)")
        return True
    return False


def ensure_model(model_dir: Path, revision: str, force: bool = False, prepare_fn=prepare_model) -> bool:
    """Prepare the pinned embedding model bundle unless already present."""
    if (model_dir / "bundle.json").is_file() and not force:
        print(f"Keeping existing model bundle at {model_dir}")
        return False
    if force and model_dir.exists():
        shutil.rmtree(model_dir)
    elif model_dir.exists():
        raise ValueError(f"Model directory {model_dir} exists without bundle.json; remove it or pass --force-model")
    prepare_fn(revision, model_dir)
    print(f"Prepared embedding model at {model_dir}")
    return True


def ensure_jobs_csv(csv_path: Path, limit: int, skip_scrape: bool = False, scrape_fn=scrape) -> Path:
    """Scrape active jobs into csv_path or reuse an existing CSV when --skip-scrape is set."""
    if skip_scrape:
        if not csv_path.is_file():
            raise FileNotFoundError(f"CSV not found at {csv_path}; run without --skip-scrape first")
        print(f"Reusing existing jobs CSV at {csv_path}")
        return csv_path
    scope = f"up to {limit}" if limit > 0 else "all"
    print(f"Scraping {scope} active jobs into {csv_path}...", flush=True)
    asyncio.run(scrape_fn(csv_path, limit=limit if limit > 0 else None))
    return csv_path


def build_and_activate_snapshot(
    csv_path: Path,
    model_dir: Path,
    index_dir: Path,
    build_id: str | None = None,
    encoder_factory=ONNXEncoder,
) -> tuple[str, int]:
    """Build a verified index snapshot from csv_path and atomically activate it."""
    print(f"Normalizing jobs from {csv_path}...", flush=True)
    with csv_path.open(encoding="utf-8", newline="") as f:
        rows = list(csv.DictReader(f))
    jobs, _stats = normalize_rows(rows, bd_today())
    if not jobs:
        raise ValueError("No active valid jobs found in CSV")
    if build_id is not None:
        if not BUILD_ID_RE.fullmatch(build_id):
            raise ValueError(f"Invalid build_id {build_id!r}; must match {BUILD_ID_RE.pattern}")
        resolved_id = build_id
    else:
        resolved_id = datetime.now(timezone.utc).strftime("local-%Y%m%dT%H%M%SZ")
        if (index_dir / "snapshots" / resolved_id).exists():
            resolved_id = f"{resolved_id}-{uuid.uuid4().hex[:6]}"
    snapshot_dir = index_dir / "snapshots" / resolved_id
    print(f"Normalized {len(jobs)} active jobs; loading embedding model from {model_dir}...", flush=True)
    encoder = encoder_factory(model_dir)
    build_snapshot(jobs, encoder, snapshot_dir, resolved_id)
    print(f"Activating snapshot {resolved_id}...", flush=True)
    store = IndexStore(index_dir, encoder.spec)
    store.activate(snapshot_dir)
    store.cleanup(keep=2)
    return resolved_id, len(jobs)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Bootstrap local RecruitBD backend (.env, embedding model, and job index snapshot)."
    )
    parser.add_argument("--revision", default=DEFAULT_MODEL_REVISION)
    parser.add_argument("--limit", type=int, default=DEFAULT_LIMIT, help="Max active jobs to scrape; pass 0 for all")
    parser.add_argument("--csv", type=Path, default=DEFAULT_CSV)
    parser.add_argument("--skip-scrape", action="store_true")
    parser.add_argument("--model-dir", type=Path, default=DEFAULT_MODEL_DIR)
    parser.add_argument("--index-dir", type=Path, default=DEFAULT_INDEX_DIR)
    parser.add_argument("--env-file", type=Path, default=DEFAULT_ENV_FILE)
    parser.add_argument("--env-example", type=Path, default=DEFAULT_ENV_EXAMPLE)
    parser.add_argument("--build-id", default=None)
    parser.add_argument("--force-model", action="store_true")
    args = parser.parse_args()

    ensure_env_file(args.env_file, args.env_example)
    ensure_model(args.model_dir, args.revision, force=args.force_model)
    csv_path = ensure_jobs_csv(args.csv, args.limit, skip_scrape=args.skip_scrape)
    build_id, job_count = build_and_activate_snapshot(
        csv_path,
        args.model_dir,
        args.index_dir,
        build_id=args.build_id,
    )
    print(f"Ready: snapshot {build_id} ({job_count} jobs). Start the API with: uv run --locked recruitbd-ai")


if __name__ == "__main__":
    main()
