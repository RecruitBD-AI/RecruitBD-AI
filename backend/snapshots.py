"""Validate immutable snapshots and switch readers only after a complete load."""

from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import threading
from typing import Iterator
from contextlib import contextmanager

import numpy as np

from .encoding import file_sha256
from .schemas import EncoderSpec, Job, Manifest

MAX_METADATA_BYTES = 16 * 1024 * 1024
FILES = {"jobs.json", "embeddings.npy"}


@dataclass
class Snapshot:
    manifest: Manifest
    jobs: tuple[Job, ...]
    embeddings: np.ndarray
    lexical: object
    directory: Path

    def close(self) -> None:
        """Only close a validation-only snapshot; active readers own their mapping."""
        mapping = getattr(self.embeddings, "_mmap", None)
        if mapping is not None:
            mapping.close()


def load_snapshot(directory: Path, expected: EncoderSpec) -> Snapshot:
    manifest_path = directory / "manifest.json"
    if manifest_path.stat().st_size > 16_384:
        raise ValueError("Manifest too large")
    manifest = Manifest.model_validate_json(manifest_path.read_text(encoding="utf-8"))
    if manifest.encoder != expected or set(manifest.files) != FILES:
        raise ValueError("Snapshot encoder or files do not match the runtime")
    if manifest.built_at.tzinfo is None or manifest.built_at > datetime.now(timezone.utc):
        raise ValueError("Invalid snapshot build time")
    for name, digest in manifest.files.items():
        path = directory / name
        if path.is_symlink() or path.stat().st_size != digest.bytes or file_sha256(path) != digest.sha256:
            raise ValueError("Snapshot file checksum or size mismatch")
    if (directory / "jobs.json").stat().st_size > MAX_METADATA_BYTES:
        raise ValueError("Metadata too large")
    from pydantic import TypeAdapter

    jobs = tuple(TypeAdapter(list[Job]).validate_json((directory / "jobs.json").read_bytes()))
    if len(jobs) != manifest.jobs_count or len({j.job_id for j in jobs}) != len(jobs):
        raise ValueError("Snapshot row count or job IDs are invalid")
    embeddings = np.load(directory / "embeddings.npy", mmap_mode="r", allow_pickle=False)
    try:
        if embeddings.dtype != np.float32 or embeddings.shape != (len(jobs), expected.dimension):
            raise ValueError("Embedding dtype or shape mismatch")
        for offset in range(0, len(jobs), 512):
            block = embeddings[offset : offset + 512]
            if not np.isfinite(block).all() or not np.allclose(np.linalg.norm(block, axis=1), 1.0, atol=0.002):
                raise ValueError("Embeddings must be finite unit vectors")
        from .matching import BM25

        lexical = BM25([f"{j.job_title} {j.job_title} {' '.join(j.skills)} {j.description}" for j in jobs])
        return Snapshot(manifest, jobs, embeddings, lexical, directory)
    except Exception:
        embeddings._mmap.close()
        raise


class IndexStore:
    def __init__(self, root: Path, expected: EncoderSpec):
        self.root, self.expected = root, expected
        self._lock = threading.RLock()
        self._snapshot: Snapshot | None = None
        self._readers: dict[str, int] = {}

    def initialize(self) -> None:
        build_id = (self.root / "current.txt").read_text(encoding="utf-8").strip()
        import re

        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,80}", build_id):
            raise ValueError("Invalid current snapshot pointer")
        self.activate(self.root / "snapshots" / build_id)

    @contextmanager
    def read(self) -> Iterator[Snapshot]:
        with self._lock:
            snapshot = self._snapshot
            if snapshot is None:
                raise LookupError("Index unavailable")
            build_id = snapshot.manifest.build_id
            self._readers[build_id] = self._readers.get(build_id, 0) + 1
        try:
            yield snapshot
        finally:
            with self._lock:
                self._readers[build_id] -= 1
                if not self._readers[build_id]:
                    del self._readers[build_id]

    def activate(self, directory: Path) -> None:
        candidate = load_snapshot(directory, self.expected)
        self.root.mkdir(parents=True, exist_ok=True)
        pointer = self.root / "current.txt.tmp"
        pointer.write_text(candidate.manifest.build_id, encoding="utf-8")
        pointer.replace(self.root / "current.txt")
        with self._lock:
            self._snapshot = candidate

    def health(self, max_age_hours: int) -> dict:
        with self._lock:
            if self._snapshot is None:
                return {"available": False, "fresh": False, "jobs_indexed": 0, "version": None}
            manifest = self._snapshot.manifest
            age = (datetime.now(timezone.utc) - manifest.built_at).total_seconds() / 3600
            return {
                "available": True,
                "fresh": age <= max_age_hours,
                "jobs_indexed": manifest.jobs_count,
                "version": manifest.build_id,
                "age_hours": round(age, 2),
            }

    def cleanup(self, keep: int = 2) -> None:
        import shutil

        root = self.root / "snapshots"
        with self._lock:
            protected = set(self._readers)
            if self._snapshot:
                protected.add(self._snapshot.manifest.build_id)
            candidates = sorted(
                (p for p in root.iterdir() if p.is_dir() and not p.name.startswith(".")),
                key=lambda p: p.stat().st_mtime,
                reverse=True,
            )
            protected.update(p.name for p in candidates[:keep])
            for directory in candidates:
                if directory.name not in protected and not directory.is_symlink():
                    try:
                        shutil.rmtree(directory)
                    except OSError:
                        pass  # Windows can retain a mapped file briefly; retry on next refresh.
