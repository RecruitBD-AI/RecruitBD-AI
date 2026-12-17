import asyncio
from datetime import date
import zipfile

import httpx
import pytest

from backend.encoding import file_sha256
from backend.indexer import build_snapshot, normalize_rows, package_snapshot
from backend.matching import BM25, match
from backend.refresh import refresh_once, unpack
from backend.schemas import CV, MatchRequest, Preferences, SnapshotPointer
from backend.snapshots import load_snapshot


def test_indexer_deduplicates_filters_and_retains_unknowns():
    row = {"job_id": "1", "job_title": "Developer", "deadline": "Oct 10, 2026", "skills_required": "Python"}
    jobs, stats = normalize_rows(
        [row, row, {**row, "job_id": "2", "deadline": "Jan 1, 2020"}, {**row, "job_id": "3", "deadline": "invalid"}],
        date(2026, 10, 2),
    )
    assert len(jobs) == 1 and stats["duplicates"] == 1 and stats["expired"] == 1 and stats["invalid"] == 1
    assert jobs[0].required_years is None


def test_manifest_rejects_tampered_files(store, encoder):
    directory = store.root / "snapshots" / "v1"
    with (directory / "jobs.json").open("ab") as f:
        f.write(b" ")
    with pytest.raises(ValueError, match="checksum|size"):
        load_snapshot(directory, encoder.spec)


def test_incompatible_encoder_is_rejected(store, encoder):
    other = encoder.spec.model_copy(update={"fingerprint": "different"})
    with pytest.raises(ValueError, match="encoder"):
        load_snapshot(store.root / "snapshots" / "v1", other)


def test_snapshot_switch_keeps_existing_readers(store, encoder, job):
    next_dir = store.root / "snapshots" / "v2"
    build_snapshot([job.model_copy(update={"job_id": "202"})], encoder, next_dir, "v2")
    with store.read() as old:
        store.activate(next_dir)
        with store.read() as current:
            assert current.jobs[0].job_id == "202"
        assert old.jobs[0].job_id == "101"
        store.cleanup(keep=0)
        assert old.directory.exists()


def test_real_match_envelope_and_counts(store, encoder):
    with store.read() as snapshot:
        result = match(MatchRequest(cv=CV(skills=["Python"], location="ঢাকা")), snapshot, encoder)
    assert result.total_indexed == 1 and result.total_eligible == 1
    assert result.matches[0].matched_skills == ["python"]
    assert result.matches[0].breakdown["location_match"] == 100


def test_bm25_recovers_exact_skill_terms():
    index = BM25(["Python Django backend", "Accounting finance", "Python marketing"])
    assert index.search("Django").argmax() == 0
    assert index.search("অপরিচিত").sum() == 0


def test_archive_path_traversal_is_rejected(tmp_path):
    archive = tmp_path / "bad.zip"
    with zipfile.ZipFile(archive, "w") as bundle:
        bundle.writestr("../escape", b"bad")
    with pytest.raises(ValueError):
        unpack(archive, tmp_path / "unpacked")


def test_remote_refresh_validates_and_activates(store, encoder, job, tmp_path, monkeypatch):
    from backend.config import Settings
    from backend import refresh

    directory = build_snapshot([job], encoder, tmp_path / "new", "v2")
    archive = tmp_path / "new.zip"
    package_snapshot(directory, archive)
    pointer = SnapshotPointer(
        build_id="v2",
        url="https://trusted.test/snapshot.zip",
        sha256=file_sha256(archive),
        bytes=archive.stat().st_size,
    )

    def transport(request):
        return httpx.Response(
            200,
            content=pointer.model_dump_json().encode() if request.url.path == "/latest.json" else archive.read_bytes(),
        )

    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        refresh.httpx, "AsyncClient", lambda **kwargs: client_class(transport=httpx.MockTransport(transport), **kwargs)
    )
    settings = Settings(
        index_dir=store.root, snapshot_pointer_url="https://trusted.test/latest.json", snapshot_hosts=("trusted.test",)
    )
    assert asyncio.run(refresh_once(store, settings))
    assert store.health(48)["version"] == "v2"
    assert not asyncio.run(refresh_once(store, settings))


def test_bad_refresh_keeps_previous_snapshot(store, tmp_path, monkeypatch):
    from backend.config import Settings
    from backend import refresh

    pointer = SnapshotPointer(build_id="v2", url="https://trusted.test/snapshot.zip", sha256="0" * 64, bytes=3)

    def transport(request):
        return httpx.Response(
            200, content=pointer.model_dump_json().encode() if request.url.path == "/latest.json" else b"bad"
        )

    client_class = httpx.AsyncClient
    monkeypatch.setattr(
        refresh.httpx, "AsyncClient", lambda **kwargs: client_class(transport=httpx.MockTransport(transport), **kwargs)
    )
    settings = Settings(
        index_dir=store.root, snapshot_pointer_url="https://trusted.test/latest.json", snapshot_hosts=("trusted.test",)
    )
    with pytest.raises(ValueError, match="checksum"):
        asyncio.run(refresh_once(store, settings))
    assert store.health(48)["version"] == "v1"


@pytest.mark.parametrize("rollback", [False, True])
def test_refresh_reuses_identical_retained_build(store, encoder, job, tmp_path, monkeypatch, rollback):
    from backend.config import Settings
    from backend import refresh

    retained = build_snapshot([job], encoder, store.root / "snapshots" / "v2", "v2")
    if rollback:
        store.activate(retained)
        retained = store.root / "snapshots" / "v1"
    archive = tmp_path / "retained.zip"
    package_snapshot(retained, archive)
    hashes = {path.name: file_sha256(path) for path in retained.iterdir()}
    pointer = SnapshotPointer(
        build_id=retained.name,
        url="https://trusted.test/snapshot.zip",
        sha256=file_sha256(archive),
        bytes=archive.stat().st_size,
    )
    client_class = httpx.AsyncClient
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            content=pointer.model_dump_json().encode() if request.url.path == "/latest.json" else archive.read_bytes(),
        )
    )
    monkeypatch.setattr(refresh.httpx, "AsyncClient", lambda **kwargs: client_class(transport=transport, **kwargs))
    settings = Settings(
        index_dir=store.root, snapshot_pointer_url="https://trusted.test/latest.json", snapshot_hosts=("trusted.test",)
    )
    with store.read() as old:
        old_version = old.manifest.build_id
        assert asyncio.run(refresh_once(store, settings))
        assert old.manifest.build_id == old_version
        assert old.embeddings[0, 0] == 1
    assert store.health(48)["version"] == retained.name
    assert (store.root / "current.txt").read_text() == retained.name
    assert {path.name: file_sha256(path) for path in retained.iterdir()} == hashes


def test_refresh_rejects_reusing_build_id_with_different_files(store, encoder, job, tmp_path, monkeypatch):
    from backend.config import Settings
    from backend import refresh

    retained = build_snapshot([job], encoder, store.root / "snapshots" / "v2", "v2")
    original_hash = file_sha256(retained / "manifest.json")
    different = build_snapshot([job.model_copy(update={"job_id": "202"})], encoder, tmp_path / "different", "v2")
    archive = tmp_path / "different.zip"
    package_snapshot(different, archive)
    pointer = SnapshotPointer(
        build_id="v2",
        url="https://trusted.test/snapshot.zip",
        sha256=file_sha256(archive),
        bytes=archive.stat().st_size,
    )
    client_class = httpx.AsyncClient
    transport = httpx.MockTransport(
        lambda request: httpx.Response(
            200,
            content=pointer.model_dump_json().encode() if request.url.path == "/latest.json" else archive.read_bytes(),
        )
    )
    monkeypatch.setattr(refresh.httpx, "AsyncClient", lambda **kwargs: client_class(transport=transport, **kwargs))
    settings = Settings(
        index_dir=store.root, snapshot_pointer_url="https://trusted.test/latest.json", snapshot_hosts=("trusted.test",)
    )
    with pytest.raises(ValueError, match="immutable"):
        asyncio.run(refresh_once(store, settings))
    assert store.health(48)["version"] == "v1"
    assert (store.root / "current.txt").read_text() == "v1"
    assert file_sha256(retained / "manifest.json") == original_hash


def test_unresolved_preference_retains_listing_and_reports_uncertainty(store, encoder):
    with store.read() as snapshot:
        result = match(
            MatchRequest(cv=CV(skills=["Python"]), preferences=Preferences(locations=["Dhaka", "Unknown place"])),
            snapshot,
            encoder,
        )
    assert result.total_eligible == 1
    assert any("filtering was skipped" in warning for warning in result.warnings)
    assert any("could not be verified" in warning for warning in result.matches[0].uncertainties)
