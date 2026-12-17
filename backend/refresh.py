import asyncio
import hashlib
import logging
from pathlib import Path
import tempfile
from urllib.parse import urlparse
import zipfile

import httpx

from .config import Settings
from .encoding import file_sha256
from .limits import run_blocking
from .schemas import SnapshotPointer
from .snapshots import IndexStore

log = logging.getLogger(__name__)


def allowed_url(url: str, hosts: tuple[str, ...]) -> None:
    parsed = urlparse(url)
    if parsed.scheme != "https" or parsed.hostname not in hosts or parsed.username or parsed.password:
        raise ValueError("Snapshot URL must use HTTPS and an allowed host")


async def download(client: httpx.AsyncClient, url: str, hosts: tuple[str, ...], path: Path, max_bytes: int) -> str:
    digest = hashlib.sha256()
    for _ in range(6):
        allowed_url(url, hosts)
        async with client.stream("GET", url) as response:
            if response.is_redirect:
                url = str(response.url.join(response.headers["location"]))
                continue
            response.raise_for_status()
            count = 0
            with path.open("wb") as f:
                async for chunk in response.aiter_bytes():
                    count += len(chunk)
                    if count > max_bytes:
                        raise ValueError("Snapshot download exceeded its limit")
                    f.write(chunk)
                    digest.update(chunk)
            return digest.hexdigest()
    raise ValueError("Too many snapshot redirects")


def unpack(archive: Path, directory: Path) -> None:
    directory.mkdir()
    with zipfile.ZipFile(archive) as bundle:
        members = bundle.infolist()
        if len(members) != 3 or {m.filename for m in members} != {"manifest.json", "jobs.json", "embeddings.npy"}:
            raise ValueError("Unexpected snapshot archive entries")
        if sum(m.file_size for m in members) > 64 * 1024 * 1024:
            raise ValueError("Expanded snapshot too large")
        for member in members:
            if member.is_dir() or member.flag_bits & 1 or (member.external_attr >> 16) & 0o170000 == 0o120000:
                raise ValueError("Invalid archive entry")
            count = 0
            with bundle.open(member) as source, (directory / member.filename).open("wb") as target:
                while chunk := source.read(1024 * 1024):
                    count += len(chunk)
                    if count > member.file_size:
                        raise ValueError("Invalid expanded file size")
                    target.write(chunk)


async def refresh_once(store: IndexStore, settings: Settings) -> bool:
    if not settings.snapshot_pointer_url:
        return False
    root = store.root
    root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="download-", dir=root) as scratch:
        scratch = Path(scratch)
        async with httpx.AsyncClient(timeout=60, follow_redirects=False) as client:
            async with asyncio.timeout(120):
                pointer_file = scratch / "pointer.json"
                await download(client, settings.snapshot_pointer_url, settings.snapshot_hosts, pointer_file, 16_384)
                pointer = SnapshotPointer.model_validate_json(pointer_file.read_text(encoding="utf-8"))
                if store.health(settings.max_index_age_hours)["version"] == pointer.build_id:
                    return False
                archive = scratch / "snapshot.zip"
                digest = await download(client, pointer.url, settings.snapshot_hosts, archive, pointer.bytes)
                if digest != pointer.sha256 or archive.stat().st_size != pointer.bytes:
                    raise ValueError("Snapshot archive checksum or size mismatch")
        incoming = scratch / "unpacked"
        await run_blocking(unpack, archive, incoming)
        # Validate before moving files into the live snapshot tree.
        from .snapshots import load_snapshot

        candidate = await run_blocking(load_snapshot, incoming, store.expected)
        try:
            if candidate.manifest.build_id != pointer.build_id:
                raise ValueError("Snapshot build ID mismatch")
        finally:
            candidate.close()
            del candidate
        destination = root / "snapshots" / pointer.build_id
        destination.parent.mkdir(parents=True, exist_ok=True)
        if destination.exists():
            # Rollback and an interrupted activation can revisit an immutable build.
            # Reuse only identical files; never replace data held by existing readers.
            if destination.is_symlink() or not destination.is_dir():
                raise ValueError("Snapshot build ID conflicts with an existing path")
            for name in ("manifest.json", "jobs.json", "embeddings.npy"):
                retained = destination / name
                if (
                    retained.is_symlink()
                    or not retained.is_file()
                    or file_sha256(retained) != file_sha256(incoming / name)
                ):
                    raise ValueError("Snapshot build IDs are immutable; retained files differ")
        else:
            incoming.replace(destination)
        await run_blocking(store.activate, destination)
        await run_blocking(store.cleanup)
        return True


async def refresh_loop(store: IndexStore, settings: Settings) -> None:
    while True:
        try:
            changed = await refresh_once(store, settings)
            if changed:
                log.info("Activated a validated index snapshot")
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            log.warning("Index refresh failed; retaining last valid snapshot (%s)", type(exc).__name__)
        await asyncio.sleep(settings.refresh_seconds)
