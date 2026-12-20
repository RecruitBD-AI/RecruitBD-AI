"""Publish and load the four-file MiniLM parser bundle for the Hugging Face Space."""

import argparse
import json
import logging
import os
from pathlib import Path
import re
import shutil
from tempfile import TemporaryDirectory

from backend.encoding import file_sha256
from backend.local_parser import LocalCVParserEngine
from backend.providers import make_parser

REPO = "AtifChy/RecruitBD-Parser"
MANIFEST = "parser_bundle.json"
MODEL = "parser_quantized.onnx"
PAYLOAD = (MODEL, "tokenizer.json", "tokenizer_config.json")
FILES = (MANIFEST, *PAYLOAD)


def verify(folder: Path, expected: str | None = None) -> str:
    for name in FILES:
        path = folder / name
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected regular file: {name}")
    manifest = folder / MANIFEST
    digest = file_sha256(manifest)
    if expected is not None and digest != expected:
        raise ValueError("Parser manifest checksum mismatch")
    data = json.loads(manifest.read_text(encoding="utf8"))
    if data["model_file"] != MODEL or set(data["files"]) != set(PAYLOAD):
        raise ValueError("Unexpected parser release contents")
    for name in PAYLOAD:
        if file_sha256(folder / name) != data["files"][name]:
            raise ValueError(f"Parser checksum mismatch: {name}")
    return digest


def publish(source: Path, repo: str, upload: bool) -> None:
    digest = verify(source)
    with TemporaryDirectory() as tmp:
        staged = Path(tmp)
        for name in FILES:
            shutil.copyfile(source / name, staged / name)
        verify(staged, digest)
        engine = LocalCVParserEngine(staged)
        engine.parse_with_confidence("Education\nBSc in Engineering, Example University, 2022")
        print(f"Verified {engine.mode} manifest SHA-256: {digest}")
        if not upload:
            return
        from huggingface_hub import HfApi

        api = HfApi(token=True)
        api.create_repo(repo_id=repo, repo_type="model", private=True, exist_ok=True)
        if not api.model_info(repo).private:
            raise ValueError("Refusing to publish to a public model repository")
        commit = api.upload_folder(
            repo_id=repo,
            repo_type="model",
            folder_path=staged,
            allow_patterns=list(FILES),
            commit_message=f"Release MiniLM parser {digest[:12]}",
        )
        print(f"PARSER_MODEL_REPO={repo}\nPARSER_RELEASE={commit.oid}:{digest}")


def download(repo: str, revision: str, directory: Path) -> None:
    from huggingface_hub import hf_hub_download
    from huggingface_hub.errors import LocalEntryNotFoundError

    token = os.getenv("PARSER_HF_TOKEN") or True
    for name in FILES:
        kwargs = dict(repo_id=repo, filename=name, revision=revision, token=token)
        try:
            cached = hf_hub_download(**kwargs, local_files_only=True)
        except LocalEntryNotFoundError:
            cached = hf_hub_download(**kwargs)
        # Hub cache entries can be symlinks. The runtime accepts only regular files.
        shutil.copyfile(cached, directory / name)


def space_parser(settings):
    release = os.getenv("PARSER_RELEASE", "").strip()
    if not release or settings.parser_provider not in {"local", "hybrid"}:
        return make_parser(settings)
    try:
        if not re.fullmatch(r"[0-9a-f]{40}:[0-9a-f]{64}", release):
            raise ValueError("Expected pinned commit and manifest digest")
        revision, digest = release.split(":")
        with TemporaryDirectory() as tmp:
            directory = Path(tmp)
            download(os.getenv("PARSER_MODEL_REPO", REPO), revision, directory)
            verify(directory, digest)
            # ONNX Runtime and the tokenizer load eagerly; the Hub retains the cache.
            parser = make_parser(settings.model_copy(update={"parser_model_dir": directory}))
            engine = parser.local if settings.parser_provider == "hybrid" else parser.engine
            engine.parse_with_confidence("Skills\nPython, SQL")
            parser.model_revision = revision
            return parser
    except Exception as exc:
        logging.getLogger(__name__).warning("Parser release unavailable (%s); using rules", type(exc).__name__)
        return make_parser(settings.model_copy(update={"parser_model_dir": None}))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--source", type=Path, default=Path("backend/models/parser"))
    cli.add_argument("--repo", default=REPO)
    cli.add_argument("--publish", action="store_true", help="Upload after local validation (default: validate only)")
    args = cli.parse_args()
    publish(args.source, args.repo, args.publish)
