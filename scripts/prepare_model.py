"""Resolve an immutable model revision and create a checksummed serving bundle."""

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil

from backend.encoding import ONNXEncoder, file_sha256
from backend.schemas import EncoderSpec

MODEL = "sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"


def prepare_model(revision: str, output: Path) -> dict[str, str]:
    """Resolve a pinned model revision, copy its serving files, and verify the ONNX bundle."""
    if output.exists():
        raise ValueError("Use a new directory when preparing a model; never overwrite a live bundle")
    from fastembed import TextEmbedding
    from huggingface_hub import HfApi, snapshot_download

    description = next(m for m in TextEmbedding.list_supported_models() if m["model"] == MODEL)
    source = description["sources"]["hf"]
    if not source:
        raise ValueError("This adapter requires a Hugging Face model source")
    resolved = HfApi().model_info(source, revision=revision).sha
    files = [
        description["model_file"],
        "tokenizer.json",
        "config.json",
        "tokenizer_config.json",
        "special_tokens_map.json",
    ]
    files += description.get("additional_files", [])
    folder = Path(snapshot_download(repo_id=source, revision=resolved, allow_patterns=files))
    output.mkdir(parents=True)
    for relative in dict.fromkeys(files):
        origin = folder / relative
        if not origin.is_file():
            if relative in {description["model_file"], "tokenizer.json"}:
                raise FileNotFoundError(relative)
            continue
        destination = output / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(origin, destination)
    digests = {p.relative_to(output).as_posix(): file_sha256(p) for p in sorted(output.rglob("*")) if p.is_file()}
    fingerprint = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()
    spec = EncoderSpec(model_name=MODEL, fingerprint=fingerprint, dimension=384)
    manifest = {
        "model_file": description["model_file"],
        "onnxruntime_version": version("onnxruntime"),
        "tokenizers_version": version("tokenizers"),
        "source_repo": source,
        "source_revision": resolved,
        "fastembed_version": version("fastembed"),
        "encoder": spec.model_dump(),
        "files": digests,
    }
    (output / "bundle.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    encoder = ONNXEncoder(output)
    vector, _ = encoder.encode("Python developer with Django experience")
    if vector.shape != (384,):
        raise ValueError("Model smoke test failed")
    return {"source_revision": resolved, "fingerprint": fingerprint}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--revision", required=True, help="main for first setup; then pin the reported commit SHA")
    parser.add_argument("--output", type=Path, default=Path("backend/models/embedding"))
    args = parser.parse_args()
    result = prepare_model(args.revision, args.output)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
