import hashlib
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

from fastapi.testclient import TestClient
import pytest

from backend.app import create_app
from backend.config import Settings
from scripts import parser_release as release

SHA = "a" * 40


def bundle(folder):
    hashes = {}
    for name in release.PAYLOAD:
        payload = name.encode()
        (folder / name).write_bytes(payload)
        hashes[name] = hashlib.sha256(payload).hexdigest()
    data = json.dumps({"model_file": release.MODEL, "files": hashes}).encode()
    (folder / release.MANIFEST).write_bytes(data)
    return hashlib.sha256(data).hexdigest()


def test_publisher_only_stages_verified_files(tmp_path, monkeypatch, capsys):
    hub = pytest.importorskip("huggingface_hub")
    digest = bundle(tmp_path)
    (tmp_path / "private.pdf").write_bytes(b"ignored")
    monkeypatch.setattr(release, "LocalCVParserEngine", Mock())
    api = Mock()
    monkeypatch.setattr(hub, "HfApi", Mock(return_value=api))
    release.publish(tmp_path, "example/parser", False)
    api.create_repo.assert_not_called()
    api.model_info.return_value.private = False
    with pytest.raises(ValueError, match="public"):
        release.publish(tmp_path, "example/parser", True)
    api.upload_folder.assert_not_called()

    def upload(**kwargs):
        assert {p.name for p in Path(kwargs["folder_path"]).iterdir()} == set(release.FILES)
        return SimpleNamespace(oid=SHA)

    api.model_info.return_value.private = True
    api.upload_folder.side_effect = upload
    release.publish(tmp_path, "example/parser", True)
    assert f"PARSER_RELEASE={SHA}:{digest}" in capsys.readouterr().out


def test_release_checks_manifest_and_payload(tmp_path):
    digest = bundle(tmp_path)
    with pytest.raises(ValueError, match="manifest checksum"):
        release.verify(tmp_path, "0" * 64)
    (tmp_path / "tokenizer.json").write_bytes(b"changed")
    with pytest.raises(ValueError, match="checksum mismatch"):
        release.verify(tmp_path, digest)


@pytest.mark.parametrize("failure", ["bad_pin", "denied", "corrupt", "invalid_onnx"])
def test_failed_release_preserves_hybrid_rules(tmp_path, monkeypatch, failure):
    # Even when the default directory contains a broken bundle, fallback must bypass it.
    digest = bundle(tmp_path)
    monkeypatch.setenv("PARSER_RELEASE", "main" if failure == "bad_pin" else f"{SHA}:{digest}")

    def download(repo, revision, folder):
        if failure == "denied":
            raise PermissionError
        bundle(folder)
        if failure == "corrupt":
            (folder / release.MODEL).write_bytes(b"bad")

    fetch = Mock(side_effect=download)
    monkeypatch.setattr(release, "download", fetch)
    settings = Settings(_env_file=None, parser_provider="hybrid", parser_model_dir=tmp_path)
    parser = release.space_parser(settings)
    assert parser.mode == "hybrid(local-rules)"
    assert not hasattr(parser, "model_revision")
    assert fetch.call_count == int(failure != "bad_pin")


def test_cached_release_reports_active_revision(tmp_path, monkeypatch, store, encoder):
    hub = pytest.importorskip("huggingface_hub")
    digest = bundle(tmp_path)
    monkeypatch.setenv("PARSER_RELEASE", f"{SHA}:{digest}")

    def cached(**kwargs):
        assert kwargs["revision"] == SHA and kwargs["local_files_only"]
        return tmp_path / kwargs["filename"]

    monkeypatch.setattr(hub, "hf_hub_download", cached)
    monkeypatch.setattr("backend.local_parser.ONNXCVParser", Mock())
    monkeypatch.setattr("backend.local_parser.LocalCVParserEngine.parse_with_confidence", Mock())
    settings = Settings(_env_file=None, parser_provider="hybrid", index_dir=store.root)
    app = create_app(settings, parser_factory=release.space_parser, encoder_factory=lambda *_: encoder)
    with TestClient(app) as client:
        health = client.get("/health").json()
        assert health["parser_mode"] == "hybrid(local-onnx)"
        assert health["parser_model_revision"] == SHA


def test_no_pin_keeps_local_configuration(monkeypatch):
    monkeypatch.delenv("PARSER_RELEASE", raising=False)
    factory = Mock()
    monkeypatch.setattr(release, "make_parser", factory)
    settings = Settings(_env_file=None)
    release.space_parser(settings)
    factory.assert_called_once_with(settings)
