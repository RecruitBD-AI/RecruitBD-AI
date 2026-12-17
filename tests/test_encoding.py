from types import SimpleNamespace

import numpy as np
import pytest

from backend.encoding import ONNXEncoder, cv_text, unit
from backend.schemas import CV, EncoderSpec


def test_chunks_are_bounded_and_unit_normalized():
    encoder = object.__new__(ONNXEncoder)
    encoder.spec = EncoderSpec(model_name="fixture", fingerprint="fixture", dimension=2, token_window=8, max_chunks=2)
    encoder.tokenizer = SimpleNamespace(
        encode=lambda text, **kwargs: (
            SimpleNamespace(ids=list(range(24)))
            if text == "long fixture"
            else SimpleNamespace(ids=[1, 2], attention_mask=[1, 1], type_ids=[0, 0])
        ),
        decode=lambda ids: str(ids),
        enable_truncation=lambda **kwargs: None,
        no_truncation=lambda: None,
    )
    calls = []

    def run(outputs, inputs):
        assert set(inputs) == {"input_ids", "attention_mask"}
        calls.append(inputs)
        vector = [2, 0] if len(calls) == 1 else [0, 3]
        return [np.array([[vector, vector]], dtype=np.float32)]

    encoder.inputs = {"input_ids", "attention_mask"}
    encoder.session = SimpleNamespace(run=run)
    vector, truncated = encoder.encode("long fixture")
    assert truncated and len(calls) == 2
    assert np.allclose(vector, unit(np.array([1, 1])))


@pytest.mark.parametrize(
    "output",
    [
        pytest.param([], id="sequence-output"),
        pytest.param({"embeddings": []}, id="map-output"),
        pytest.param(np.ones((1, 2), dtype=np.float32), id="pooled-output"),
        pytest.param(np.ones((1, 2, 3), dtype=np.float32), id="wrong-dimension"),
    ],
)
def test_encoder_rejects_outputs_that_are_not_dense_token_embeddings(output):
    encoder = object.__new__(ONNXEncoder)
    encoder.spec = EncoderSpec(model_name="fixture", fingerprint="fixture", dimension=2)
    encoded = SimpleNamespace(ids=[1, 2], attention_mask=[1, 1], type_ids=[0, 0])
    encoder.tokenizer = SimpleNamespace(
        encode=lambda text, **kwargs: encoded,
        decode=lambda ids: "fixture",
        enable_truncation=lambda **kwargs: None,
        no_truncation=lambda: None,
    )
    encoder.inputs = {"input_ids", "attention_mask"}
    encoder.session = SimpleNamespace(run=lambda outputs, inputs: [output])
    with pytest.raises(ValueError, match="token embeddings"):
        encoder.encode("fixture")


def test_semantic_text_excludes_contact_and_institution():
    cv = CV(
        name="Secret Name",
        email="private@example.test",
        skills=["Python"],
        education=[{"degree": "BSc CSE", "institution": "Prestige College"}],
    )
    text = cv_text(cv)
    assert "Python" in text and "BSc CSE" in text
    assert all(value not in text for value in (cv.name, cv.email, "Prestige College"))


def test_installed_fastembed_catalog_matches_adapter():
    from fastembed import TextEmbedding
    from scripts.prepare_model import MODEL

    spec = next(m for m in TextEmbedding.list_supported_models() if m["model"] == MODEL)
    assert spec["dim"] == 384
    assert spec["sources"]["hf"] and spec["model_file"].endswith(".onnx")
