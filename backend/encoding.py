import gc
import hashlib
import json
from pathlib import Path
from typing import Protocol

import numpy as np

from .schemas import CV, EncoderSpec, Job


def file_sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


class Encoder(Protocol):
    spec: EncoderSpec

    def encode(self, text: str) -> tuple[np.ndarray, bool]: ...


def unit(vector: np.ndarray) -> np.ndarray:
    vector = np.asarray(vector, dtype=np.float32)
    norm = float(np.linalg.norm(vector))
    if not np.isfinite(vector).all() or norm < 1e-8:
        raise ValueError("Invalid embedding")
    return vector / norm


class ONNXEncoder:
    def __init__(self, directory: Path, threads: int = 2):
        manifest = json.loads((directory / "bundle.json").read_text(encoding="utf-8"))
        for relative, expected in manifest["files"].items():
            path = directory / relative
            if not path.resolve().is_relative_to(directory.resolve()) or path.is_symlink():
                raise ValueError("Invalid model bundle path")
            if file_sha256(path) != expected:
                raise ValueError("Model bundle checksum mismatch")
        from importlib.metadata import version

        if any(
            version(package) != manifest[key]
            for package, key in (("onnxruntime", "onnxruntime_version"), ("tokenizers", "tokenizers_version"))
        ):
            raise ValueError("Use the same locked ONNX Runtime and tokenizer versions in CI and serving")
        self.spec = EncoderSpec.model_validate(manifest["encoder"])
        fingerprint = hashlib.sha256(json.dumps(manifest["files"], sort_keys=True).encode()).hexdigest()
        if fingerprint != self.spec.fingerprint:
            raise ValueError("Model fingerprint mismatch")
        import onnxruntime as ort
        from tokenizers import Tokenizer

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.enable_mem_pattern = False
        options.enable_mem_reuse = True
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_DISABLE_ALL
        options.add_session_config_entry("session.set_denormal_as_zero", "1")
        model_file = manifest["model_file"]
        if model_file not in manifest["files"]:
            raise ValueError("The ONNX file must be covered by the bundle checksum")
        self.session = ort.InferenceSession(
            str(directory / model_file), sess_options=options, providers=["CPUExecutionProvider"]
        )
        gc.collect()
        self.inputs = {item.name for item in self.session.get_inputs()}
        if not {"input_ids", "attention_mask"} <= self.inputs or not self.inputs <= {
            "input_ids",
            "attention_mask",
            "token_type_ids",
        }:
            raise ValueError("This adapter requires a supported mean-pooling text encoder")
        self.tokenizer = Tokenizer.from_file(str(directory / "tokenizer.json"))
        self.tokenizer.no_truncation()
        self.tokenizer.no_padding()

    def encode(self, text: str, *, is_query: bool = True) -> tuple[np.ndarray, bool]:
        prefix = self.spec.query_prefix if is_query else self.spec.passage_prefix
        ids = self.tokenizer.encode(text, add_special_tokens=False).ids
        window = self.spec.token_window
        limit = window * self.spec.max_chunks
        chunks = [prefix + self.tokenizer.decode(ids[i : i + window]) for i in range(0, min(len(ids), limit), window)]
        if not chunks:
            raise ValueError("No semantic text to embed")
        vectors = []
        max_len = min(512, max(128, window + 32))
        self.tokenizer.enable_truncation(max_length=max_len)
        try:
            for chunk in chunks:
                encoded = self.tokenizer.encode(chunk)
                values = {
                    "input_ids": np.asarray([encoded.ids], dtype=np.int64),
                    "attention_mask": np.asarray([encoded.attention_mask], dtype=np.int64),
                    "token_type_ids": np.asarray([encoded.type_ids], dtype=np.int64),
                }
                output = self.session.run(None, {name: values[name] for name in self.inputs})[0]
                if not isinstance(output, np.ndarray):
                    raise ValueError("This adapter requires dense token embeddings for mean pooling")
                if output.ndim != 3 or output.shape[0] != 1 or output.shape[2] != self.spec.dimension:
                    raise ValueError("This adapter requires token embeddings for mean pooling")
                mask = values["attention_mask"][:, :, None]
                pooled = (output * mask).sum(axis=1) / np.maximum(mask.sum(axis=1), 1)
                vectors.append(unit(pooled[0]))
        finally:
            self.tokenizer.no_truncation()
        return unit(np.mean(vectors, axis=0)), len(ids) > limit


def cv_text(cv: CV) -> str:
    # Exclude names, contact details, and institution prestige from semantic ranking.
    parts = ["Skills: " + ", ".join(cv.skills), cv.summary]
    for entry in cv.experience:
        parts.append(f"{entry.type}: {entry.title}. {entry.description}. Technologies: {', '.join(entry.tech)}")
    parts += [f"Education: {e.degree}" for e in cv.education]
    return "\n".join(p for p in parts if p.strip())


def job_text(job: Job) -> str:
    return f"Role: {job.job_title}\nSkills: {', '.join(job.skills)}\n{job.description}\nEducation: {job.education_requirements}"
