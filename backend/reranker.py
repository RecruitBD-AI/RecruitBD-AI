"""Lightweight ONNX Runtime Learning-to-Rank reranker (<1 MB, ~1-2 ms per 200 candidates)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Protocol

import numpy as np

from .encoding import file_sha256
from .features import FEATURE_NAMES


class Reranker(Protocol):
    def score_batch(self, features: np.ndarray) -> np.ndarray: ...


class ONNXReranker:
    def __init__(self, directory: Path, threads: int = 2):
        meta_path = directory / "ranker_meta.json"
        model_path = directory / "ranker.onnx"
        if not meta_path.is_file() or not model_path.is_file():
            raise FileNotFoundError("ranker.onnx and ranker_meta.json are required")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        if tuple(meta.get("feature_names", ())) != FEATURE_NAMES:
            raise ValueError("Reranker feature schema does not match runtime FEATURE_NAMES")
        if model_path.is_symlink() or file_sha256(model_path) != meta.get("sha256"):
            raise ValueError("Reranker checksum mismatch")
        self.scale = float(meta.get("calibration_scale", 1.0))
        self.bias = float(meta.get("calibration_bias", 0.0))
        self.version = str(meta.get("version", "ltr-v2"))

        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.enable_cpu_mem_arena = False
        options.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(model_path), sess_options=options, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name

    def score_batch(self, features: np.ndarray) -> np.ndarray:
        matrix = np.asarray(features, dtype=np.float32)
        if matrix.ndim != 2 or matrix.shape[1] != len(FEATURE_NAMES):
            raise ValueError(f"Expected (N, {len(FEATURE_NAMES)}) feature matrix")
        if len(matrix) == 0:
            return np.zeros((0,), dtype=np.float32)
        raw = np.asarray(self.session.run(None, {self.input_name: matrix})[0], dtype=np.float64).reshape(-1)
        logits = np.clip(self.scale * raw + self.bias, -20.0, 20.0)
        calibrated = 100.0 / (1.0 + np.exp(-logits))
        return np.clip(calibrated, 0.0, 100.0).astype(np.float32)
