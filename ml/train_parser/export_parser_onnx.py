"""Export a trained dual-head CV parser checkpoint to an INT8 quantized ONNX serving bundle."""

from __future__ import annotations

import argparse
from importlib.metadata import version
import json
from pathlib import Path
import shutil

from backend.encoding import file_sha256
from backend.local_parser import ONNXCVParser
from ml.train_parser.train_parser import build_dual_head_class


def export_parser_onnx(checkpoint_dir: Path, output_dir: Path, *, quantize_int8: bool = True) -> dict:
    if output_dir.exists():
        raise ValueError("Use a new directory when exporting a parser bundle; never overwrite a live bundle")

    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic

    cfg = json.loads((checkpoint_dir / "train_config.json").read_text(encoding="utf-8"))
    DualHeadCVParser = build_dual_head_class()
    model = DualHeadCVParser(cfg["base_model"], len(cfg["line_labels"]), len(cfg["ner_labels"]))
    model.load_state_dict(torch.load(checkpoint_dir / "weights.pt", map_location="cpu", weights_only=True))
    model.eval()

    output_dir.mkdir(parents=True)
    for fname in ("tokenizer.json", "tokenizer_config.json", "special_tokens_map.json"):
        src = checkpoint_dir / fname
        if src.is_file():
            shutil.copyfile(src, output_dir / fname)
    if not (output_dir / "tokenizer.json").is_file():
        raise FileNotFoundError("tokenizer.json is required for backend.local_parser.ONNXCVParser")

    max_len = int(cfg.get("max_length", 96))
    dummy_ids = torch.ones((1, max_len), dtype=torch.long)
    dummy_mask = torch.ones((1, max_len), dtype=torch.long)
    fp32_path = output_dir / "parser_fp32.onnx"

    export_kwargs = dict(
        input_names=["input_ids", "attention_mask"],
        output_names=["line_logits", "token_logits"],
        dynamic_axes={
            "input_ids": {0: "batch", 1: "sequence"},
            "attention_mask": {0: "batch", 1: "sequence"},
            "line_logits": {0: "batch"},
            "token_logits": {0: "batch", 1: "sequence"},
        },
        opset_version=17,
    )
    with torch.no_grad():
        try:
            torch.onnx.export(model, (dummy_ids, dummy_mask), str(fp32_path), dynamo=False, **export_kwargs)
        except TypeError:
            torch.onnx.export(model, (dummy_ids, dummy_mask), str(fp32_path), **export_kwargs)

    if quantize_int8:
        model_file = "parser_quantized.onnx"
        quantize_dynamic(str(fp32_path), str(output_dir / model_file), weight_type=QuantType.QUInt8)
        fp32_path.unlink()
    else:
        model_file = "parser.onnx"
        shutil.move(str(fp32_path), str(output_dir / model_file))

    digests = {
        p.relative_to(output_dir).as_posix(): file_sha256(p) for p in sorted(output_dir.rglob("*")) if p.is_file()
    }
    manifest = {
        "model_file": model_file,
        "base_model": cfg["base_model"],
        "max_length": max_len,
        "line_labels": cfg["line_labels"],
        "ner_labels": cfg["ner_labels"],
        "onnxruntime_version": version("onnxruntime"),
        "tokenizers_version": version("tokenizers"),
        "metrics": cfg.get("best_metrics", {}),
        "files": digests,
    }
    (output_dir / "parser_bundle.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Smoke-test through production ONNXCVParser.
    parser = ONNXCVParser(output_dir)
    cv, conf = parser.parse_with_confidence(
        "Tanvir Ahmed\nDhaka\nSkills: Python, FastAPI\nSoftware Engineer at FinTech BD (2022-01 - Present)\nBSc CSE, BUET, 2021"
    )
    return {
        "model_file": model_file,
        "size_mb": round((output_dir / model_file).stat().st_size / (1024 * 1024), 2),
        "smoke_confidence": conf,
        "smoke_skills": cv.skills,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Export trained dual-head CV parser to INT8 ONNX bundle.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, default=Path("backend/models/parser"))
    parser.add_argument("--no-quantize", action="store_true")
    args = parser.parse_args()
    print(json.dumps(export_parser_onnx(args.checkpoint, args.output, quantize_int8=not args.no_quantize), indent=2))


if __name__ == "__main__":
    main()
