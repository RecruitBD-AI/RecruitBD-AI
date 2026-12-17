"""Export a fine-tuned Sentence-Transformers checkpoint to an INT8 ONNX serving bundle for backend.encoding."""

from __future__ import annotations

import argparse
import hashlib
from importlib.metadata import version
import json
from pathlib import Path
import shutil

from backend.encoding import ONNXEncoder, file_sha256
from backend.schemas import EncoderSpec


def export_to_onnx_bundle(
    checkpoint_dir: Path,
    output_dir: Path,
    *,
    model_name: str,
    token_window: int = 256,
    query_prefix: str = "",
    passage_prefix: str = "",
    quantize_int8: bool = True,
) -> dict:
    if output_dir.exists():
        raise ValueError("Use a new directory when exporting a model bundle; never overwrite a live bundle")

    import torch
    from onnxruntime.quantization import QuantType, quantize_dynamic
    from transformers import AutoModel, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(str(checkpoint_dir))
    model = AutoModel.from_pretrained(str(checkpoint_dir))
    model.eval()

    output_dir.mkdir(parents=True)
    tokenizer.save_pretrained(str(output_dir))
    if not (output_dir / "tokenizer.json").is_file():
        raise FileNotFoundError("Fast tokenizer.json is required by backend.encoding.ONNXEncoder")

    dummy = tokenizer("Python developer in Dhaka", return_tensors="pt")
    input_names = [k for k in ("input_ids", "attention_mask", "token_type_ids") if k in dummy]
    dynamic_axes = {name: {0: "batch", 1: "sequence"} for name in input_names}
    dynamic_axes["last_hidden_state"] = {0: "batch", 1: "sequence"}

    fp32_path = output_dir / "model_fp32.onnx"
    with torch.no_grad():
        torch.onnx.export(
            model,
            tuple(dummy[name] for name in input_names),
            str(fp32_path),
            input_names=input_names,
            output_names=["last_hidden_state"],
            dynamic_axes=dynamic_axes,
            opset_version=17,
        )
        hidden_dim = int(model.config.hidden_size)

    if quantize_int8:
        model_file = "model_quantized.onnx"
        quantize_dynamic(str(fp32_path), str(output_dir / model_file), weight_type=QuantType.QUInt8)
        fp32_path.unlink()
    else:
        model_file = "model.onnx"
        shutil.move(str(fp32_path), str(output_dir / model_file))

    keep_files = {model_file, "tokenizer.json", "config.json", "tokenizer_config.json", "special_tokens_map.json"}
    for item in list(output_dir.iterdir()):
        if item.is_file() and item.name not in keep_files:
            item.unlink()

    digests = {
        p.relative_to(output_dir).as_posix(): file_sha256(p) for p in sorted(output_dir.rglob("*")) if p.is_file()
    }
    fingerprint = hashlib.sha256(json.dumps(digests, sort_keys=True).encode()).hexdigest()
    spec = EncoderSpec(
        model_name=model_name,
        fingerprint=fingerprint,
        dimension=hidden_dim,
        text_version="structured-v2",
        token_window=token_window,
        max_chunks=8,
        query_prefix=query_prefix,
        passage_prefix=passage_prefix,
    )
    manifest = {
        "model_file": model_file,
        "onnxruntime_version": version("onnxruntime"),
        "tokenizers_version": version("tokenizers"),
        "source_checkpoint": str(checkpoint_dir),
        "encoder": spec.model_dump(),
        "files": digests,
    }
    (output_dir / "bundle.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    # Smoke-test directly through the production ONNXEncoder class.
    encoder = ONNXEncoder(output_dir)
    vector, _ = encoder.encode("Python developer with FastAPI and PostgreSQL in Dhaka")
    if vector.shape != (hidden_dim,):
        raise ValueError("Exported ONNX bundle failed shape smoke test")
    return {"model_name": model_name, "dimension": hidden_dim, "fingerprint": fingerprint, "model_file": model_file}


def main() -> None:
    parser = argparse.ArgumentParser(description="Export fine-tuned bi-encoder to INT8 ONNX serving bundle.")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--model-name", default="recruitbd/multilingual-e5-small-bd-v1")
    parser.add_argument("--token-window", type=int, default=256)
    parser.add_argument("--query-prefix", default="query: ")
    parser.add_argument("--passage-prefix", default="passage: ")
    parser.add_argument("--no-quantize", action="store_true")
    args = parser.parse_args()
    result = export_to_onnx_bundle(
        args.checkpoint,
        args.output,
        model_name=args.model_name,
        token_window=args.token_window,
        query_prefix=args.query_prefix,
        passage_prefix=args.passage_prefix,
        quantize_int8=not args.no_quantize,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
