"""Hugging Face Gradio Space entrypoint serving the RecruitBD-AI FastAPI backend."""

import os
from pathlib import Path
import shutil

import gradio as gr
import uvicorn

from backend.app import create_app
from scripts.prepare_model import prepare_model

DEFAULT_MODEL_REVISION = "faf4aa4225822f3bc6376869cb1164e8e3feedd0"


def ensure_model_bundle() -> None:
    """Download and verify the pinned ONNX embedding bundle if it is not yet present."""
    model_dir = Path(os.getenv("MODEL_DIR", "backend/models/embedding"))
    if (model_dir / "bundle.json").is_file():
        return
    if model_dir.exists():
        shutil.rmtree(model_dir)
    revision = (os.getenv("MODEL_REVISION") or "").strip() or DEFAULT_MODEL_REVISION
    prepare_model(revision=revision, output=model_dir)


def build_app():
    """Configure runtime defaults, prepare the embedding model, and mount Gradio on FastAPI."""
    os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

    ensure_model_bundle()
    api = create_app()

    with gr.Blocks(title="RecruitBD-AI API") as demo:
        gr.Markdown(
            """
            # RecruitBD-AI API

            FastAPI backend for bilingual EN/BN CV parsing and Bangladesh job matching.

            - **Health**: `GET /health`
            - **Readiness**: `GET /readyz`
            - **API Docs**: `GET /docs`
            - **Parse CV**: `POST /parse-cv`
            - **Match Jobs**: `POST /match-jobs`
            """
        )

    return gr.mount_gradio_app(api, demo, path="/")


app = build_app()


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", "7860")),
        workers=1,
        limit_concurrency=16,
        timeout_keep_alive=5,
    )
