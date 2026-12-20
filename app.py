"""Hugging Face Gradio Space entrypoint serving the RecruitBD-AI FastAPI backend."""

import os
from pathlib import Path
import shutil

os.environ["GRADIO_SSR_MODE"] = "false"
os.environ.setdefault("ORT_DISABLE_TELEMETRY", "1")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

import gradio as gr  # noqa: E402
import uvicorn  # noqa: E402

from backend.app import create_app  # noqa: E402
from scripts.parser_release import space_parser  # noqa: E402
from scripts.prepare_model import prepare_model  # noqa: E402

try:
    import spaces  # noqa: E402
except ImportError:

    class _SpacesStub:
        @staticmethod
        def GPU(**_kwargs):
            return lambda fn: fn

    spaces = _SpacesStub()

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


@spaces.GPU(duration=15)
def _zerogpu_health() -> str:
    return "ok"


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
    _hook_btn = gr.Button("_", visible=False)
    _hook_out = gr.Textbox(visible=False)
    _hook_btn.click(fn=_zerogpu_health, outputs=_hook_out)

# Prevent Gradio's Space wrapper from launching a second server on port 7860.
demo.launch = lambda *_args, **_kwargs: None

ensure_model_bundle()
app = gr.mount_gradio_app(create_app(parser_factory=space_parser), demo, path="/")


if __name__ == "__main__":
    uvicorn.run(
        app,
        host="0.0.0.0",
        port=int(os.getenv("PORT", "7860")),
        workers=1,
        limit_concurrency=16,
        timeout_keep_alive=5,
    )
