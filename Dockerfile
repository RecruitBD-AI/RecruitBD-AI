FROM python:3.14-slim AS dependencies
WORKDIR /app
RUN pip install --no-cache-dir uv==0.13.16
COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project

FROM dependencies AS model-bundle
ARG MODEL_REVISION=faf4aa4225822f3bc6376869cb1164e8e3feedd0
COPY backend ./backend
COPY scripts ./scripts
COPY README.md ./README.md
RUN python -c "import re,sys; assert re.fullmatch('[a-f0-9]{40}', sys.argv[1]), 'Pass a pinned MODEL_REVISION build argument'" "$MODEL_REVISION" \
    && uv run --locked --no-dev --group index python -m scripts.prepare_model --revision "$MODEL_REVISION" --output /models/embedding

FROM dependencies AS serving-package
COPY backend ./backend
COPY scripts ./scripts
COPY README.md ./README.md
RUN uv sync --locked --no-dev

FROM python:3.14-slim AS runtime
WORKDIR /app
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    TOKENIZERS_PARALLELISM=false \
    OPENBLAS_NUM_THREADS=1 \
    OMP_NUM_THREADS=1 \
    EMBEDDING_THREADS=1 \
    MALLOC_ARENA_MAX=2 \
    ORT_DISABLE_TELEMETRY=1 \
    HF_HUB_OFFLINE=1 \
    MODEL_DIR=/app/models/embedding \
    INDEX_DIR=/app/index
COPY --from=serving-package /app/.venv /app/.venv
# .dockerignore excludes credentials and generated local environments.
COPY backend ./backend
COPY scripts ./scripts
COPY README.md ./README.md
COPY pyproject.toml uv.lock ./
COPY --from=model-bundle /models/embedding /app/models/embedding
RUN groupadd --gid 10001 recruitbd && useradd --uid 10001 --gid 10001 --no-create-home recruitbd \
    && mkdir -p /app/index && chown -R 10001:10001 /app/index
USER 10001:10001
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=3s --start-period=180s \
  CMD python -c "import os,urllib.request; urllib.request.urlopen('http://127.0.0.1:'+os.getenv('PORT','8000')+'/readyz', timeout=2)"
CMD ["sh", "-c", "exec uvicorn backend.app:create_app --factory --host 0.0.0.0 --port ${PORT:-8000} --workers 1 --limit-concurrency 16 --timeout-keep-alive 5"]
