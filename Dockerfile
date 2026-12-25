# syntax=docker/dockerfile:1
FROM ghcr.io/astral-sh/uv:0.14.0-python3.12-trixie-slim

ENV PYTHONUNBUFFERED=1 \
    UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    FASTEMBED_CACHE_PATH=/app/.models \
    PATH=/app/.venv/bin:$PATH

RUN useradd --create-home --uid 10001 app && install --directory --owner app /app /app/runs
WORKDIR /app
USER app

COPY --chown=app pyproject.toml uv.lock ./
RUN uv sync --locked --no-dev --no-install-project --no-cache

COPY --chown=app src ./src
RUN uv sync --locked --no-dev --no-cache \
    && python -m voice_agent.retrieval.embedding

COPY --chown=app kb ./kb
COPY --chown=app workflows ./workflows
COPY --chown=app web ./web

CMD ["python", "-m", "voice_agent.main", "start"]
