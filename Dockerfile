FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim
WORKDIR /app
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project
COPY src ./src
COPY kb ./kb
COPY data ./data
RUN uv sync --frozen --no-dev
USER nobody
EXPOSE 8000
CMD ["/app/.venv/bin/uvicorn", "triage.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8000"]
