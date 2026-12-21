FROM python:3.12-slim
COPY --from=ghcr.io/astral-sh/uv:0.13.1 /uv /uvx /bin/

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    UV_PYTHON_DOWNLOADS=never \
    PYTHONUNBUFFERED=1

WORKDIR /app

COPY pyproject.toml uv.lock ./
RUN uv sync --locked --no-install-project --no-dev

COPY src ./src
COPY profiling ./profiling

ENV PATH="/app/.venv/bin:$PATH" \
    PROFILE_DIR=/app/output/profile \
    PROFILE_REPEATS=5

RUN mkdir -p data output
VOLUME ["/app/data", "/app/output"]

CMD ["python", "profiling/profile_train.py"]
