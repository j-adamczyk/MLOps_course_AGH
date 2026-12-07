# Search API image. Build it from the lab09 directory:
#   docker build --platform linux/amd64 -f app/Dockerfile -t arxiv-search .
# The model and the index are not in the image: the container downloads them when it starts.

# Build stage: install the app dependencies from uv.lock
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim AS builder

WORKDIR /app
COPY pyproject.toml uv.lock ./
# only the app dependencies, without the dev group (index building, load testing)
RUN uv sync --frozen --no-dev --no-install-project

# Runtime stage
FROM python:3.12-slim-bookworm

# a regular user, the Hugging Face cache goes to its home directory
RUN useradd --create-home app
WORKDIR /app

COPY --from=builder /app/.venv /app/.venv
COPY app/main.py ./

ARG APP_VERSION=dev
# HF_HUB_DISABLE_XET: tasks that start together download the model in seconds, not minutes;
# HF_HUB_DISABLE_PROGRESS_BARS: no progress bars in CloudWatch Logs
ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_XET=1 \
    HF_HUB_DISABLE_PROGRESS_BARS=1 \
    APP_VERSION=$APP_VERSION

USER app
EXPOSE 8000
# our own JSON logs replace the uvicorn access log; keep idle connections open longer than
# the load balancer does (60 s), so it never sends a request into a connection uvicorn is closing
CMD ["uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log", "--timeout-keep-alive", "65"]
