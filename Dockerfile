FROM ghcr.io/astral-sh/uv:0.13.13 AS uv
FROM python:3.15.3-slim

COPY --from=uv /uv /usr/local/bin/uv
WORKDIR /app
ENV UV_PYTHON_DOWNLOADS=never UV_LINK_MODE=copy PATH="/app/.venv/bin:${PATH}"
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --locked --no-dev --no-install-project
COPY src ./src
RUN uv sync --locked --no-dev --no-editable
CMD ["crew", "serve", "--host", "0.0.0.0"]
