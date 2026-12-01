# Tool server image: core tools + MCP over streamable HTTP on :8000/mcp.
#   EXTRAS=plot       light CPU image, classical models only (default)
#   EXTRAS=plot,tsfm  adds time-series foundation models (torch, ~2 GB larger)
FROM python:3.12-slim

COPY --from=ghcr.io/astral-sh/uv:0.7.9 /uv /usr/local/bin/uv
ARG EXTRAS=plot
ENV UV_COMPILE_BYTECODE=1 UV_LINK_MODE=copy UV_PROJECT_ENVIRONMENT=/opt/venv \
    PATH=/opt/venv/bin:$PATH \
    MAT_DATA_DIR=/data MAT_RESULTS_DIR=/results HF_HOME=/cache/hf

WORKDIR /app
COPY pyproject.toml uv.lock* README.md ./
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-install-project --no-dev $(printf -- '--extra %s ' $(echo "$EXTRAS" | tr ',' ' '))
COPY src ./src
RUN --mount=type=cache,target=/root/.cache/uv \
    uv sync --no-dev $(printf -- '--extra %s ' $(echo "$EXTRAS" | tr ',' ' '))

RUN useradd -m -u 1000 mat && mkdir -p /data /results /cache && chown -R mat /results /cache
USER mat
EXPOSE 8000
CMD ["mat-mcp", "--http", "--host", "0.0.0.0", "--port", "8000"]
