# Model worker: one time-series foundation model per image, CPU torch by default.
#   docker build -f docker/worker.Dockerfile --build-arg WORKER_MODEL=tirex2 -t model-as-a-tool/worker-tirex2 .
# moment needs --build-arg PYTHON_VERSION=3.11 (momentfm pins numpy 1.25).
# Each model library pins its own torch/numpy, so they never share an environment.
ARG PYTHON_VERSION=3.12
FROM python:${PYTHON_VERSION}-slim

ARG WORKER_MODEL=chronos2
ARG TORCH_INDEX=https://download.pytorch.org/whl/cpu
COPY --from=ghcr.io/astral-sh/uv:0.7.9 /uv /usr/local/bin/uv
RUN apt-get update && apt-get install -y --no-install-recommends git && rm -rf /var/lib/apt/lists/*

# TORCHDYNAMO_DISABLE: no torch.compile on CPU (needs a C++ toolchain, little gain)
ENV VIRTUAL_ENV=/opt/venv PATH=/opt/venv/bin:$PATH HF_HOME=/cache/hf UV_LINK_MODE=copy \
    WORKER_MODEL=${WORKER_MODEL} WORKER_PORT=8100 \
    TORCHDYNAMO_DISABLE=1
RUN uv venv /opt/venv
# Model library (pinned per family; edit here to upgrade one model without touching the others)
RUN --mount=type=cache,target=/root/.cache/uv \
    case "$WORKER_MODEL" in \
      chronos2)  PKGS="chronos-forecasting==2.3.2" ;; \
      tirex2)    PKGS="tirex-2==0.5.0" ;; \
      toto2)     PKGS="toto-2==2.0.0" ;; \
      timesfm25) PKGS="timesfm[torch]==3.0.2" ;; \
      timestral) PKGS="git+https://github.com/mistralai/timestral.git@a534bdbd244d64f3d9d743f46c7bf6fc330ed4ff" ;; \
      tabpfn)    PKGS="tabpfn==2.0.9" ;; \
      moment)    PKGS="momentfm==0.1.4" ;; \
      tspulse)   PKGS="granite-tsfm==0.3.12" ;; \
      *) echo "unknown WORKER_MODEL $WORKER_MODEL" && exit 1 ;; \
    esac && \
    uv pip install --extra-index-url "$TORCH_INDEX" --index-strategy unsafe-best-match $PKGS starlette uvicorn

# Only the worker module of this project (no tool-server dependencies)
WORKDIR /app
COPY src/model_as_a_tool/__init__.py src/model_as_a_tool/
COPY src/model_as_a_tool/worker src/model_as_a_tool/worker
ENV PYTHONPATH=/app/src

RUN useradd -m -u 1000 worker && mkdir -p /cache && chown worker /cache
USER worker
EXPOSE 8100
HEALTHCHECK --interval=15s --start-period=300s CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8100/info', timeout=3)"
CMD ["python", "-m", "model_as_a_tool.worker.server"]
