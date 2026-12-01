"""Model worker: serves one time-series foundation model over a small HTTP API.

Each model family runs in its own container (its own torch / numpy pins), selected
with ``WORKER_MODEL`` (chronos2, toto2, tirex2, timesfm25, timestral). The tool server
talks to workers through ``backends/remote.py``; nothing else depends on the model libs.

    GET  /info      model id, license, capabilities, native quantile levels
    POST /predict   {"context": [...], "horizon": 48, "quantiles": [0.1, 0.5, 0.9],
                     "past_covariates": {"name": [... len(context)]},
                     "future_covariates": {"name": [... horizon]}}
                    -> {"values": [[...] per quantile], "clamped_quantiles": [...],
                        "covariates_used": [...]}
    POST /embed     {"windows": [[...], ...]} -> {"embeddings": [[...], ...]}

    WORKER_MODEL=chronos2 python -m model_as_a_tool.worker.server --port 8100
"""

from __future__ import annotations

import argparse
import asyncio
import os
import time

import numpy as np
from starlette.applications import Starlette
from starlette.requests import Request
from starlette.responses import JSONResponse
from starlette.routing import Route

from .adapters import get_adapter

MAX_CONTEXT = int(os.environ.get("WORKER_MAX_CONTEXT", "8192"))
MAX_HORIZON = int(os.environ.get("WORKER_MAX_HORIZON", "2048"))

_adapter = None
_lock = asyncio.Lock()  # one inference at a time per worker; scale with replicas


def adapter():
    global _adapter
    if _adapter is None:
        _adapter = get_adapter(os.environ.get("WORKER_MODEL", "chronos2"))
    return _adapter


async def info(_: Request) -> JSONResponse:
    a = adapter()
    return JSONResponse(a.info())


def _arr(x, name, n=None) -> np.ndarray:
    a = np.asarray(x, dtype=np.float32)
    if a.ndim != 1:
        raise ValueError(f"{name} must be a 1-d list")
    if n is not None and len(a) != n:
        raise ValueError(f"{name} must have length {n}, got {len(a)}")
    return a


async def predict(request: Request) -> JSONResponse:
    try:
        body = await request.json()
        ctx = _arr(body["context"], "context")[-MAX_CONTEXT:]
        h = int(body["horizon"])
        if not 1 <= h <= MAX_HORIZON:
            raise ValueError(f"horizon must be in 1..{MAX_HORIZON}")
        q = [float(v) for v in body.get("quantiles", [0.1, 0.5, 0.9])]
        past = {k: _arr(v, k)[-len(ctx):] for k, v in (body.get("past_covariates") or {}).items()}
        future = {k: _arr(v, k, h) for k, v in (body.get("future_covariates") or {}).items()}
        for k, v in past.items():
            if len(v) != len(ctx):
                raise ValueError(f"past covariate {k} must cover the context ({len(ctx)} points)")
        if set(future) - set(past):
            raise ValueError("every future covariate also needs its past values in past_covariates")
    except (KeyError, ValueError, TypeError) as exc:
        return JSONResponse({"error": str(exc)}, status_code=400)
    t0 = time.perf_counter()
    try:
        async with _lock:
            values, clamped, used = await asyncio.to_thread(adapter().predict, ctx, h, q, past, future)
    except Exception as exc:  # noqa: BLE001 - report model failures to the caller
        return JSONResponse({"error": f"{type(exc).__name__}: {str(exc)[:500]}"}, status_code=500)
    return JSONResponse({"values": np.asarray(values, dtype=float).tolist(), "quantiles": q,
                         "clamped_quantiles": clamped, "covariates_used": used,
                         "seconds": round(time.perf_counter() - t0, 3)})


async def embed(request: Request) -> JSONResponse:
    body = await request.json()
    a = adapter()
    if not a.supports_embed:
        return JSONResponse({"error": f"{a.name} does not provide embeddings"}, status_code=501)
    windows = [_arr(w, "window")[-MAX_CONTEXT:] for w in body.get("windows", [])]
    if not windows or len(windows) > 1024:
        return JSONResponse({"error": "send 1..1024 windows"}, status_code=400)
    async with _lock:
        emb = await asyncio.to_thread(a.embed, windows)
    return JSONResponse({"embeddings": np.asarray(emb, dtype=float).tolist()})


app = Starlette(routes=[Route("/info", info), Route("/predict", predict, methods=["POST"]),
                        Route("/embed", embed, methods=["POST"])])


def main() -> None:
    import uvicorn

    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=os.environ.get("WORKER_HOST", "0.0.0.0"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("WORKER_PORT", "8100")))
    args = ap.parse_args()
    if os.environ.get("WORKER_PRELOAD", "1") == "1":
        adapter().load()  # download weights / warm up before accepting traffic
    uvicorn.run(app, host=args.host, port=args.port, log_level="warning")


if __name__ == "__main__":
    main()
