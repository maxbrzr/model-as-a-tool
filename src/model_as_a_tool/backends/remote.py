"""Backends that call model workers (one container per foundation model) over HTTP.

Configure with ``MAT_WORKERS``, e.g.::

    MAT_WORKERS="chronos2=http://chronos2:8100,toto2=http://toto2:8100,tirex2=http://tirex2:8100"

A remote backend replaces an in-process backend of the same name.
"""

from __future__ import annotations

import json
import os
import time
import urllib.error
import urllib.request

import numpy as np

from .base import ForecastBackend, register


def _http(url: str, payload: dict | None = None, timeout: float = 300) -> dict:
    data = None if payload is None else json.dumps(payload).encode()
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"},
                                 method="GET" if payload is None else "POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - URL from operator config
            return json.loads(r.read())
    except urllib.error.HTTPError as exc:
        try:
            msg = json.loads(exc.read()).get("error", str(exc))
        except Exception:  # noqa: BLE001
            msg = str(exc)
        raise RuntimeError(f"worker error: {msg}") from None


class RemoteBackend(ForecastBackend):
    family = "foundation"

    def __init__(self, name: str, url: str):
        self.name, self.url = name, url.rstrip("/")
        self._info: dict | None = None
        self._info_t = 0.0
        self.description = f"Foundation model served by a worker at {self.url}"
        self.max_context = int(os.environ.get("MAT_WORKER_MAX_CONTEXT", "8192"))

    def info(self) -> dict:
        if self._info is None or time.time() - self._info_t > 30:
            self._info, self._info_t = _http(f"{self.url}/info", timeout=5), time.time()
        return self._info

    def available(self):
        try:
            i = self.info()
        except Exception as exc:  # noqa: BLE001
            return False, f"worker unreachable: {exc}"
        self.license = i.get("license", "")
        self.commercial_use = bool(i.get("commercial_use", False))
        self.supports_covariates = bool(i.get("past_covariates"))
        self.supports_embed = bool(i.get("embeddings"))
        self.description = f"{i.get('model_id')} ({self.license}) via worker. {i.get('note') or ''}".strip()
        return True, "ok"

    def predict(self, context, horizon, quantiles, season_length=None, past_covariates=None,
                future_covariates=None):
        payload = {"context": np.nan_to_num(np.asarray(context, dtype=float), nan=float(np.nanmean(context)))
                   .tolist(), "horizon": int(horizon), "quantiles": list(quantiles)}
        if past_covariates:
            payload["past_covariates"] = {k: np.asarray(v, dtype=float).tolist() for k, v in past_covariates.items()}
        if future_covariates:
            payload["future_covariates"] = {k: np.asarray(v, dtype=float).tolist()
                                            for k, v in future_covariates.items()}
        out = _http(f"{self.url}/predict", payload)
        self.last_meta = {"clamped_quantiles": out.get("clamped_quantiles", []),
                          "covariates_used": out.get("covariates_used", []), "seconds": out.get("seconds")}
        return np.asarray(out["values"], dtype=float)

    def embed(self, windows: list[np.ndarray]) -> np.ndarray:
        out = _http(f"{self.url}/embed", {"windows": [np.asarray(w, dtype=float).tolist() for w in windows]})
        return np.asarray(out["embeddings"], dtype=float)


def register_from_env() -> None:
    for item in filter(None, os.environ.get("MAT_WORKERS", "").split(",")):
        name, _, url = item.partition("=")
        if name and url:
            register(RemoteBackend(name.strip(), url.strip()))
