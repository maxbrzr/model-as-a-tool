"""Forecasting backend interface and registry.

A backend turns a 1-D context array (plus optional covariates) into quantile forecasts.
In-process backends cover classical models; foundation models run in their own worker
containers and are reached through ``remote.RemoteBackend``. Every tool (forecast,
backtest, anomaly bands, similarity) picks up registered backends automatically.
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod

import numpy as np


class ForecastBackend(ABC):
    name: str = ""
    family: str = ""  # "baseline" | "classical" | "foundation"
    description: str = ""
    license: str = ""
    commercial_use: bool = True
    supports_covariates: bool = False
    supports_embed: bool = False
    supports_forecast: bool = True
    supports_reconstruct: bool = False  # rebuild hidden values of a window (moment, tspulse)
    supports_tabular: bool = False  # regression / classification on tables (tabpfn)
    max_context: int = 10_000
    last_meta: dict = {}

    def available(self) -> tuple[bool, str]:
        return True, "ok"

    @abstractmethod
    def predict(self, context: np.ndarray, horizon: int, quantiles: list[float],
                season_length: int | None = None, past_covariates: dict | None = None,
                future_covariates: dict | None = None) -> np.ndarray:
        """Return an array of shape (len(quantiles), horizon).

        past_covariates: {name: array(len(context))}; future_covariates: {name: array(horizon)}
        (the future part of known-ahead covariates whose past is in past_covariates).
        Backends without covariate support ignore them and report that in ``last_meta``.
        """

    def embed(self, windows: list[np.ndarray]) -> np.ndarray:
        raise NotImplementedError(f"{self.name} does not provide embeddings")


_REGISTRY: dict[str, ForecastBackend] = {}


def register(backend: ForecastBackend) -> ForecastBackend:
    _REGISTRY[backend.name] = backend
    return backend


def allow_restricted() -> bool:
    """MAT_ALLOW_RESTRICTED=0 hides models whose license restricts commercial use."""
    return os.environ.get("MAT_ALLOW_RESTRICTED", "1") != "0"


def _usable(b: ForecastBackend) -> tuple[bool, str]:
    ok, why = b.available()
    if ok and not b.commercial_use and not allow_restricted():
        return False, f"license {b.license} restricts commercial use (MAT_ALLOW_RESTRICTED=0)"
    return ok, why


AUTO_ORDER = [m.strip() for m in os.environ.get("MAT_AUTO_ORDER", "chronos2,tirex2,toto2,timesfm25,timestral,ets")
              .split(",") if m.strip()]


def get_backend(name: str) -> ForecastBackend:
    if name == "auto":
        for candidate in AUTO_ORDER:
            b = _REGISTRY.get(candidate)
            if b and b.supports_forecast and _usable(b)[0]:
                return b
        name = "ets"
    if name not in _REGISTRY:
        raise KeyError(f"Unknown model {name!r}; available: {list(_REGISTRY)}")
    b = _REGISTRY[name]
    ok, why = _usable(b)
    if not ok:
        raise RuntimeError(f"Model {name!r} is not available here: {why}")
    return b


def find_backend(capability: str, model: str | None = None) -> ForecastBackend:
    """A usable backend with a capability ('reconstruct', 'tabular', 'embed'), by name or the first one."""
    attr = f"supports_{capability}"
    names = [model] if model else list(_REGISTRY)
    for n in names:
        b = _REGISTRY.get(n)
        if b is None:
            raise KeyError(f"Unknown model {n!r}; available: {list(_REGISTRY)}")
        ok, why = _usable(b)
        if ok and getattr(b, attr, False):
            return b
        if model:
            raise RuntimeError(f"Model {n!r} cannot {capability} here" + ("" if ok else f": {why}"))
    raise RuntimeError(f"No running model worker can {capability}; start one (see list_models)")


def list_backends() -> list[dict]:
    out = []
    for b in _REGISTRY.values():
        ok, why = _usable(b)
        out.append({"model": b.name, "family": b.family, "available": ok, "note": None if ok else why,
                    "license": b.license, "commercial_use": b.commercial_use,
                    "covariates": b.supports_covariates, "embeddings": b.supports_embed,
                    "forecast": b.supports_forecast, "reconstruct": b.supports_reconstruct,
                    "tabular": b.supports_tabular,
                    "description": b.description})
    return out


def sort_quantiles(q: np.ndarray) -> np.ndarray:
    """Enforce non-crossing quantiles along axis 0."""
    return np.sort(q, axis=0)
