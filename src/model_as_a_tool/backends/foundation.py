"""Time-series foundation model backends (optional ``tsfm`` extra).

Models load lazily on first use and stay in memory. Set ``MAT_DEVICE``
(``cpu``/``cuda``/``mps``) to choose the device; default ``cpu``.
"""

from __future__ import annotations

import importlib.util
import os

import numpy as np

from .base import ForecastBackend, register, sort_quantiles


class Chronos2(ForecastBackend):
    name = "chronos2"
    family = "foundation"
    description = ("Amazon Chronos-2 in-process (needs the 'tsfm' extra). Prefer the chronos2 worker "
                   "container; a worker with the same name replaces this backend.")
    license = "Apache-2.0"
    max_context = 8192
    model_id = os.environ.get("MAT_CHRONOS_MODEL", "amazon/chronos-2")

    def __init__(self):
        self._pipe = None

    def available(self):
        if importlib.util.find_spec("chronos") is None:
            return False, "install with: uv sync --extra tsfm"
        return True, "ok"

    def _pipeline(self):
        if self._pipe is None:
            from chronos import BaseChronosPipeline

            self._pipe = BaseChronosPipeline.from_pretrained(
                self.model_id, device_map=os.environ.get("MAT_DEVICE", "cpu")
            )
        return self._pipe

    def predict(self, context, horizon, quantiles, season_length=None, past_covariates=None,
                future_covariates=None):
        import torch

        y = np.asarray(context, dtype=np.float32)[-self.max_context:]
        # Chronos handles NaNs in the context natively.
        q, _mean = self._pipeline().predict_quantiles(
            [torch.tensor(y)], prediction_length=horizon, quantile_levels=list(quantiles)
        )
        arr = q[0] if isinstance(q, (list, tuple)) else q
        arr = np.asarray(arr.detach().cpu() if hasattr(arr, "detach") else arr, dtype=float)
        arr = arr.reshape(-1, horizon, len(quantiles))[0]  # (horizon, Q), first variate
        return sort_quantiles(arr.T)


register(Chronos2())
