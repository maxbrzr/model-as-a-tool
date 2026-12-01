"""Baseline and classical forecasting backends (CPU, no torch)."""

from __future__ import annotations

import warnings

import numpy as np
from scipy.stats import norm

from .base import ForecastBackend, register, sort_quantiles


def _gaussian_bands(point: np.ndarray, sigma: np.ndarray, quantiles: list[float]) -> np.ndarray:
    z = norm.ppf(np.asarray(quantiles))[:, None]
    return sort_quantiles(point[None, :] + z * sigma[None, :])


class Naive(ForecastBackend):
    name = "naive"
    family = "baseline"
    license = "BSD-3-Clause (own code)"
    description = "Last value repeated; random-walk intervals. Sanity baseline."

    def predict(self, context, horizon, quantiles, season_length=None, past_covariates=None,
                future_covariates=None):
        y = context[~np.isnan(context)]
        d = np.diff(y)
        sigma1 = np.std(d) if len(d) > 1 else 0.0
        h = np.arange(1, horizon + 1)
        return _gaussian_bands(np.full(horizon, y[-1]), sigma1 * np.sqrt(h), quantiles)


class SeasonalNaive(ForecastBackend):
    name = "seasonal_naive"
    family = "baseline"
    license = "BSD-3-Clause (own code)"
    description = "Repeats the last season (needs season_length); falls back to naive."

    def predict(self, context, horizon, quantiles, season_length=None, past_covariates=None,
                future_covariates=None):
        y = context[~np.isnan(context)]
        m = season_length or 0
        if m < 2 or len(y) < 2 * m:
            return Naive().predict(context, horizon, quantiles)
        h = np.arange(horizon)
        point = y[len(y) - m + (h % m)]
        resid = y[m:] - y[:-m]
        sigma = np.std(resid) * np.sqrt(h // m + 1)
        return _gaussian_bands(point, sigma, quantiles)


class ETS(ForecastBackend):
    name = "ets"
    family = "classical"
    license = "BSD-3-Clause (statsmodels)"
    description = "Exponential smoothing (additive error, damped trend, optional season), simulated intervals."
    max_context = 5000

    def predict(self, context, horizon, quantiles, season_length=None, past_covariates=None,
                future_covariates=None):
        from statsmodels.tsa.exponential_smoothing.ets import ETSModel

        y = context[~np.isnan(context)].astype(float)
        if len(y) < 10:
            return Naive().predict(context, horizon, quantiles)
        m = season_length if season_length and len(y) >= 2 * season_length and season_length > 1 else None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            try:
                model = ETSModel(y, error="add", trend="add", damped_trend=True,
                                 seasonal="add" if m else None, seasonal_periods=m)
                fit = model.fit(disp=False, maxiter=200)
                sims = fit.simulate(nsimulations=horizon, repetitions=400, anchor="end",
                                    rng=np.random.default_rng(0))
                sims = np.asarray(sims).reshape(horizon, -1)
                return sort_quantiles(np.quantile(sims, quantiles, axis=1))
            except Exception:  # degenerate series (constant, too short, ...)
                return Naive().predict(context, horizon, quantiles)


for _b in (Naive(), SeasonalNaive(), ETS()):
    register(_b)
