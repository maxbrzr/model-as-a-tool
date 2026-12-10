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


def _known_future(past_covariates, future_covariates, n_ctx):
    """Covariates whose future is known: (past matrix (n_ctx, k), future matrix (h, k), names)."""
    names = [k for k in (future_covariates or {}) if k in (past_covariates or {})]
    if not names:
        return None, None, []
    P = np.column_stack([np.asarray(past_covariates[k], dtype=float)[-n_ctx:] for k in names])
    F = np.column_stack([np.asarray(future_covariates[k], dtype=float) for k in names])
    return P, F, names


def _fourier(t: np.ndarray, m: int, k: int = 3) -> np.ndarray:
    return np.column_stack([f(2 * np.pi * (j + 1) * t / m) for j in range(k) for f in (np.sin, np.cos)])


class SARIMAX(ForecastBackend):
    name = "sarimax"
    family = "classical"
    license = "BSD-3-Clause (statsmodels)"
    description = ("ARIMA with known-future covariates (production plan, setpoints, calendar) as regressors; "
                   "season via Fourier terms. Order chosen by AIC from a small grid. Classical baseline for "
                   "plan-driven forecasts.")
    supports_covariates = True
    max_context = 2000

    def predict(self, context, horizon, quantiles, season_length=None, past_covariates=None,
                future_covariates=None):
        from statsmodels.tsa.statespace.sarimax import SARIMAX as Model

        y = np.asarray(context, dtype=float)
        ok = ~np.isnan(y)
        if ok.sum() < 20:
            return Naive().predict(context, horizon, quantiles)
        P, F, names = _known_future(past_covariates, future_covariates, len(y))
        ex_p, ex_f = P, F
        m = season_length if season_length and 1 < season_length and len(y) >= 2 * season_length else None
        if m:
            t = np.arange(len(y) + horizon)
            four = _fourier(t, m)
            ex_p = four[: len(y)] if ex_p is None else np.c_[ex_p, four[: len(y)]]
            ex_f = four[len(y):] if ex_f is None else np.c_[ex_f, four[len(y):]]
        best = None
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            for order in ((1, 0, 0), (2, 0, 1), (1, 1, 1), (0, 1, 1)):
                try:
                    fit = Model(y, exog=ex_p, order=order, trend="c" if order[1] == 0 else "n").fit(disp=False)
                except Exception:  # noqa: BLE001
                    continue
                if best is None or fit.aic < best.aic:
                    best = fit
        if best is None:
            return Naive().predict(context, horizon, quantiles)
        fc = best.get_forecast(horizon, exog=ex_f)
        mean, se = np.asarray(fc.predicted_mean), np.sqrt(np.asarray(fc.var_pred_mean))
        self.last_meta = {"covariates_used": names, "order": list(best.model.order)}
        return _gaussian_bands(mean, se, quantiles)


class GradientBoosting(ForecastBackend):
    name = "gbm"
    family = "classical"
    license = "BSD-3-Clause (scikit-learn)"
    description = ("Gradient boosting on lagged values, the season's lag and known-future covariates, "
                   "forecast step by step; intervals from errors on the last 20 % of the context.")
    supports_covariates = True
    max_context = 5000

    def _rows(self, y, X, lags, m, t):
        feats = [y[t - k] for k in range(1, lags + 1)]
        if m:
            feats.append(y[t - m])
        if X is not None:
            feats += list(X[t])
        return feats

    def _fit(self, y, X, lags, m):
        from sklearn.ensemble import HistGradientBoostingRegressor

        start = max(lags, m or 0)
        A = np.array([self._rows(y, X, lags, m, t) for t in range(start, len(y))])
        return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.05, random_state=0).fit(A, y[start:])

    def _run(self, model, y, X, lags, m, horizon):
        hist = list(y)
        out = []
        for h in range(horizon):
            t = len(hist)
            row = self._rows(np.asarray(hist + [np.nan]), X, lags, m, t)
            v = float(model.predict(np.asarray(row)[None])[0])
            out.append(v)
            hist.append(v)
        return np.asarray(out)

    def predict(self, context, horizon, quantiles, season_length=None, past_covariates=None,
                future_covariates=None):
        y = pd_interp(np.asarray(context, dtype=float))
        m = season_length if season_length and 1 < season_length and len(y) >= 3 * season_length else None
        lags = int(min(24, max(3, len(y) // 20)))
        if len(y) < max(lags, m or 0) + 30:
            return Naive().predict(context, horizon, quantiles)
        P, F, names = _known_future(past_covariates, future_covariates, len(y))
        X = None if P is None else np.vstack([P, F])
        # interval: errors of a model fitted on the first 80 % when it forecasts the rest, per step ahead
        cut = int(len(y) * 0.8)
        hold = min(horizon, len(y) - cut)
        err = self._run(self._fit(y[:cut], X, lags, m), y[:cut], X, lags, m, hold) - y[cut: cut + hold]
        sigma1 = float(np.sqrt(np.mean(err ** 2))) if len(err) else float(np.std(np.diff(y)))
        model = self._fit(y, X, lags, m)
        mean = self._run(model, y, X, lags, m, horizon)
        steps = np.arange(1, horizon + 1)
        sigma = sigma1 * np.sqrt(np.clip(steps / max(hold, 1), 1, None))
        self.last_meta = {"covariates_used": names}
        return _gaussian_bands(mean, sigma, quantiles)


def pd_interp(y: np.ndarray) -> np.ndarray:
    if np.isnan(y).any():
        idx = np.arange(len(y))
        ok = ~np.isnan(y)
        y = np.interp(idx, idx[ok], y[ok])
    return y


for _b in (Naive(), SeasonalNaive(), ETS(), SARIMAX(), GradientBoosting()):
    register(_b)
