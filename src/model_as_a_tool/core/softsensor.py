"""Soft sensor: estimate a rarely measured value (a lab value) from signals that are measured all the time.

The model learns from the times where the target was measured, then estimates it at every time step.
Methods: ridge, pls (partial least squares), gp (Gaussian process), gbm (gradient boosting), tabpfn
(TabPFN v2 foundation model for tables, when its worker runs); 'auto' picks the one with the lowest cross-validated error. Every method is compared with what is done
without a soft sensor: keep using the last lab value. Intervals come from the cross-validation errors,
so they are honest about how good the estimate was on lab values it had not seen.
The estimate is saved as a dataset ("<dataset>_soft" by default) for forecast, plots and anomaly checks.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

from .data import SeriesRef, fmt_time, get_series, given, median_dt, save_derived, series_meta
from .quality import _runs
from .results import save_result

# a GP fit that stops early is still usable; the warnings would only fill the server log
warnings.filterwarnings("ignore", module="sklearn.gaussian_process")

METHODS = ("ridge", "pls", "gp", "gbm", "tabpfn")
MAX_GP_TRAIN = 1500


def _model(method: str, n_features: int):
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.ensemble import GradientBoostingRegressor
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel
    from sklearn.linear_model import RidgeCV
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    if method == "ridge":
        return make_pipeline(StandardScaler(), RidgeCV(alphas=np.logspace(-3, 3, 13)))
    if method == "pls":
        return make_pipeline(StandardScaler(), PLSRegression(n_components=min(3, n_features)))
    if method == "gp":
        k = ConstantKernel() * Matern(length_scale=np.ones(n_features), nu=2.5) + WhiteKernel()
        return make_pipeline(StandardScaler(), GaussianProcessRegressor(k, normalize_y=True))
    if method == "tabpfn":
        from .tabular import TabRegressor

        return TabRegressor()
    if method == "gbm":
        return GradientBoostingRegressor(n_estimators=150, max_depth=2, learning_rate=0.05, subsample=0.8,
                                         random_state=0)
    raise ValueError(f"method must be 'auto' or one of {METHODS}")


def _predict(m, X: np.ndarray) -> np.ndarray:
    return np.asarray(m.predict(X)).ravel()


def _cv(method: str, X: np.ndarray, y: np.ndarray, folds: int) -> np.ndarray:
    """Out-of-fold predictions; folds are contiguous blocks in time (no shuffling)."""
    pred = np.full(len(y), np.nan)
    for test in np.array_split(np.arange(len(y)), folds):
        train = np.setdiff1d(np.arange(len(y)), test)
        if method == "gp" and len(train) > MAX_GP_TRAIN:
            train = train[np.linspace(0, len(train) - 1, MAX_GP_TRAIN).astype(int)]
        pred[test] = _predict(_model(method, X.shape[1]).fit(X[train], y[train]), X[test])
    return pred


def estimate_quality(target: str, inputs: list[str], start=None, end=None, method: str = "auto",
                     window: int = 1, lag: int = 0, save_as: str | None = None) -> dict[str, Any]:
    t = SeriesRef.parse(target)
    refs = [u if "/" in u else f"{t.dataset}/{u}" for u in inputs]
    X = pd.concat([get_series(u) for u in refs], axis=1)
    X.columns = refs
    X = X.dropna(how="all").ffill(limit=3).dropna()
    if window > 1:  # a lab sample often stands for a period: average the inputs over it
        X = X.rolling(window, min_periods=1).mean()
    if lag:  # the lab value reacts `lag` samples after the inputs
        X = X.shift(lag).dropna()
    y = get_series(t).dropna()
    if given(end):  # train only on lab values known by `end`
        y = get_series(t, None, end).dropna()
    # match each lab value with the input row at (or just before) its time
    dt = median_dt(X.index)
    tol = pd.Timedelta(seconds=3 * dt) if isinstance(X.index, pd.DatetimeIndex) else 3 * dt
    lab = pd.merge_asof(y.rename("y").to_frame(), X, left_index=True, right_index=True,
                        direction="backward", tolerance=tol).dropna()
    n = len(lab)
    if n < 8:
        raise ValueError(f"only {n} lab values have input rows at their time; need at least 8")
    Xl, yl = lab[refs].values, lab["y"].values
    folds = int(min(5, n // 3))

    # without a soft sensor: hold the last lab value (first one has none)
    hold = np.r_[np.nan, yl[:-1]]
    base_mae = float(np.nanmean(np.abs(hold - yl)))
    scores, oof = {}, {}
    from .tabular import tabular_available

    for m in (METHODS if method == "auto" else (method,)):
        if m == "gp" and n > 3 * MAX_GP_TRAIN and method == "auto":
            continue
        if m == "tabpfn" and method == "auto" and not tabular_available():
            continue
        oof[m] = _cv(m, Xl, yl, folds)
        scores[m] = float(np.mean(np.abs(oof[m] - yl)))
    best = min(scores, key=scores.get)
    resid = yl - oof[best]
    q05, q95 = (float(v) for v in np.quantile(resid, [0.05, 0.95]))
    fit_idx = np.arange(n) if not (best == "gp" and n > MAX_GP_TRAIN) else \
        np.linspace(0, n - 1, MAX_GP_TRAIN).astype(int)
    model = _model(best, len(refs)).fit(Xl[fit_idx], yl[fit_idx])

    Xp = X.loc[X.index.intersection(get_series(refs[0], start, end).index)] if given(start, end) else X
    if Xp.empty:
        raise ValueError("no input rows in [start, end]")
    est = pd.Series(_predict(model, Xp.values), index=Xp.index)
    lo, hi = est + q05, est + q95

    # input importance: drop in CV-free fit quality when a column is shuffled
    from sklearn.inspection import permutation_importance

    imp = permutation_importance(model, Xl, yl, n_repeats=5, random_state=0, scoring="neg_mean_absolute_error")
    importance = sorted(({"series": r, "mae_increase_if_shuffled": round(float(v), 6)}
                         for r, v in zip(refs, imp.importances_mean)), key=lambda d: -d["mae_increase_if_shuffled"])

    meta = series_meta(t)
    out: dict[str, Any] = {
        "target": str(t), "inputs": refs, "method": best, "n_lab_values": n,
        "cv_mae": {k: round(v, 6) for k, v in sorted(scores.items(), key=lambda kv: kv[1])},
        "mae_hold_last_lab_value": round(base_mae, 6),
        "better_than_holding_last_value": bool(scores[best] < base_mae),
        "interval_90": [round(q05, 6), round(q95, 6)],
        "input_importance": importance,
        "last_lab_value": {"time": fmt_time(y.index[-1]), "value": float(y.iloc[-1])},
        "estimate_now": {"time": fmt_time(est.index[-1]), "value": round(float(est.iloc[-1]), 6),
                         "low": round(float(lo.iloc[-1]), 6), "high": round(float(hi.iloc[-1]), 6)},
        "estimate_summary": {"mean": round(float(est.mean()), 6), "min": round(float(est.min()), 6),
                             "max": round(float(est.max()), 6), "n_points": int(len(est))},
    }
    lim_lo, lim_hi = meta.get("min"), meta.get("max")
    if lim_lo is not None or lim_hi is not None:
        crossings = []
        for kind, mask in (("estimate_outside_limits", (est < (lim_lo if lim_lo is not None else -np.inf))
                            | (est > (lim_hi if lim_hi is not None else np.inf))),
                           ("interval_reaches_limits", (lo < (lim_lo if lim_lo is not None else -np.inf))
                            | (hi > (lim_hi if lim_hi is not None else np.inf)))):
            for a, b in _runs(mask.values)[:10]:
                crossings.append({"type": kind, "start": fmt_time(est.index[a]), "end": fmt_time(est.index[b])})
        out["limits"] = [lim_lo, lim_hi]
        out["limit_periods"] = crossings
    col = t.column
    df = pd.DataFrame({f"{col}_estimate": est, f"{col}_low": lo, f"{col}_high": hi})
    df[col] = y.reindex(df.index)
    name = save_derived(save_as or f"{t.dataset}_soft", df, f"soft-sensor estimate of {t} ({best})",
                        {f"{col}_estimate": {**{k: v for k, v in meta.items() if k in ("unit", "min", "max")},
                                             "description": f"estimate of {col} from {', '.join(refs)}"}})
    out["saved_as"] = f"{name}/{col}_estimate"
    out["note"] = ("cv_mae: error on lab values the model had not seen (contiguous blocks in time). Compare with "
                   "mae_hold_last_lab_value: if the soft sensor is not better, the inputs don't explain the target. "
                   f"interval_90 is added to the estimate. The estimate is '{name}/{col}_estimate' (with _low and "
                   "_high), usable in forecast, detect_anomalies or plot_series.")
    out["result_id"] = save_result("soft", out, {"tool": "estimate_quality", "target": str(t), "inputs": refs,
                                                 "method": best, "window": window, "lag": lag})
    return out
