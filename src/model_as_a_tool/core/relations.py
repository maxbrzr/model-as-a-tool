"""Cross-series relation tools: window comparison, lagged correlation, relation checks.

These are the diagnostic workhorses: they answer "what changed between normal
and now", "does A lead B", and "does the usual relation between inputs and a
target still hold" (the last one catches sensors that look normal on their own
but disagree with the rest of the plant, e.g. a drifting flow meter in a loop).
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .data import SeriesRef, fmt_time, get_frame, given, get_series, median_dt, parse_time, series_meta
from .results import save_result


def _x(idx: pd.Index) -> np.ndarray:
    return (idx.asi8 / 1e9) if isinstance(idx, pd.DatetimeIndex) else np.asarray(idx, dtype=float)


def _trend_effect(a: pd.Series, b: pd.Series) -> dict[str, Any]:
    """B against A's own linear trend extrapolated into B: separates a real change from a signal that
    was drifting anyway (e.g. a slowly warming temperature)."""
    if len(a) < 10:
        return {}
    xa, xb = _x(a.index), _x(b.index)
    slope, icpt = np.polyfit(xa - xa[0], a.values, 1)
    resid_sd = float(np.std(a.values - (slope * (xa - xa[0]) + icpt))) or np.nan
    # Extrapolate at most one A-length ahead; beyond that a straight line means little.
    span = xa[-1] - xa[0]
    xb_c = np.minimum(xb - xa[0], 2 * span) if span > 0 else xb - xa[0]
    pred = slope * xb_c + icpt
    eff = float(np.mean(b.values - pred) / resid_sd) if np.isfinite(resid_sd) else None
    return {"effect_vs_trend": eff}


def compare_windows(refs: list[str], a_start, a_end, b_start, b_end) -> dict[str, Any]:
    """Per-series statistics in window A (e.g. normal) vs window B (e.g. incident)."""
    rows = []
    for r in refs:
        a, b = get_series(r, a_start, a_end).dropna(), get_series(r, b_start, b_end).dropna()
        if len(a) < 2 or len(b) < 2:
            rows.append({"series": r, "error": f"too few points (A={len(a)}, B={len(b)})"})
            continue
        sd = a.std() or np.nan
        meta = series_meta(SeriesRef.parse(r))
        row = {"series": str(SeriesRef.parse(r)), "unit": meta.get("unit"),
               "mean_A": float(a.mean()), "mean_B": float(b.mean()), "delta": float(b.mean() - a.mean()),
               "rel_change_pct": float(100 * (b.mean() - a.mean()) / abs(a.mean())) if a.mean() else None,
               "effect_size": float((b.mean() - a.mean()) / sd) if np.isfinite(sd) else None,
               "std_A": float(a.std()), "std_B": float(b.std()),
               "std_ratio": float(b.std() / a.std()) if a.std() else None,
               **_trend_effect(a, b)}
        if "normal" in meta:
            row["normal"] = meta["normal"]
            row["B_vs_normal"] = float(b.mean() - meta["normal"])
        rows.append(row)
    ok = [r for r in rows if r.get("effect_size") is not None]
    ok.sort(key=lambda r: -abs(r["effect_size"]))
    return {"window_A": [a_start, a_end], "window_B": [b_start, b_end],
            "note": "effect_size = (mean_B - mean_A) / std_A; |effect| > 3 is a strong change. "
                    "effect_vs_trend: B vs A's own trend extrapolated (small while effect_size is large = "
                    "the signal was drifting anyway, likely not the cause). std_ratio > 2: B is much "
                    "noisier (use detect_anomalies feature='rolling_std').",
            "series": ok + [r for r in rows if r.get("effect_size") is None]}


def _granger(df: pd.DataFrame, max_lag: int) -> dict[str, Any]:
    """Does the past of one series improve the prediction of the other beyond its own past? Both directions,
    F-test per lag up to max_lag (at most 20); smallest p-value with a Bonferroni correction over lags."""
    from statsmodels.tsa.stattools import adfuller, grangercausalitytests

    v = df.values
    if len(v) > 5000:
        v = v[np.linspace(0, len(v) - 1, 5000).astype(int)]
    # Difference only when a series has a unit root: differencing a stationary series fakes feedback.
    differenced = any(adfuller(v[:, j], autolag="AIC", result_object=False)[1] > 0.05 for j in range(2))
    if differenced:
        v = np.diff(v, axis=0)
    L = int(max(1, min(max_lag, 20, len(v) // 10)))
    out = {}
    for name, cols in (("x_causes_y", [1, 0]), ("y_causes_x", [0, 1])):
        import warnings

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            res = grangercausalitytests(v[:, cols], maxlag=L)
        p = {lag: float(r[0]["ssr_ftest"][1]) for lag, r in res.items()}
        best = min(p, key=p.get)
        out[name] = {"best_lag_samples": int(best), "p_value": min(1.0, p[best] * L), "significant": p[best] * L < 0.01}
    a, b = out["x_causes_y"]["significant"], out["y_causes_x"]["significant"]
    out["interpretation"] = ("x helps predict y, not the other way round" if a and not b else
                             "y helps predict x, not the other way round" if b and not a else
                             "both help predict each other (feedback loop or a common cause)" if a and b else
                             "neither helps predict the other")
    out["differenced"] = bool(differenced)
    out["note"] = ("Granger causality = predictive, not proof of physical cause; a hidden common driver "
                   "can produce it. p_value is Bonferroni-corrected over lags; significant at 0.01.")
    return out


def lagged_correlation(x: str, y: str, max_lag: int = 50, start=None, end=None,
                       difference: bool = True, granger: bool = False) -> dict[str, Any]:
    """Cross-correlation of x and y over lags -max_lag..max_lag (in samples); with granger=True also a
    Granger causality test in both directions."""
    df = get_frame([x, y], start, end)
    extra = {"granger": _granger(df, max_lag)} if granger else {}
    if difference:
        df = df.diff().dropna()
    a, b = df.iloc[:, 0].values, df.iloc[:, 1].values
    a, b = (a - a.mean()) / (a.std() or 1), (b - b.mean()) / (b.std() or 1)
    lags = range(-max_lag, max_lag + 1)
    corr = []
    for k in lags:  # positive k: x leads y by k samples
        if k >= 0:
            c = np.mean(a[: len(a) - k] * b[k:]) if k < len(a) else np.nan
        else:
            c = np.mean(a[-k:] * b[: len(b) + k])
        corr.append(c)
    corr = np.asarray(corr)
    best = int(np.nanargmax(np.abs(corr)))
    lag = list(lags)[best]
    dt = median_dt(df.index)
    return {**extra, "x": x, "y": y, "differenced": difference, "n": int(len(df)),
            "corr_at_lag0": float(corr[max_lag]), "best_lag_samples": lag,
            "best_lag_time": float(lag * dt), "best_corr": float(corr[best]),
            "interpretation": ("x leads y" if lag > 0 else "y leads x" if lag < 0 else "simultaneous")
            + f" by {abs(lag)} samples (corr {corr[best]:.2f})"}


def _free_run(backend, df: pd.DataFrame, t0, n: int, chunk: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Predict df's first column for n steps from t0 on, from the other columns (known inputs), feeding the
    model its own predictions instead of the measured target. Returns (median, sd from the 10-90 % band)."""
    i0 = df.index.get_loc(t0)
    if i0 < 32:
        raise ValueError("a foundation-model relation check needs at least 32 points before the test window")
    if n > 40 * chunk:
        raise ValueError(f"test window of {n} points is too long for the model; narrow start/end (max {40 * chunk})")
    y = list(df.iloc[:i0, 0].values.astype(float))
    X = df.iloc[:, 1:].values.astype(float)
    names = [str(c).split("/")[-1] for c in df.columns[1:]]
    med, sd = [], []
    for a in range(0, n, chunk):
        h = min(chunk, n - a)
        ctx = np.asarray(y[-backend.max_context:])
        lo_i = i0 + a - len(ctx)
        past = {k: X[lo_i: i0 + a, j] for j, k in enumerate(names)}
        fut = {k: X[i0 + a: i0 + a + h, j] for j, k in enumerate(names)}
        q = backend.predict(ctx, h, [0.1, 0.5, 0.9], None, past, fut)
        med.append(q[1]); sd.append((q[2] - q[0]) / 2.563)
        y += list(q[1])
    return np.concatenate(med), np.concatenate(sd)


def relation_check(target: str, inputs: list[str], reference_start=None, reference_end=None,
                   start=None, end=None, model: str = "linear", lag: int = 0,
                   threshold_sigma: float = 4.0) -> dict[str, Any]:
    """Learn target ~ inputs on a normal reference window, then check it in the test window.

    model: 'linear' (ridge regression, interpretable coefficients) or 'gp'
    (Gaussian process with RBF + noise kernel; residuals scaled by predictive std).
    Large standardized residuals mean the usual relation is broken: one of the
    signals (target or an input) no longer behaves as the others imply.
    """
    df = get_frame([target, *inputs])
    if lag:
        df.iloc[:, 1:] = df.iloc[:, 1:].shift(lag)
        df = df.dropna()
    idx = df.index
    if reference_start is None and reference_end is None:
        cut = int(len(df) * 0.25)
        ref, test = df.iloc[:cut], df.iloc[cut:]
    else:
        ref = df.loc[parse_time(reference_start, idx): parse_time(reference_end, idx)]
        test = df.loc[parse_time(start, idx): parse_time(end, idx)] if given(start, end) else df.loc[ref.index[-1]:].iloc[1:]
    if len(ref) < 10 or len(test) < 2:
        raise ValueError(f"Reference ({len(ref)}) or test ({len(test)}) window too small")

    Xr, yr, Xt, yt = ref.iloc[:, 1:].values, ref.iloc[:, 0].values, test.iloc[:, 1:].values, test.iloc[:, 0].values
    mu, sd = Xr.mean(0), Xr.std(0)
    sd[sd == 0] = 1
    Xr_s, Xt_s = (Xr - mu) / sd, (Xt - mu) / sd
    info: dict[str, Any] = {}
    if model == "linear":
        from sklearn.linear_model import Ridge

        m = Ridge(alpha=1e-3).fit(Xr_s, yr)
        pred_r, pred_t = m.predict(Xr_s), m.predict(Xt_s)
        sigma_r = np.std(yr - pred_r) or 1e-12
        z = (yt - pred_t) / sigma_r
        info["coefficients_per_input_std"] = {c: float(w) for c, w in zip(df.columns[1:], m.coef_)}
        info["intercept"] = float(m.intercept_)
    elif model == "gp":
        from sklearn.gaussian_process import GaussianProcessRegressor
        from sklearn.gaussian_process.kernels import RBF, ConstantKernel, WhiteKernel

        step = max(1, len(Xr_s) // 400)
        kernel = ConstantKernel() * RBF(length_scale=np.ones(Xr_s.shape[1])) + WhiteKernel()
        m = GaussianProcessRegressor(kernel, normalize_y=True, random_state=0).fit(Xr_s[::step], yr[::step])
        pred_r, _ = m.predict(Xr_s, return_std=True)
        pred_t, std_t = m.predict(Xt_s, return_std=True)
        z = (yt - pred_t) / np.maximum(std_t, 1e-12)
        sigma_r = float(np.std(yr - pred_r))
        info["kernel"] = str(m.kernel_)
    else:
        from ..backends import get_backend

        try:
            backend = get_backend(model)
        except KeyError:
            raise ValueError("model must be 'linear', 'gp' or a forecasting model with covariates=true "
                             "(chronos2, tirex2, timestral, sarimax, gbm; see list_models)") from None
        if not backend.supports_covariates:
            raise ValueError(f"{backend.name} cannot use covariates; pick one with covariates=true")
        pred_t, std_t = _free_run(backend, df, test.index[0], len(test))
        # reference fit: how well the same model rebuilds the last part of the reference. Its error is added
        # to the model's own band, which is too narrow when the model runs on its own predictions.
        n_chk = min(len(ref) // 3, 256)
        pr, _ = _free_run(backend, df, ref.index[-n_chk], n_chk)
        pred_r = np.r_[yr[: len(yr) - n_chk], pr]
        sigma_r = float(np.sqrt(np.mean((yr[-n_chk:] - pr) ** 2)))
        z = (yt - pred_t) / np.sqrt(std_t ** 2 + sigma_r ** 2 + 1e-24)
        info["model"] = backend.name
        info["note"] = ("the model sees the target only before the test window, then predicts it from the "
                        "inputs alone (its own predictions as context), so a lasting break is not absorbed")

    r2 = 1 - np.var(yr - pred_r) / (np.var(yr) or 1e-12)
    flag = np.abs(z) > threshold_sigma
    first = int(np.argmax(flag)) if flag.any() else None
    # where the residual sits over time, in a few blocks
    blocks = np.array_split(np.arange(len(z)), min(8, len(z)))
    timeline = [{"start": fmt_time(test.index[b[0]]), "end": fmt_time(test.index[b[-1]]),
                 "mean_std_residual": float(z[b].mean())} for b in blocks if len(b)]
    rid = save_result("rel", {"time": [fmt_time(t) for t in test.index], "z": z, "pred": pred_t},
                      {"tool": "relation_check", "target": target, "inputs": inputs, "model": model, "lag": lag})
    return {
        "result_id": rid,
        "target": target, "inputs": inputs, "model": model,
        "fit_on_reference": {"window": [fmt_time(ref.index[0]), fmt_time(ref.index[-1])],
                             "r2": float(r2), "residual_std": float(sigma_r), **info},
        "test_window": [fmt_time(test.index[0]), fmt_time(test.index[-1])],
        "fraction_beyond_threshold": float(flag.mean()),
        "first_break_time": fmt_time(test.index[first]) if first is not None else None,
        "mean_std_residual": float(np.mean(z)),
        "residual_timeline": timeline,
        "interpretation": (
            "relation holds" if not flag.any() else
            f"relation broken: target is {'above' if np.mean(z[flag]) > 0 else 'below'} what the inputs imply"
        ) + ("" if r2 > 0.5 else " (warning: weak fit on reference, r2 < 0.5)"),
    }
