"""Filling gaps: estimate missing values of a signal, with an honest error.

Methods:
  linear      straight line between the values around the gap (the baseline).
  kalman      local-level state-space model, Kalman smoother: like the line, but with an uncertainty
              that grows towards the middle of a long gap.
  gp          Gaussian process on time around each gap (Matern + noise kernel, fitted per gap on the
              points on both sides): follows the curvature at the edges, with an honest uncertainty.
  moment, tspulse  a foundation-model worker rebuilds the hidden part of a 512-point window around each gap
              (gaps up to 256 points).
  regression  from other signals (`using`) with gradient boosting, shifted so the fill meets the values
              at both ends of the gap. The only method that can follow a change inside the gap.

Every fill is checked on the signal's own known values: stretches as long as the real gaps are hidden,
filled the same way and compared, next to linear interpolation on the same stretches.
The filled signal is saved as a dataset ("<dataset>_filled" by default), with a 0/1 column
"<column>_estimated", so other tools can use the complete signal.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .data import SeriesRef, fmt_time, get_series, given, is_datetime_index, load_dataset, median_dt, save_derived
from .quality import _runs
from .results import save_result

MAX_KALMAN_FIT = 20_000  # fit the noise variances on at most this many points, then smooth all of them


def _regular(s: pd.Series) -> pd.Series:
    """Insert the missing time steps of time gaps (> 1.5 sampling intervals) as NaN."""
    idx = s.index
    dt = median_dt(idx)
    if len(idx) < 3 or not np.isfinite(dt) or dt <= 0:
        return s
    step = pd.Timedelta(seconds=dt) if is_datetime_index(idx) else dt
    d = np.diff(idx.values)
    d = d.astype("timedelta64[ns]").astype(np.int64) / 1e9 if is_datetime_index(idx) else d.astype(float)
    new = []
    for i in np.where(d > 1.5 * dt)[0]:
        k = int(round(d[i] / dt)) - 1
        new += [idx[i] + step * (j + 1) for j in range(min(k, 100_000))]
    if not new:
        return s
    return s.reindex(idx.append(pd.Index(new)).sort_values())


def _linear(s: pd.Series) -> tuple[np.ndarray, np.ndarray | None]:
    how = "time" if is_datetime_index(s.index) else "index"
    return s.interpolate(method=how, limit_direction="both").values, None


def _kalman(s: pd.Series, params=None):
    from statsmodels.tsa.statespace.structural import UnobservedComponents

    y = s.values.astype(float)
    if params is None:
        fit_y = y[-MAX_KALMAN_FIT:] if len(y) > MAX_KALMAN_FIT else y
        params = UnobservedComponents(fit_y, level="llevel").fit(disp=False).params
    res = UnobservedComponents(y, level="llevel").smooth(params)
    mean = res.smoothed_state[0]
    sd = np.sqrt(np.maximum(res.smoothed_state_cov[0, 0], 0) + params[0])  # + measurement noise
    return mean, sd, params


def _gp(s: pd.Series, side: int = 150):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    t = (s.index.asi8 / 1e9) if is_datetime_index(s.index) else np.asarray(s.index, dtype=float)
    y = s.values.astype(float)
    out, sd = y.copy(), np.zeros(len(y))
    dt = median_dt(s.index) or 1.0
    for a, b in _runs(np.isnan(y)):
        lo, hi = max(0, a - side), min(len(y), b + 1 + side)
        known = np.r_[np.arange(lo, a), np.arange(b + 1, hi)]
        known = known[~np.isnan(y[known])]
        if len(known) < 5:
            out[a: b + 1] = np.interp(t[a: b + 1], t[~np.isnan(y)], y[~np.isnan(y)])
            continue
        scale = float(max(t[hi - 1] - t[lo], dt))
        x = ((t[known] - t[lo]) / scale)[:, None]
        k = (ConstantKernel(1.0, (1e-3, 1e3)) * Matern(0.1, (1e-3, 10.0), nu=1.5)
             + WhiteKernel(1e-2, (1e-8, 1.0)))
        g = GaussianProcessRegressor(k, normalize_y=True, random_state=0).fit(x, y[known])
        m, sdv = g.predict(((t[a: b + 1] - t[lo]) / scale)[:, None], return_std=True)
        out[a: b + 1], sd[a: b + 1] = m, sdv
    return out, sd


def _regression(s: pd.Series, X: pd.DataFrame, model=None):
    from sklearn.ensemble import HistGradientBoostingRegressor

    known = s.notna().values & X.notna().all(axis=1).values
    if model is None:
        if known.sum() < 20:
            raise ValueError(f"only {int(known.sum())} rows where the signal and all `using` signals are known")
        model = HistGradientBoostingRegressor(max_iter=200, learning_rate=0.1).fit(X.values[known], s.values[known])
    pred = np.full(len(s), np.nan)
    ok = X.notna().all(axis=1).values
    pred[ok] = model.predict(X.values[ok])
    # Shift each gap's prediction so it meets the known values at both ends (linear blend of the offsets).
    out = s.values.astype(float).copy()
    resid = pd.Series(s.values - pred, index=s.index)
    how = "time" if is_datetime_index(s.index) else "index"
    offset = resid.interpolate(method=how, limit_direction="both").values
    miss = s.isna().values
    out[miss] = pred[miss] + offset[miss]
    still = np.isnan(out)  # `using` missing too: fall back to the line
    if still.any():
        out[still] = _linear(s)[0][still]
    return out, model


RECON_WINDOW = 512


def _reconstruct(s: pd.Series, model: str) -> np.ndarray:
    from ..backends import find_backend

    b = find_backend("reconstruct", model)
    y = s.values.astype(float)
    out = y.copy()
    filled_placeholder = pd.Series(y).interpolate(limit_direction="both").values
    windows, masks, spans = [], [], []
    for a, e in _runs(np.isnan(y)):
        if e - a + 1 > RECON_WINDOW // 2:
            raise ValueError(f"a gap of {e - a + 1} points is too long for {model} (max {RECON_WINDOW // 2}); "
                             "use method='kalman' or 'regression'")
        c = (a + e) // 2
        lo = max(0, min(c - RECON_WINDOW // 2, len(y) - RECON_WINDOW))
        hi = min(len(y), lo + RECON_WINDOW)
        windows.append(filled_placeholder[lo:hi]); masks.append(np.isnan(y[lo:hi])); spans.append((lo, hi))
    for k in range(0, len(windows), 256):
        recs = b.reconstruct(windows[k: k + 256], masks[k: k + 256])
        for (lo, hi), r, m in zip(spans[k: k + 256], recs, masks[k: k + 256]):
            seg = out[lo:hi]
            seg[m & np.isnan(seg)] = r[m & np.isnan(seg)]
            out[lo:hi] = seg
    return out


def _fill(method: str, s: pd.Series, X: pd.DataFrame | None, fitted=None):
    """Returns (filled values, sd or None, fitted state to reuse)."""
    if method == "linear":
        v, sd = _linear(s)
        return v, sd, None
    if method == "kalman":
        return _kalman(s, fitted)
    if method == "gp":
        v, sd = _gp(s)
        return v, sd, None
    if method not in ("linear", "kalman", "regression"):
        return _reconstruct(s, method), None, None
    v, model = _regression(s, X, fitted)
    return v, None, model


def _validate(method: str, s: pd.Series, X, fitted, gap_len: int, n: int = 20, seed: int = 0) -> dict[str, Any]:
    """Hide `n` known stretches of `gap_len` points, fill them, compare with the truth."""
    rng = np.random.default_rng(seed)
    known = s.notna().values
    # a stretch must have known values on both sides, so the test looks like a real gap
    ok = np.convolve(known.astype(int), np.ones(gap_len + 2, int), "valid") == gap_len + 2
    starts = np.where(ok)[0] + 1
    if len(starts) < n:
        return {"note": "too few known stretches to check the fill"}
    starts = np.sort(rng.choice(starts, n, replace=False))
    hide = np.zeros(len(s), bool)
    for a in starts:
        hide[a: a + gap_len] = True
    masked = s.copy()
    masked[hide] = np.nan
    truth = s.values[hide]
    # the regression model is refitted without the hidden values (else it has seen them)
    filled = _fill(method, masked, X, fitted if method == "kalman" else None)[0][hide]
    line = _linear(masked)[0][hide]
    sd = float(np.nanstd(s.values))
    mae, mae_line = float(np.mean(np.abs(filled - truth))), float(np.mean(np.abs(line - truth)))
    return {"hidden_stretches": n, "points_each": gap_len, "mae": round(mae, 6),
            "mae_linear_interpolation": round(mae_line, 6), "signal_std": round(sd, 6),
            "mae_in_signal_std": round(mae / sd, 3) if sd else None}


def fill_gaps(ref: str, method: str = "auto", using: list[str] | None = None, start=None, end=None,
              save_as: str | None = None) -> dict[str, Any]:
    r = SeriesRef.parse(ref)
    s = _regular(get_series(r, start, end))
    if s.notna().sum() < 10:
        raise ValueError("fewer than 10 known values")
    method = (("regression" if using else "kalman") if method == "auto" else method)
    if method not in ("linear", "kalman", "gp", "regression"):
        from ..backends import find_backend

        try:
            find_backend("reconstruct", method)
        except (KeyError, RuntimeError) as exc:
            raise ValueError("method must be 'auto', 'linear', 'kalman', 'gp', 'regression' or a model worker that "
                             f"reconstructs (moment, tspulse): {exc}") from None
    X = None
    if method == "regression":
        if not using:
            raise ValueError("method='regression' needs `using`: other signals that move with this one")
        refs = [u if "/" in u else f"{r.dataset}/{u}" for u in using]
        X = pd.concat([get_series(u).reindex(s.index) for u in refs], axis=1)
        X.columns = refs
        X = X.interpolate(limit=3, limit_direction="both")  # inserted time steps: take the neighbours

    miss = s.isna().values
    runs = _runs(miss)
    if not runs:
        return {"series": str(r), "n_missing": 0, "note": "no missing values or time gaps; nothing to fill"}
    values, sd, fitted = _fill(method, s, X)
    lengths = [b - a + 1 for a, b in runs]
    check = _validate(method, s, X, fitted, int(np.clip(np.median(lengths), 1, max(1, len(s) // 50))))

    est_col = f"{r.column}_estimated"
    full = load_dataset(r.dataset)
    if given(start, end):
        full = full.loc[s.index.min(): s.index.max()]
    full = full.reindex(full.index.union(s.index))
    full[r.column] = pd.Series(values, index=s.index).reindex(full.index)
    full[est_col] = pd.Series(miss.astype(int), index=s.index).reindex(full.index).fillna(0).astype(int)
    if sd is not None:
        full[f"{r.column}_sd"] = pd.Series(np.where(miss, sd, 0.0), index=s.index).reindex(full.index)
    name = save_derived(save_as or f"{r.dataset}_filled", full,
                        f"{r.dataset} with {r.column} filled by fill_gaps ({method})",
                        {est_col: {"description": f"1 where {r.column} is estimated by fill_gaps"}})

    gaps = []
    for (a, b), n in sorted(zip(runs, lengths), key=lambda x: -x[1])[:25]:
        g = {"start": fmt_time(s.index[a]), "end": fmt_time(s.index[b]), "n_points": n,
             "filled_mean": round(float(np.mean(values[a: b + 1])), 6)}
        if sd is not None:
            g["max_sd"] = round(float(np.max(sd[a: b + 1])), 6)
        gaps.append(g)
    out = {
        "series": str(r), "method": method, "using": using, "n_points": int(len(s)),
        "n_missing": int(miss.sum()), "n_gaps": len(runs), "longest_gap_points": int(max(lengths)),
        "gaps": gaps, "check_on_known_values": check, "saved_as": f"{name}/{r.column}",
        "note": (f"the complete signal is '{name}/{r.column}'; '{name}/{est_col}' is 1 where a value is "
                 "estimated. Compare check_on_known_values.mae with mae_linear_interpolation: if the method is "
                 "no better than the line, the gaps hide nothing the line misses. A fill is an estimate: "
                 "don't base a diagnosis on values inside a long gap."),
    }
    out["result_id"] = save_result("fill", out, {"tool": "fill_gaps", "series": str(r), "method": method,
                                                 "using": using, "start": start, "end": end})
    return out
