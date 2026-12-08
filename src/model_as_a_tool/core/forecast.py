"""Forecasting and model comparison tools."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from ..backends import get_backend
from .data import (SeriesRef, fmt_time, future_index, get_series, is_datetime_index, median_dt, resample,
                   series_meta)
from .results import save_result

DEFAULT_Q = [0.1, 0.5, 0.9]


def _prep(ref, start, end, resample_every):
    s = resample(get_series(ref, start, end), resample_every)
    if s.last_valid_index() is not None:  # rows after the last reading (e.g. plan-only rows) aren't context
        s = s.loc[: s.last_valid_index()]
    if s.dropna().shape[0] < 5:
        raise ValueError(f"Too few points in {ref} for the chosen window ({s.dropna().shape[0]})")
    return s


def _quantiles(q: list[float] | None) -> list[float]:
    q = sorted(set(q or DEFAULT_Q) | {0.5})
    if any(not 0 < x < 1 for x in q):
        raise ValueError("quantiles must lie in (0, 1)")
    return q


def _limit_crossings(t_future, values, quantiles, meta) -> list[dict]:
    """When does the forecast cross the series' metadata limits (min/max)?"""
    out = []
    mid = values[quantiles.index(0.5)]
    for name, limit, cmp in (("max", meta.get("max"), np.greater), ("min", meta.get("min"), np.less)):
        if limit is None:
            continue
        band = values[-1] if name == "max" else values[0]
        for label, arr in (("median", mid), (f"q{quantiles[-1] if name == 'max' else quantiles[0]}", band)):
            hit = np.where(cmp(arr, limit))[0]
            if len(hit):
                out.append({"limit": name, "value": limit, "crossed_by": label,
                            "first_time": fmt_time(t_future[hit[0]]), "steps_ahead": int(hit[0] + 1)})
    return out


def _aligned(ref: str, index: pd.Index, resample_every) -> np.ndarray:
    """Values of a covariate series at the given timestamps (nearest sample within half a step)."""
    c = resample(get_series(ref), resample_every).dropna()
    if len(c) == 0:
        raise ValueError(f"Covariate {ref} has no data")
    tol = median_dt(index) / 2 if len(index) > 1 else median_dt(c.index) / 2
    if is_datetime_index(c.index):
        tol = pd.Timedelta(seconds=tol)
    out = c[~c.index.duplicated()].reindex(index, method="nearest", tolerance=tol)
    return out.values.astype(float)


def _covariates(ctx_index, fut_index, covariates, future_covariates, resample_every):
    """Past values (over the context) for all covariates; future values for known-ahead ones."""
    past, future = {}, {}
    for r in list(covariates or []) + list(future_covariates or []):
        name = SeriesRef.parse(r).column
        v = _aligned(r, ctx_index, resample_every)
        if np.isnan(v).all():
            raise ValueError(f"Covariate {r} does not overlap the context window")
        past[name] = pd.Series(v).interpolate(limit_direction="both").values
    for r in future_covariates or []:
        name = SeriesRef.parse(r).column
        v = _aligned(r, fut_index, resample_every)
        if np.isnan(v).any():
            n = int(np.isnan(v).sum())
            raise ValueError(f"Known-future covariate {r} has no values for {n} of the {len(v)} forecast "
                             "steps; it must extend beyond the forecast start (or use it in `covariates`)")
        future[name] = v
    return past, future


def forecast(ref: str, horizon: int, model: str = "auto", quantiles: list[float] | None = None,
             context_start=None, context_end=None, season_length: int | None = None,
             resample_every: float | None = None, covariates: list[str] | None = None,
             future_covariates: list[str] | None = None) -> dict[str, Any]:
    q = _quantiles(quantiles)
    s = _prep(ref, context_start, context_end, resample_every)
    backend = get_backend(model)
    horizon = int(max(1, min(horizon, 2048)))
    ctx = s.values[-backend.max_context:]
    t_future = future_index(s.index, horizon)
    past, future = _covariates(s.index[-len(ctx):], t_future, covariates, future_covariates, resample_every)
    backend.last_meta = {}
    values = backend.predict(ctx, horizon, q, season_length, past or None, future or None)
    meta = dict(backend.last_meta or {})
    used = meta.get("covariates_used", [])

    rid = save_result(
        "fc",
        {"series": str(SeriesRef.parse(ref)), "model": backend.name, "quantiles": q,
         "time": [fmt_time(t) for t in t_future], "time_is_datetime": is_datetime_index(t_future),
         "values": values},
        {"tool": "forecast", "ref": ref, "horizon": horizon, "model": backend.name,
         "context_start": context_start, "context_end": context_end,
         "season_length": season_length, "resample_every": resample_every,
         "covariates": covariates, "future_covariates": future_covariates},
    )
    picks = np.unique(np.linspace(0, horizon - 1, num=min(horizon, 8)).astype(int))
    mid = values[q.index(0.5)]
    last = float(s.dropna().iloc[-1])
    return {
        "result_id": rid,
        "series": str(SeriesRef.parse(ref)),
        "model": backend.name,
        "context": {"n_points": int(len(ctx)), "end": fmt_time(s.index[-1]), "last_value": last},
        "horizon_steps": horizon,
        "forecast_end": fmt_time(t_future[-1]),
        "summary": [
            {"time": fmt_time(t_future[i]), "step": int(i + 1),
             **{f"q{qq}": float(values[j, i]) for j, qq in enumerate(q)}}
            for i in picks
        ],
        # Totals over all steps, so questions like "energy use tomorrow" need no arithmetic on the
        # 8 summary points (agents added a few of them by hand and got totals 10x too small).
        "over_horizon": {"sum_of_medians": float(np.sum(mid)), "mean_of_medians": float(np.mean(mid)),
                         "min_median": float(np.min(mid)), "max_median": float(np.max(mid)),
                         "note": f"over all {horizon} steps; summary lists only some steps"},
        "median_change_over_horizon": float(mid[-1] - last),
        "mean_interval_width": float(np.mean(values[-1] - values[0])),
        "limit_crossings": _limit_crossings(t_future, values, q, series_meta(SeriesRef.parse(ref))),
        **({"covariates_used": used} if past else {}),
        **({"warning": f"{backend.name} ignores covariates; pick a model with covariates=true "
                       "(see list_models)"} if past and not used else {}),
        **({"warning_quantiles": f"{backend.name} does not predict quantiles "
                                 f"{meta['clamped_quantiles']}; those bands are too narrow"}
           if meta.get("clamped_quantiles") else {}),
    }


def _pinball(y, qv, q):
    return np.mean([np.mean(np.maximum(qq * (y - qv[j]), (qq - 1) * (y - qv[j]))) for j, qq in enumerate(q)])


def _backtest_windows(backend, y, horizon, n_windows, q, season_length, full_past, future_covariates,
                      maes, pins, cover, width) -> None:
    for w in range(n_windows, 0, -1):
        cut = len(y) - w * horizon
        ctx, truth = y[:cut][-backend.max_context:], y[cut: cut + horizon]
        pc = {k: v[:cut][-len(ctx):] for k, v in full_past.items()} or None
        fc = {SeriesRef.parse(r).column: full_past[SeriesRef.parse(r).column][cut: cut + horizon]
              for r in future_covariates or []} or None
        pred = backend.predict(ctx, horizon, q, season_length, pc, fc)
        mid = pred[q.index(0.5)]
        maes.append(np.mean(np.abs(truth - mid)))
        pins.append(_pinball(truth, pred, q))
        cover.append(np.mean((truth >= pred[0]) & (truth <= pred[-1])))
        width.append(np.mean(pred[-1] - pred[0]))


def backtest_compare(ref: str, horizon: int, models: list[str] | None = None, n_windows: int = 3,
                     quantiles: list[float] | None = None, start=None, end=None,
                     season_length: int | None = None, resample_every: float | None = None,
                     covariates: list[str] | None = None,
                     future_covariates: list[str] | None = None) -> dict[str, Any]:
    """Rolling-origin backtest on the last ``n_windows`` x ``horizon`` points.

    With covariates, known-future covariates are given their true values over each test
    window (they are known ahead by definition, e.g. a production plan)."""
    q = _quantiles(quantiles)
    s = _prep(ref, start, end, resample_every).interpolate(limit_direction="both")
    y = s.values.astype(float)
    n_windows = int(max(1, min(n_windows, 10)))
    if len(y) < horizon * (n_windows + 2):
        raise ValueError(f"Series too short ({len(y)}) for {n_windows} windows of horizon {horizon}")
    models = models or ["naive", "seasonal_naive" if season_length else "ets", "auto"]
    full_past, full_future = {}, {}
    if covariates or future_covariates:
        full_past, _ = _covariates(s.index, s.index[:0], covariates, future_covariates, resample_every)
    scale = np.mean(np.abs(np.diff(y[: len(y) - horizon * n_windows]))) or 1.0

    rows = []
    for name in dict.fromkeys(models):
        try:
            backend = get_backend(name)
        except (KeyError, RuntimeError) as exc:
            rows.append({"model": name, "error": str(exc)})
            continue
        maes, pins, cover, width = [], [], [], []
        try:
            _backtest_windows(backend, y, horizon, n_windows, q, season_length, full_past, future_covariates,
                              maes, pins, cover, width)
        except Exception as exc:  # noqa: BLE001 - one failing model must not abort the comparison
            rows.append({"model": backend.name, "error": f"{type(exc).__name__}: {str(exc)[:200]}"})
            continue
        rows.append({"model": backend.name, "family": backend.family,
                     "MAE": float(np.mean(maes)), "MASE": float(np.mean(maes) / scale),
                     "pinball_loss": float(np.mean(pins)),
                     f"coverage_q{q[0]}-q{q[-1]}": float(np.mean(cover)),
                     "nominal_coverage": round(q[-1] - q[0], 3),
                     "mean_interval_width": float(np.mean(width))})
    ok = sorted([r for r in rows if "MASE" in r], key=lambda r: r["MASE"])
    return {
        "series": str(SeriesRef.parse(ref)),
        "horizon": horizon,
        "n_windows": n_windows,
        "note": "MASE < 1 beats a one-step naive forecast in-sample; check coverage vs nominal.",
        "ranking": ok + [r for r in rows if "MASE" not in r],
        "best_model": ok[0]["model"] if ok else None,
    }
