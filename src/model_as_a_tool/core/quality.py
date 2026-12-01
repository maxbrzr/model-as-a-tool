"""Sensor data quality checks: gaps, flatlines, spikes, range violations."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .data import SeriesRef, fmt_time, get_series, is_datetime_index, median_dt, series_meta


def _runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Start/end (inclusive) indices of consecutive True runs."""
    if not mask.any():
        return []
    m = np.concatenate([[False], mask, [False]]).astype(int)
    d = np.diff(m)
    starts, ends = np.where(d == 1)[0], np.where(d == -1)[0] - 1
    return list(zip(starts.tolist(), ends.tolist()))


def check_quality(ref: str, start=None, end=None, flatline_min_points: int = 30,
                  spike_z: float = 8.0) -> dict[str, Any]:
    s = get_series(ref, start, end)
    idx = s.index
    issues: list[dict[str, Any]] = []

    # Missing values
    for a, b in _runs(s.isna().values):
        issues.append({"type": "missing_values", "start": fmt_time(idx[a]), "end": fmt_time(idx[b]),
                       "n_points": b - a + 1})

    # Time gaps (> 3x median sampling interval)
    dt = median_dt(idx)
    if len(idx) > 2 and np.isfinite(dt) and dt > 0:
        d = np.diff(idx.values)
        d = d.astype("timedelta64[ns]").astype(np.int64) / 1e9 if is_datetime_index(idx) else d.astype(float)
        for i in np.where(d > 3 * dt)[0]:
            issues.append({"type": "time_gap", "start": fmt_time(idx[i]), "end": fmt_time(idx[i + 1]),
                           "gap": float(d[i]), "expected": dt})

    v = s.dropna()
    if len(v) > 3:
        # Flatlines: identical consecutive values (stuck sensor)
        same = np.concatenate([[False], np.diff(v.values) == 0])
        for a, b in _runs(same):
            a = max(a - 1, 0)
            if b - a + 1 >= flatline_min_points:
                issues.append({"type": "flatline", "start": fmt_time(v.index[a]), "end": fmt_time(v.index[b]),
                               "n_points": b - a + 1, "value": float(v.iloc[a])})

        # Spikes: robust z-score of first differences
        dv = np.diff(v.values)
        mad = np.median(np.abs(dv - np.median(dv))) * 1.4826
        if mad > 0:
            z = np.abs(dv - np.median(dv)) / mad
            for i in np.where(z > spike_z)[0][:50]:
                issues.append({"type": "spike", "time": fmt_time(v.index[i + 1]), "value": float(v.iloc[i + 1]),
                               "robust_z_of_step": float(z[i])})

        # Range violations against metadata limits
        meta = series_meta(SeriesRef.parse(ref))
        lo, hi = meta.get("min"), meta.get("max")
        if lo is not None or hi is not None:
            bad = np.zeros(len(v), bool)
            if lo is not None:
                bad |= v.values < lo
            if hi is not None:
                bad |= v.values > hi
            for a, b in _runs(bad):
                issues.append({"type": "out_of_range", "start": fmt_time(v.index[a]), "end": fmt_time(v.index[b]),
                               "n_points": b - a + 1, "limits": [lo, hi]})

    counts = pd.Series([i["type"] for i in issues]).value_counts().to_dict() if issues else {}
    return {
        "series": str(SeriesRef.parse(ref)),
        "n_points": int(len(s)),
        "issue_counts": counts,
        "verdict": "clean" if not issues else "issues_found",
        "issues": issues,
    }
