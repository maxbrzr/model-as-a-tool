"""Data exploration tools: describe, view, plot."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .data import (
    SeriesRef,
    downsample,
    fmt_time,
    get_series,
    is_datetime_index,
    median_dt,
    series_meta,
)
from .results import results_dir


def _time_numeric(idx: pd.Index) -> np.ndarray:
    """Time axis as float hours (datetime) or raw index units."""
    if is_datetime_index(idx):
        return (idx.values - idx.values[0]).astype("timedelta64[ns]").astype(np.int64) / 3.6e12
    return idx.values.astype(float)


def describe_series(ref: str, start=None, end=None) -> dict[str, Any]:
    s = get_series(ref, start, end)
    v = s.dropna()
    out: dict[str, Any] = {
        "series": str(SeriesRef.parse(ref)),
        "meta": series_meta(SeriesRef.parse(ref)),
        "n": int(len(s)),
        "n_missing": int(s.isna().sum()),
        "start": fmt_time(s.index[0]) if len(s) else None,
        "end": fmt_time(s.index[-1]) if len(s) else None,
        "sampling_interval": median_dt(s.index),
        "sampling_interval_unit": "s" if is_datetime_index(s.index) else "index units",
    }
    if len(v) == 0:
        return out
    q = v.quantile([0.01, 0.25, 0.5, 0.75, 0.99])
    t = _time_numeric(v.index)
    slope = float(np.polyfit(t, v.values, 1)[0]) if len(v) > 2 and np.ptp(t) > 0 else 0.0
    n3 = max(len(v) // 3, 1)
    out.update(
        {
            "mean": float(v.mean()),
            "std": float(v.std()),
            "min": float(v.min()),
            "max": float(v.max()),
            "quantiles": {f"p{int(k * 100)}": float(x) for k, x in q.items()},
            "linear_trend_per_unit_time": slope,
            "trend_time_unit": "hour" if is_datetime_index(s.index) else "index unit",
            "mean_first_third": float(v.iloc[:n3].mean()),
            "mean_last_third": float(v.iloc[-n3:].mean()),
        }
    )
    return out


def view_series(ref: str, start=None, end=None, max_points: int = 60) -> dict[str, Any]:
    s = get_series(ref, start, end)
    max_points = int(min(max(max_points, 5), 200))
    rows = downsample(s, max_points)
    return {
        "series": str(SeriesRef.parse(ref)),
        "n_raw_points": int(len(s)),
        "n_returned": int(len(rows)),
        "note": "bucket means (with min/max) when downsampled" if "min" in rows else "raw values",
        "rows": rows.to_dict(orient="records"),
    }


def plot_series(refs: list[str], start=None, end=None, title: str | None = None,
                result_overlay: str | None = None) -> str:
    """Render series (optionally a stored forecast overlay) to a PNG; return its path."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    from .results import load_result

    fig, axes = plt.subplots(len(refs), 1, figsize=(9, 2.2 * len(refs)), sharex=True, squeeze=False)
    for ax, ref in zip(axes[:, 0], refs):
        s = get_series(ref, start, end)
        ax.plot(s.index, s.values, lw=0.9)
        unit = series_meta(SeriesRef.parse(ref)).get("unit")
        ax.set_ylabel(f"{SeriesRef.parse(ref).column}" + (f" [{unit}]" if unit else ""), fontsize=8)
        ax.grid(alpha=0.3)
    if result_overlay:
        rec = load_result(result_overlay)
        p = rec["payload"]
        if rec["kind"] == "fc" and p.get("series") in refs:
            ax = axes[refs.index(p["series"]), 0]
            t = pd.to_datetime(p["time"]) if p.get("time_is_datetime") else np.asarray(p["time"])
            qs = p["quantiles"]
            ax.fill_between(t, p["values"][0], p["values"][-1], alpha=0.25, label=f"q{qs[0]}–q{qs[-1]}")
            ax.plot(t, p["values"][len(qs) // 2], lw=1.2, label="median forecast")
            ax.legend(fontsize=7)
    if title:
        fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    path = results_dir() / f"plot_{abs(hash((tuple(refs), start, end, result_overlay))) % 10**8}.png"
    fig.savefig(path, dpi=110)
    plt.close(fig)
    return str(path)
