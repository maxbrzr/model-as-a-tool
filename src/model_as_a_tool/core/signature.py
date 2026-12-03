"""How did each signal change? Classify the change pattern per series (step, drift, variance,
oscillation, stick-slip) against a normal reference. Two faults that move the same variables often
differ in *how* they move them (e.g. a temperature step vs random variation vs a sticking valve)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import kurtosis

from .data import fmt_time, get_frame, given, parse_time
from .results import save_result

PATTERNS = ("unchanged", "step", "drift", "variance_increase", "oscillation", "stick_slip")


def _acf_peak(x: np.ndarray, max_lag: int) -> tuple[float, int | None]:
    """Highest autocorrelation after the first zero crossing -> (value, period in samples)."""
    x = x - x.mean()
    if len(x) < 8 or x.std() == 0:
        return 0.0, None
    f = np.fft.rfft(x, n=2 * len(x))
    acf = np.fft.irfft(f * np.conj(f))[: max_lag + 1]
    acf = acf / acf[0]
    neg = np.where(acf < 0)[0]
    if not len(neg):
        return 0.0, None
    lag = neg[0] + int(np.argmax(acf[neg[0]:]))
    return float(acf[lag]), int(lag)


def _features(r: np.ndarray, t: np.ndarray) -> dict[str, Any]:
    sd = r.std() or 1e-12
    q = max(len(t) // 4, 2)
    early, late = (t[:q].mean() - r.mean()) / sd, (t[-q:].mean() - r.mean()) / sd
    x = np.arange(len(t))
    slope, icpt = np.polyfit(x, t, 1)
    resid = t - (slope * x + icpt)
    d_r, d_t = np.diff(r), np.diff(t)
    max_lag = max(4, len(t) // 3)
    osc_t, period = _acf_peak(resid, max_lag)
    osc_r, _ = _acf_peak(r - np.polyval(np.polyfit(np.arange(len(r)), r, 1), np.arange(len(r))), max_lag)
    return {
        "mean_shift_z": float((t.mean() - r.mean()) / sd),
        "shift_early_z": float(early), "shift_late_z": float(late),
        "trend_z": float(slope * len(t) / sd),            # change explained by a straight line, in ref SDs
        "std_ratio": float(resid.std() / sd),              # spread after removing the trend
        "roughness_ratio": float(d_t.std() / (d_r.std() or 1e-12)),  # high-frequency variation
        "oscillation": float(osc_t), "oscillation_ref": float(osc_r),
        "period_samples": period,
        "diff_kurtosis": float(kurtosis(d_t)) if len(d_t) > 3 else 0.0,  # jumpy (stick-slip) moves
        "diff_kurtosis_ref": float(kurtosis(d_r)) if len(d_r) > 3 else 0.0,
        "n_jumps": int((np.abs(d_t) > 4 * (d_r.std() or 1e-12)).sum()),  # moves > 4x a normal step
    }


def _pattern(f: dict[str, Any]) -> str:
    shift, std, rough = abs(f["mean_shift_z"]), f["std_ratio"], f["roughness_ratio"]
    if shift < 2 and std < 1.5 and abs(f["trend_z"]) < 2:
        return "unchanged"
    if std >= 1.5 and f["n_jumps"] >= 5 and f["diff_kurtosis"] > max(5.0, 2 * f["diff_kurtosis_ref"] + 2):
        return "stick_slip"
    if std >= 1.5 and f["oscillation"] > max(0.4, f["oscillation_ref"] + 0.2):
        return "oscillation"
    if std >= 2 and shift < 2 * std:
        return "variance_increase"
    late, early = abs(f["shift_late_z"]), abs(f["shift_early_z"])
    if abs(f["trend_z"]) >= 2 and late > 2 * max(early, 0.5) and std < 2:
        return "drift"
    return "step"


def characterize_change(refs: list[str], start=None, end=None, reference_start=None, reference_end=None,
                        reference_series: list[str] | None = None, top: int = 10) -> dict[str, Any]:
    """Per series: how the test window [start, end] differs from the reference (a window of the same
    series, or a separate normal run via reference_series). Sorted by strength of change."""
    df = get_frame(refs)
    test = df.loc[parse_time(start, df.index): parse_time(end, df.index)] if given(start, end) else df
    if reference_series:
        if len(reference_series) != len(refs):
            raise ValueError("reference_series must list the same signals as series, in the same order")
        ref = get_frame(reference_series, reference_start, reference_end)
        ref.columns = df.columns
    elif reference_start is not None or reference_end is not None:
        ref = df.loc[parse_time(reference_start, df.index): parse_time(reference_end, df.index)]
    else:
        raise ValueError("give a reference: reference_start/reference_end or reference_series")
    if len(ref) < 20 or len(test) < 8:
        raise ValueError(f"Reference ({len(ref)}) or test ({len(test)}) window too small")

    rows = []
    for c in df.columns:
        r, t = ref[c].dropna().values.astype(float), test[c].dropna().values.astype(float)
        if len(r) < 20 or len(t) < 8:
            continue
        f = _features(r, t)
        strength = max(abs(f["mean_shift_z"]), abs(f["trend_z"]), f["std_ratio"] - 1, f["roughness_ratio"] - 1)
        rows.append({"series": str(c), "pattern": _pattern(f), "strength": float(strength),
                     **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in f.items()}})
    rows.sort(key=lambda x: -x["strength"])
    counts = pd.Series([x["pattern"] for x in rows]).value_counts().to_dict() if rows else {}
    rid = save_result("sig", {"rows": rows}, {"tool": "characterize_change", "refs": refs,
                                              "test": [fmt_time(test.index[0]), fmt_time(test.index[-1])]})
    return {
        "result_id": rid,
        "test_window": [fmt_time(test.index[0]), fmt_time(test.index[-1])],
        "reference_window": [fmt_time(ref.index[0]), fmt_time(ref.index[-1])],
        "pattern_counts": counts,
        "patterns": "step = level jump that stays; drift = growing ramp; variance_increase = noisier, "
                    "same level; oscillation = periodic swings (period_samples); stick_slip = holds, then "
                    "jumps (heavy-tailed changes); strength/z values in reference standard deviations",
        "changed": rows[:top],
        "n_unchanged": sum(x["pattern"] == "unchanged" for x in rows),
    }
