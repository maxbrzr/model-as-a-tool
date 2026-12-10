"""Anomaly and change-point detection.

All detectors compare a *test* window against a *reference* window that is
assumed normal (default: first 25% of the data, test = the rest). They return
events (runs of flagged points), not raw score arrays; scores are stored
under the result id.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd
from scipy.stats import chi2

from ..backends import get_backend
from .detectors import DETECTORS
from .data import SeriesRef, fmt_time, get_frame, given, parse_time, resample
from .results import save_result

METHODS = ("zscore", "forecast_band", "hotelling_t2", "isolation_forest", "cusum", "ewma", "matrix_profile",
           "autoencoder", "reconstruction")
FEATURES = ("value", "rolling_std")


def _split(df: pd.DataFrame, reference_start, reference_end, start, end):
    idx = df.index
    if reference_end is None and reference_start is None:
        cut = idx[max(int(len(idx) * 0.25), 10)]
        ref = df.loc[:cut].iloc[:-1]
        test = df.loc[cut:]
    else:
        ref = df.loc[parse_time(reference_start, idx): parse_time(reference_end, idx)]
        test = df.loc[parse_time(start, idx): parse_time(end, idx)] if given(start, end) else \
            df.loc[ref.index[-1]:].iloc[1:]
    if len(ref) < 10 or len(test) < 1:
        raise ValueError(f"Reference ({len(ref)}) or test ({len(test)}) window too small")
    return ref, test


def _events(idx, score, flag, min_run, contrib=None, columns=None) -> list[dict]:
    """Group flagged points into events; merge runs separated by < min_run."""
    events, i, n = [], 0, len(flag)
    while i < n:
        if not flag[i]:
            i += 1
            continue
        j, gap = i, 0
        k = i
        while k < n and gap < min_run:
            if flag[k]:
                j, gap = k, 0
            else:
                gap += 1
            k += 1
        if j - i + 1 >= min_run:
            seg = slice(i, j + 1)
            p = i + int(np.nanargmax(score[seg]))
            ev = {"start": fmt_time(idx[i]), "end": fmt_time(idx[j]), "n_points": int(j - i + 1),
                  "flagged_fraction": float(flag[seg].mean()), "peak_time": fmt_time(idx[p]),
                  "peak_score": float(score[p])}
            if contrib is not None:
                c = contrib[p]
                order = np.argsort(-np.abs(c))[:5]
                ev["top_contributors_at_peak"] = {columns[o]: float(c[o]) for o in order}
            events.append(ev)
        i = j + 1 if j >= i else i + 1
    return events


def detect_anomalies(refs: list[str], method: str = "zscore", reference_start=None, reference_end=None,
                     reference_series: list[str] | None = None,
                     start=None, end=None, threshold: float | None = None, min_run: int = 3,
                     model: str = "auto", chunk: int = 32, resample_every: float | None = None,
                     feature: str = "value", window: int = 20) -> dict[str, Any]:
    if method not in METHODS:
        raise ValueError(f"method must be one of {METHODS}")
    if feature not in FEATURES:
        raise ValueError(f"feature must be one of {FEATURES}")

    def feat(frame: pd.DataFrame) -> pd.DataFrame:
        # rolling_std: detect periods where a signal gets noisier/rougher (vibration, cavitation, loose parts)
        return frame.rolling(window, min_periods=max(3, window // 2)).std().dropna() \
            if feature == "rolling_std" else frame

    df = get_frame(refs)
    if resample_every:
        df = pd.concat([resample(df[c], resample_every) for c in df.columns], axis=1).dropna()
    df = feat(df)
    if reference_series:
        # Reference = a separate known-good run (same signals, e.g. another dataset), test = this run.
        if len(reference_series) != len(refs):
            raise ValueError("reference_series must list the same signals as series, in the same order")
        ref = get_frame(reference_series, reference_start, reference_end)
        if resample_every:
            ref = pd.concat([resample(ref[c], resample_every) for c in ref.columns], axis=1).dropna()
        ref = feat(ref)
        ref.columns = df.columns
        test = df.loc[parse_time(start, df.index): parse_time(end, df.index)] if given(start, end) else df
        if len(ref) < 10 or len(test) < 1:
            raise ValueError(f"Reference ({len(ref)}) or test ({len(test)}) window too small")
    else:
        ref, test = _split(df, reference_start, reference_end, start, end)
    cols = list(df.columns)
    contrib = None
    unit = "score"

    if method == "zscore":
        mu, sd = ref.mean(), ref.std().replace(0, np.nan)
        z = ((test - mu) / sd).fillna(0).values
        score = np.abs(z).max(axis=1)
        contrib, thr, unit = z, threshold or 4.0, "max |z| vs reference"
    elif method == "hotelling_t2":
        mu = ref.mean().values
        cov = np.cov(ref.values, rowvar=False).reshape(len(cols), len(cols))
        inv = np.linalg.pinv(cov + 1e-9 * np.eye(len(cols)))
        d = test.values - mu
        score = np.einsum("ij,jk,ik->i", d, inv, d)
        sd = np.sqrt(np.diag(cov))
        contrib = d / np.where(sd > 0, sd, 1)
        thr, unit = threshold or float(chi2.ppf(0.999, df=len(cols))), "Hotelling T²"
    elif method == "isolation_forest":
        from sklearn.ensemble import IsolationForest

        mu, sd = ref.mean(), ref.std().replace(0, 1)
        f = IsolationForest(n_estimators=200, random_state=0).fit(((ref - mu) / sd).values)
        score = -f.score_samples(((test - mu) / sd).values)
        ref_score = -f.score_samples(((ref - mu) / sd).values)
        contrib = ((test - mu) / sd).values
        thr, unit = threshold or float(np.quantile(ref_score, 0.995)), "isolation score"
    elif method in DETECTORS:
        extra_args = (window,) if method in ("matrix_profile", "autoencoder") else \
            (None if model == "auto" else model,) if method == "reconstruction" else ()
        score, thr, contrib, unit, onsets = DETECTORS[method](ref, test, threshold, *extra_args)
    else:  # forecast_band: rolling chunked forecasts, univariate per series
        if len(cols) != 1:
            raise ValueError("forecast_band works on one series; call it per series")
        backend = get_backend(model)
        y_all = df.iloc[:, 0].values.astype(float)
        t0 = df.index.get_loc(test.index[0])
        n_test = len(test)
        n_chunks = int(np.ceil(n_test / chunk))
        if n_chunks > 60:
            raise ValueError(f"{n_chunks} forecast chunks needed; raise chunk or set resample_every")
        q = [0.01, 0.5, 0.99]
        lo, mid, hi = (np.empty(n_test) for _ in range(3))
        for c in range(n_chunks):
            a, b = c * chunk, min((c + 1) * chunk, n_test)
            pred = backend.predict(y_all[: t0 + a][-backend.max_context:], b - a, q)
            lo[a:b], mid[a:b], hi[a:b] = pred
        y = test.iloc[:, 0].values
        half = np.maximum((hi - lo) / 2, 1e-12)
        score = np.abs(y - mid) / half  # >1 means outside the 1–99% band
        contrib = ((y - mid) / half)[:, None]
        thr, unit = threshold or 1.0, f"|y - median| / half 1–99% band ({backend.name})"

    flag = score > thr
    events = _events(test.index, score, flag, max(1, min_run), contrib, cols)
    drift = None
    if method == "cusum" and onsets:
        drift = [{"series": c, "direction": o["direction"], "estimated_onset": fmt_time(test.index[o["onset"]]),
                  "alarm": fmt_time(test.index[o["alarm"]])} for c, o in sorted(onsets.items(),
                                                                                  key=lambda kv: kv[1]["alarm"])]
    rid = save_result("an", {"series": cols, "method": method, "time": [fmt_time(t) for t in test.index],
                             "score": score, "threshold": thr},
                      {"tool": "detect_anomalies", "refs": refs, "method": method,
                       "reference": [fmt_time(ref.index[0]), fmt_time(ref.index[-1])],
                       "test": [fmt_time(test.index[0]), fmt_time(test.index[-1])]})
    return {
        "result_id": rid,
        "method": method,
        "feature": feature if feature == "value" else f"rolling_std over {window} samples",
        "score_unit": unit,
        "threshold": thr,
        "reference_window": [fmt_time(ref.index[0]), fmt_time(ref.index[-1])],
        "test_window": [fmt_time(test.index[0]), fmt_time(test.index[-1])],
        "fraction_flagged": float(flag.mean()),
        "n_events": len(events),
        "first_event_start": events[0]["start"] if events else None,
        "events": events,
        **({"drift_onsets": drift} if drift else {}),
    }


def detect_change_points(ref: str, start=None, end=None, kind: str = "mean", penalty_scale: float = 3.0,
                         min_size: int = 10, max_points: int = 3000,
                         min_effect_sigma: float = 6.0) -> dict[str, Any]:
    """PELT change points. kind: 'mean' (level), 'mean_var' (level+variance), 'slope' (trend).

    min_effect_sigma drops change points whose mean shift is below that many noise sigmas.
    """
    import ruptures as rpt

    from .data import get_series

    cost = {"mean": "l2", "mean_var": "normal", "slope": "clinear"}.get(kind)
    if cost is None:
        raise ValueError("kind must be 'mean', 'mean_var' or 'slope'")
    s = get_series(ref, start, end).dropna()
    stride = max(1, int(np.ceil(len(s) / max_points)))
    s_ds = s.iloc[::stride] if stride > 1 else s
    y = s_ds.values.astype(float)
    n = len(y)
    # Noise level = median spread in short, linearly detrended blocks. First differences would
    # underestimate it for integrating signals (controller outputs); a global spread would include
    # the shifts themselves. Flat blocks (saturated or stuck) are ignored.
    w = max(25, n // 50)
    tt = np.arange(w)
    resid_blocks, stds = [], []
    for k in range(0, n - w + 1, w):
        blk = y[k: k + w]
        r_blk = blk - np.polyval(np.polyfit(tt, blk, 1), tt)
        resid_blocks.append(r_blk)
        if np.std(r_blk) > 1e-12:
            stds.append(np.std(r_blk))
    sigma = float(np.median(stds)) if stds else (float(np.std(y)) or 1.0)
    resid = np.concatenate(resid_blocks) if resid_blocks else y - y.mean()
    # Autocorrelated noise makes PELT see change points everywhere; inflate the penalty by the
    # variance factor of an AR(1) process fitted to the residuals.
    r = resid[np.isfinite(resid)]
    rho = float(np.clip(np.corrcoef(r[:-1], r[1:])[0, 1], 0.0, 0.95)) if len(r) > 3 else 0.0
    pen = penalty_scale * np.log(n) * (2.0 if cost == "normal" else sigma**2) * (1 + rho) / (1 - rho)
    signal = y[:, None]
    algo = rpt.Pelt(model=cost, min_size=max(2, min_size // stride), jump=1).fit(signal)
    bkps = [b for b in algo.predict(pen=pen) if b < n]

    # Drop statistically detectable but practically small shifts, smallest first.
    def effects(bk):
        e = [0, *bk, n]
        return [abs(y[b: e[k + 2]].mean() - y[e[k]: b].mean()) / sigma for k, b in enumerate(bk)]

    while bkps and min(eff := effects(bkps)) < min_effect_sigma:
        bkps.pop(int(np.argmin(eff)))
    seg_edges = [0, *bkps, n]
    cps = []
    for k, b in enumerate(bkps):
        before, after = y[seg_edges[k]: b], y[b: seg_edges[k + 2]]
        cps.append({"time": fmt_time(s_ds.index[b]),
                    "mean_before": float(before.mean()), "mean_after": float(after.mean()),
                    "delta": float(after.mean() - before.mean()),
                    "delta_in_noise_sigmas": float((after.mean() - before.mean()) / sigma) if sigma else None,
                    "std_before": float(before.std()), "std_after": float(after.std())})
    out = {"series": str(SeriesRef.parse(ref)), "kind": kind, "noise_sigma": float(sigma),
           "n_change_points": len(cps)}
    if len(cps) > 10:
        cps = sorted(sorted(cps, key=lambda c: -abs(c["delta_in_noise_sigmas"] or 0))[:10],
                     key=lambda c: c["time"] if isinstance(c["time"], float) else str(c["time"]))
        out["note"] = ("Many change points (gradual drift or ramp?). Showing the 10 largest; "
                       "try kind='slope' or a higher penalty_scale.")
    out["change_points"] = cps
    return out
