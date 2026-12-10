"""More anomaly detectors for detect_anomalies, each scored against a normal reference.

  cusum           CUSUM control chart per signal: adds up small deviations, so a slow drift (a sensor
                  losing calibration) is caught long before any single value looks odd. Also estimates
                  when the drift began (the last time the sum was zero).
  ewma            EWMA control chart per signal: a smoothed mean with control limits; also for slow drift.
  matrix_profile  discords: each test window's distance to its nearest neighbour among the reference
                  windows (z-normalised shape). Catches unusual shapes, not level shifts.
  reconstruction  a foundation-model worker (moment, tspulse) rebuilds each point from its surroundings
                  (every point hidden once, in blocks of 8); a large error = unlike what the model expects.
  autoencoder     a small neural network learns to rebuild normal windows of all signals; a large
                  rebuild error means the window is unlike normal operation.

Each returns (score per test point, threshold, per-signal contributions, unit, extra info).
The noise level for the control charts is the reference's long-run spread (AR(1) and batch means), else
slowly wandering process signals raise alarms all the time.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd

MAX_WINDOWS = 4000  # reference and test windows each, for the matrix profile


def _long_run_sd(ref: pd.DataFrame) -> np.ndarray:
    """Spread that a mean over many points really has: the larger of the AR(1) estimate and the batch-means
    estimate (sd of the means of 10 blocks x sqrt(block length)), which also sees slow wander."""
    v = ref.values
    sd = v.std(0)
    out = []
    for j in range(v.shape[1]):
        if sd[j] <= 0:
            out.append(1.0)
            continue
        x = v[:, j] - v[:, j].mean()
        rho = float(np.clip(np.corrcoef(x[:-1], x[1:])[0, 1], 0, 0.95)) if len(x) > 3 else 0.0
        ar1 = sd[j] * np.sqrt((1 + rho) / (1 - rho))
        b = len(x) // 10
        batch = float(np.std([x[i * b:(i + 1) * b].mean() for i in range(10)], ddof=1) * np.sqrt(b)) if b >= 5 \
            else 0.0
        out.append(max(ar1, batch))
    return np.asarray(out)


def cusum(ref: pd.DataFrame, test: pd.DataFrame, threshold: float | None, k: float = 0.5):
    mu, sd = ref.values.mean(0), _long_run_sd(ref)
    u = (test.values - mu) / sd
    h = threshold or 5.0
    hi, lo = np.zeros_like(u), np.zeros_like(u)
    for i in range(len(u)):
        prev_hi = hi[i - 1] if i else 0.0
        prev_lo = lo[i - 1] if i else 0.0
        hi[i] = np.maximum(0, prev_hi + u[i] - k)
        lo[i] = np.maximum(0, prev_lo - u[i] - k)
    signed = np.where(hi >= lo, hi, -lo)
    score = np.abs(signed).max(1) / h
    onsets = {}
    for j, c in enumerate(test.columns):
        a = np.where(np.abs(signed[:, j]) > h)[0]
        if len(a):
            side = hi[:, j] if signed[a[0], j] > 0 else lo[:, j]
            zero = np.where(side[: a[0]] == 0)[0]
            onsets[c] = {"alarm": a[0], "onset": int(zero[-1] + 1) if len(zero) else 0,
                         "direction": "up" if signed[a[0], j] > 0 else "down"}
    return score, 1.0, signed / h, f"CUSUM / h (h={h} long-run sigmas, k={k})", onsets


def ewma(ref: pd.DataFrame, test: pd.DataFrame, threshold: float | None, lam: float = 0.1):
    mu, sd = ref.values.mean(0), _long_run_sd(ref)
    u = (test.values - mu) / sd
    z = np.zeros_like(u)
    for i in range(len(u)):
        z[i] = lam * u[i] + (1 - lam) * (z[i - 1] if i else 0.0)
    L = threshold or 3.0
    lim = L * np.sqrt(lam / (2 - lam))
    return np.abs(z).max(1) / lim, 1.0, z / lim, f"|EWMA| / control limit (L={L}, lambda={lam})", {}


def _znorm_windows(v: np.ndarray, m: int, stride: int) -> np.ndarray:
    w = np.lib.stride_tricks.sliding_window_view(v, m)[::stride]
    sd = w.std(1, keepdims=True)
    return (w - w.mean(1, keepdims=True)) / np.where(sd > 1e-12, sd, 1.0)


def _nn_dist(A: np.ndarray, B: np.ndarray, exclude: int | None = None) -> np.ndarray:
    """For each row of A, z-normalised Euclidean distance to its nearest row of B."""
    m = A.shape[1]
    out = np.empty(len(A))
    for s in range(0, len(A), 512):
        corr = A[s: s + 512] @ B.T / m
        if exclude is not None:  # self-join: skip trivial matches next to the window itself
            i = np.arange(s, min(s + 512, len(A)))[:, None]
            corr[np.abs(i - np.arange(len(B))[None]) < exclude] = -np.inf
        out[s: s + 512] = np.sqrt(np.maximum(2 * m * (1 - corr.max(1)), 0))
    return out


def matrix_profile(ref: pd.DataFrame, test: pd.DataFrame, threshold: float | None, window: int):
    m = int(window)
    if len(ref) < 3 * m or len(test) < m:
        raise ValueError(f"matrix_profile needs a reference of at least {3 * m} and a test of at least {m} "
                         f"points for window={m}")
    rs = max(1, (len(ref) - m + 1) // MAX_WINDOWS)
    ts = max(1, (len(test) - m + 1) // MAX_WINDOWS)
    d_test = np.zeros((len(test) - m + 1 + ts - 1) // ts)
    d_ref = np.zeros((len(ref) - m + 1 + rs - 1) // rs)
    per_series = []
    for c in ref.columns:
        R = _znorm_windows(ref[c].values.astype(float), m, rs)
        T = _znorm_windows(test[c].values.astype(float), m, ts)
        dt = _nn_dist(T, R)
        d_test += dt[: len(d_test)]
        d_ref += _nn_dist(R, R, exclude=max(1, m // (2 * rs)))[: len(d_ref)]
        per_series.append(dt[: len(d_test)])
    k = len(ref.columns)
    d_test, d_ref = d_test / k, d_ref / k
    thr = threshold or float(np.quantile(d_ref, 0.995) * 1.1)
    # a point's score: the worst window that covers it
    score = np.zeros(len(test))
    contrib = np.zeros((len(test), k))
    for i, d in enumerate(d_test):
        a = i * ts
        score[a: a + m] = np.maximum(score[a: a + m], d)
        for j in range(k):
            contrib[a: a + m, j] = np.maximum(contrib[a: a + m, j], per_series[j][i])
    return score, thr, contrib, f"distance to the nearest normal window of {m} points (z-normalised)", {}


def autoencoder(ref: pd.DataFrame, test: pd.DataFrame, threshold: float | None, window: int):
    from sklearn.neural_network import MLPRegressor

    m = int(max(1, min(window, 50)))
    mu, sd = ref.values.mean(0), ref.values.std(0)
    sd[sd == 0] = 1

    def wins(df):
        v = (df.values - mu) / sd
        if len(v) < m:
            raise ValueError(f"autoencoder needs at least window={m} points in reference and test")
        return np.lib.stride_tricks.sliding_window_view(v, m, axis=0).reshape(len(v) - m + 1, -1)

    R, T = wins(ref), wins(test)
    if len(R) > 20_000:
        R = R[np.linspace(0, len(R) - 1, 20_000).astype(int)]
    d = R.shape[1]
    code = max(2, min(16, d // 4))
    net = MLPRegressor(hidden_layer_sizes=(min(64, 2 * d), code, min(64, 2 * d)), max_iter=300,
                       early_stopping=True, random_state=0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        net.fit(R, R)
    err_r = ((net.predict(R) - R) ** 2).mean(1)
    rec = net.predict(T)
    err = ((rec - T) ** 2).reshape(len(T), m, -1)  # (windows, time, signals)
    w_err = err.mean((1, 2))
    thr = threshold or float(np.quantile(err_r, 0.995) * 1.5)
    score = np.zeros(len(test))
    contrib = np.zeros((len(test), len(ref.columns)))
    for i in range(len(T)):
        score[i: i + m] = np.maximum(score[i: i + m], w_err[i])
        contrib[i: i + m] = np.maximum(contrib[i: i + m], err[i].mean(0))
    return score, thr, contrib, f"rebuild error of {m}-point windows (autoencoder trained on the reference)", {}


def _recon_errors(b, v: np.ndarray, win: int = 512, block: int = 8, passes: int = 4) -> np.ndarray:
    """|value - reconstruction| per point; each point is hidden in exactly one of `passes` passes."""
    starts = list(range(0, max(1, len(v) - win + 1), win))
    if len(v) > win and starts[-1] + win < len(v):
        starts.append(len(v) - win)
    err = np.full(len(v), np.nan)
    for p in range(passes):
        wins, masks = [], []
        for a in starts:
            w = v[a: a + win]
            idx = np.arange(len(w))
            wins.append(w)
            masks.append((idx // block) % passes == p)
        recs = []
        for k in range(0, len(wins), 256):
            recs += b.reconstruct(wins[k: k + 256], masks[k: k + 256])
        for a, r, m in zip(starts, recs, masks):
            pos = a + np.where(m)[0]
            err[pos] = np.abs(v[pos] - r[m])
    return err


def reconstruction(ref: pd.DataFrame, test: pd.DataFrame, threshold: float | None, model: str | None):
    from ..backends import find_backend

    b = find_backend("reconstruct", model)
    sd = ref.values.std(0)
    sd[sd == 0] = 1
    e_ref = np.column_stack([_recon_errors(b, ref[c].values.astype(float)) for c in ref.columns]) / sd
    e_test = np.column_stack([_recon_errors(b, test[c].values.astype(float)) for c in test.columns]) / sd
    smooth = lambda e: pd.DataFrame(e).rolling(10, min_periods=1, center=True).mean().values  # noqa: E731
    r_s, t_s = smooth(e_ref), smooth(e_test)
    score = t_s.mean(1)
    thr = threshold or float(np.nanquantile(r_s.mean(1), 0.995) * 1.5)
    return score, thr, t_s, f"rebuild error by {b.name} (in reference std, smoothed over 10 points)", {}


DETECTORS: dict[str, Any] = {"cusum": cusum, "ewma": ewma, "matrix_profile": matrix_profile,
                             "autoencoder": autoencoder, "reconstruction": reconstruction}
