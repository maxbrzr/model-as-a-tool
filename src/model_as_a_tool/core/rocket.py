"""MiniRocket features (Dempster, Schmidt, Webb 2021), own numpy implementation, no extra dependency.

84 fixed kernels of length 9 (weights -1, three of them 2), several dilations, biases taken from
quantiles of the training windows' convolution outputs; feature = share of positive values (PPV).
A ridge classifier on these features is a strong, fast time-series classifier.
"""

from __future__ import annotations

from itertools import combinations

import numpy as np

KERNELS = np.array([[2.0 if i in c else -1.0 for i in range(9)] for c in combinations(range(9), 3)])  # (84, 9)


def _dilations(m: int, max_d: int = 32) -> np.ndarray:
    top = np.log2(max(1, (m - 1) / 8))
    return np.unique(np.floor(2 ** np.linspace(0, top, min(max_d, int(top) + 1 if top >= 1 else 1)))).astype(int)


def _conv(x: np.ndarray, d: int) -> np.ndarray:
    """x: (n, m) -> (n, 84, m) 'same' convolution with dilation d (zero padding)."""
    n, m = x.shape
    pad = 4 * d
    xp = np.pad(x, ((0, 0), (pad, pad)))
    taps = np.stack([xp[:, k * d: k * d + m] for k in range(9)], axis=1)  # (n, 9, m)
    return np.einsum("kj,njm->nkm", KERNELS, taps)


def fit(X: np.ndarray, n_features: int = 2000, seed: int = 0) -> dict:
    """X: (n, m) training windows of one signal. Returns the biases per dilation."""
    rng = np.random.default_rng(seed)
    m = X.shape[1]
    dil = _dilations(m)
    per = max(1, n_features // (84 * len(dil)))
    q = np.linspace(0.1, 0.9, per)
    biases = []
    for d in dil:
        ex = X[rng.integers(len(X))][None]
        c = _conv(ex, d)[0]  # (84, m)
        biases.append(np.quantile(c, q, axis=1).T)  # (84, per)
    return {"dilations": dil, "biases": biases}


def transform(X: np.ndarray, params: dict) -> np.ndarray:
    feats = []
    for s in range(0, len(X), 256):
        chunk = X[s: s + 256]
        f = []
        for d, b in zip(params["dilations"], params["biases"]):
            c = _conv(chunk, d)  # (n, 84, m)
            f.append((c[:, :, None, :] > b[None, :, :, None]).mean(-1).reshape(len(chunk), -1))
        feats.append(np.concatenate(f, axis=1))
    return np.concatenate(feats, axis=0)
