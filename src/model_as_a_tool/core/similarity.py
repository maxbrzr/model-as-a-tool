"""Few-shot tools for operator examples: similarity search and example-based classification.

Operators describe problems by example ("it looked like this on Tuesday 14:00-15:00").
These tools turn such windows into answers without labelled training data:

  find_similar     where else does the data look like this window?
  classify_window  label windows (or scan a period) from a handful of labelled examples

Representations ("method"):
  shape      z-normalized raw values (the window's shape, independent of level/scale)
  features   per-series statistics (level, spread, slope, roughness, autocorrelation,
             spectral balance, kurtosis, crest factor); keeps level information
  embedding  foundation-model embeddings from a worker that supports them (e.g. chronos2)
  fft        the features plus the energy in 16 frequency bands (log scale), nearest neighbours as usual
             (gradient boosting on these features was worse on CWRU without an LLM: 25/40 vs 40/40)
  minirocket MiniRocket convolution features (core/rocket.py); classify_window trains a ridge classifier
  tabpfn     (classify_window only) the fft features, classified by TabPFN v2 (needs its worker)
  dtw        (find_similar only) dynamic time warping on z-normalised windows: shapes that match after
             stretching or shifting in time; the best 200 shape matches are re-ranked
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .data import fmt_time, get_frame, given, parse_time
from .results import save_result

MAX_CANDIDATES = 20_000
MAX_VALUES = 20_000_000  # values in all candidate windows together (160 MB); keeps the server alive


def _znorm(w: np.ndarray) -> np.ndarray:
    sd = w.std(axis=-1, keepdims=True)
    return (w - w.mean(axis=-1, keepdims=True)) / np.where(sd > 1e-12, sd, 1.0)


def _features(w: np.ndarray) -> np.ndarray:
    """w: (n_series, m) -> feature vector."""
    t = np.arange(w.shape[1]) - (w.shape[1] - 1) / 2
    feats = []
    for x in w:
        d = np.diff(x)
        sd = x.std()
        with np.errstate(invalid="ignore", divide="ignore"):  # a flat part has no autocorrelation
            ac1 = float(np.corrcoef(x[:-1], x[1:])[0, 1]) if sd > 1e-12 and len(x) > 2 else 0.0
        spec = np.abs(np.fft.rfft(x - x.mean())) ** 2
        half = len(spec) // 2
        hf = spec[half:].sum() / (spec.sum() + 1e-12)
        z = (x - x.mean()) / sd if sd > 1e-12 else np.zeros_like(x)
        kurt = float(np.mean(z ** 4))  # impulsiveness (bearing defects, knocks)
        crest = float(np.max(np.abs(x - x.mean())) / sd) if sd > 1e-12 else 0.0
        feats += [x.mean(), sd, float(np.dot(t, x) / np.dot(t, t)), x.max() - x.min(), d.std(), ac1, hf,
                  kurt, crest]
    return np.asarray(feats, dtype=float)


def _windows(df: pd.DataFrame, m: int, start=None, end=None, stride: int = 1):
    """Sliding windows of length m over [start, end]: (starts, array[n, n_series, m])."""
    sub = df.loc[parse_time(start, df.index): parse_time(end, df.index)] if given(start, end) else df
    v = sub.values.T  # (n_series, T)
    if v.shape[1] < m:
        return sub.index[:0], np.empty((0, v.shape[0], m))
    win = np.lib.stride_tricks.sliding_window_view(v, m, axis=1)[:, ::stride]  # (n_series, n, m)
    return sub.index[: v.shape[1] - m + 1][::stride], np.transpose(win, (1, 0, 2))


def _window(df: pd.DataFrame, start, end) -> np.ndarray:
    w = df.loc[parse_time(start, df.index): parse_time(end, df.index)].values.T
    if w.shape[1] < 4:
        raise ValueError(f"Window {start}..{end} has only {w.shape[1]} samples")
    return w


def _fft_bands(w: np.ndarray, n_bands: int = 16) -> np.ndarray:
    out = []
    for x in w:
        spec = np.abs(np.fft.rfft(x - x.mean())) ** 2
        edges = np.unique(np.linspace(1, len(spec), n_bands + 1).astype(int))
        bands = [spec[a:b].sum() for a, b in zip(edges[:-1], edges[1:])]
        bands += [0.0] * (n_bands - len(bands))
        out += list(np.log1p(np.asarray(bands) / (spec.sum() + 1e-12) * 1e3))
    return np.asarray(out)


def _dtw(q: np.ndarray, C: np.ndarray, band: int) -> np.ndarray:
    """DTW distance of query q (m,) to each candidate row of C (n, m), Sakoe-Chiba band, vectorised over C."""
    m = len(q)
    D = np.full((len(C), m + 1, m + 1), np.inf)
    D[:, 0, 0] = 0
    for i in range(1, m + 1):
        for j in range(max(1, i - band), min(m, i + band) + 1):
            cost = (q[i - 1] - C[:, j - 1]) ** 2
            D[:, i, j] = cost + np.minimum(np.minimum(D[:, i - 1, j], D[:, i, j - 1]), D[:, i - 1, j - 1])
    return np.sqrt(D[:, m, m] / m)


def _represent(wins: np.ndarray, method: str, model: str | None, refs: list[str],
               n_fit: int | None = None) -> np.ndarray:
    if method in ("shape", "dtw"):
        return _znorm(wins).reshape(len(wins), -1)
    if method == "features":  # nan_to_num: a flat stretch inside a window has no autocorrelation
        return np.nan_to_num(np.stack([_features(w) for w in wins]))
    if method in ("fft", "tabpfn"):
        return np.nan_to_num(np.stack([np.r_[_features(w), _fft_bands(w)] for w in wins]))
    if method == "minirocket":
        from . import rocket

        fit_part = wins[: n_fit or len(wins)]
        feats = []
        for i in range(wins.shape[1]):  # per signal, scaled with the fitting windows' level and spread
            mu, sd = fit_part[:, i].mean(), fit_part[:, i].std() or 1.0
            x = (wins[:, i] - mu) / sd
            feats.append(rocket.transform(x, rocket.fit((fit_part[:, i] - mu) / sd)))
        return np.concatenate(feats, axis=1)
    if method == "embedding":
        from ..backends import get_backend

        backend = get_backend(model or "chronos2")
        if not getattr(backend, "supports_embed", False):
            raise ValueError(f"{backend.name} provides no embeddings; use a worker with embeddings=true "
                             "(see list_models) or method='shape'/'features'")
        per_series = [backend.embed([w[i] for w in wins]) for i in range(wins.shape[1])]
        return np.concatenate(per_series, axis=1)
    raise ValueError("method must be 'shape', 'features', 'fft', 'minirocket', 'dtw' (find_similar), "
                     "'tabpfn' (classify_window) or 'embedding'")


def _standardize(train: np.ndarray, *others: np.ndarray):
    mu, sd = train.mean(0), train.std(0)
    sd[sd < 1e-12] = 1.0
    return [(x - mu) / sd for x in (train, *others)]


def find_similar(series: list[str], query_start, query_end, search_start=None, search_end=None,
                 top_k: int = 5, method: str = "features", model: str | None = None) -> dict[str, Any]:
    """Top-k non-overlapping windows that look most like the query window (same series)."""
    if method == "tabpfn":
        raise ValueError("tabpfn classifies (classify_window); for search use 'features', 'shape', 'dtw', 'fft', "
                         "'minirocket' or 'embedding'")
    df = get_frame(series)
    q = _window(df, query_start, query_end)
    m = q.shape[1]
    n_total = max(len(df) - m + 1, 1)
    stride = max(1, int(np.ceil(n_total / MAX_CANDIDATES)),
                 int(np.ceil(n_total * m * len(series) / MAX_VALUES)), m // 8 if method == "embedding" else 1)
    starts, wins = _windows(df, m, search_start, search_end, stride)
    if len(wins) == 0:
        raise ValueError("Search range is shorter than the query window")
    reps = _represent(np.concatenate([q[None], wins]), method, model, series)
    if method in ("features", "fft", "minirocket"):
        reps = np.concatenate(_standardize(reps), axis=0)
    rq, rw = reps[0], reps[1:]
    if method == "dtw":
        dist = np.sqrt(((rw - rq) ** 2).mean(axis=1))  # shape distance to pre-rank
        # DTW for the 200 best shape matches, plus 200 random windows for an honest median_distance
        rand = np.random.default_rng(0).choice(len(rw), min(200, len(rw)), replace=False)
        top = np.unique(np.r_[np.argsort(dist)[:200], rand])
        k = len(series)
        qz, wz = rq.reshape(k, m), rw[top].reshape(len(top), k, m)
        band = max(1, m // 10)
        dd = sum(_dtw(qz[i], wz[:, i], band) for i in range(k)) / k
        dist = np.full(len(rw), np.inf)
        dist[top] = dd
        dtw_background = float(np.median(dist[rand]))
    elif method == "embedding":
        rq_n, rw_n = rq / (np.linalg.norm(rq) + 1e-12), rw / (np.linalg.norm(rw, axis=1, keepdims=True) + 1e-12)
        dist = 1 - rw_n @ rq_n
    else:
        dist = np.sqrt(((rw - rq) ** 2).mean(axis=1))

    q0 = df.index.get_indexer([df.loc[parse_time(query_start, df.index):].index[0]])[0]
    pos = df.index.get_indexer(starts)
    order = np.argsort(dist)
    picked: list[int] = []
    for i in order:
        if not np.isfinite(dist[i]):
            break
        if abs(pos[i] - q0) < m:  # overlaps the query itself
            continue
        if any(abs(pos[i] - pos[j]) < m for j in picked):
            continue
        picked.append(i)
        if len(picked) >= top_k:
            break
    q_mean = q.mean(axis=1)
    matches = []
    for i in picked:
        w = wins[i]
        matches.append({"start": fmt_time(starts[i]), "end": fmt_time(df.index[pos[i] + m - 1]),
                        "distance": float(dist[i]),
                        "mean_vs_query": {s: float(w[k].mean() - q_mean[k]) for k, s in enumerate(series)}})
    background = dtw_background if method == "dtw" else float(np.median(dist))
    return {"series": series, "method": method, "query": [fmt_time(df.index[q0]), fmt_time(df.index[q0 + m - 1])],
            "window_samples": m, "candidates_compared": int(len(wins)),
            "median_distance": background,
            "note": "distance well below median_distance = a close match; shape ignores level and scale",
            "matches": matches}


def classify_window(series: list[str], examples: list[dict], start=None, end=None,
                    windows: list[dict] | None = None, method: str = "features", k: int = 3,
                    model: str | None = None) -> dict[str, Any]:
    """Label windows from a few labelled examples (k-nearest neighbours).

    examples: [{"label": "normal", "start": ..., "end": ...}, ...] (at least 2 labels). An example may name
    another "dataset" (e.g. a log of past incidents) with the same series names; its window is read there.
    Either classify given `windows` ([{"start", "end"}], resampled to the working length) or
    scan [start, end] with windows of half the shortest example's length. Windows far from every example are labelled 'unknown'.
    """
    df = get_frame(series)
    if len({e["label"] for e in examples}) < 2:
        raise ValueError("give examples for at least two labels (e.g. 'normal' and the fault)")
    def ex_frame(e):
        ds = e.get("dataset")
        if not ds:
            return df
        return get_frame([f"{ds}/{r.split('/', 1)[1]}" if "/" in r else f"{ds}/{r}" for r in series])

    ex_wins = [_window(ex_frame(e), e["start"], e["end"]) for e in examples]
    # Window length: half the shortest example, so every example yields several overlapping
    # training windows (a single window per label makes feature scaling meaningless).
    m = int(max(8, min(w.shape[1] for w in ex_wins) // 2))
    X, y = [], []
    for e, w in zip(examples, ex_wins):
        for s0 in range(0, w.shape[1] - m + 1, max(1, m // 4)):
            X.append(w[:, s0: s0 + m]); y.append(e["label"])
    X = np.stack(X)
    y = np.asarray(y)

    owner: list[int] = []  # which requested window each chunk belongs to
    if windows:
        # Keep the original sampling: cut each window into length-m chunks (resampling would destroy
        # high-frequency content, e.g. bearing vibration); short windows are stretched to m.
        chunks = []
        for wi, w in enumerate(windows):
            t = _window(df, w["start"], w["end"])
            if t.shape[1] >= m:
                for s0 in range(0, t.shape[1] - m + 1, max(1, m // 2)):
                    chunks.append(t[:, s0: s0 + m]); owner.append(wi)
            else:
                idx = np.linspace(0, t.shape[1] - 1, m)
                chunks.append(np.stack([np.interp(idx, np.arange(t.shape[1]), r) for r in t])); owner.append(wi)
        t_starts = [windows[o]["start"] for o in owner]
        t_ends = [windows[o]["end"] for o in owner]
        T = np.stack(chunks)
    else:
        starts, T = _windows(df, m, start, end, stride=max(1, m // 2))
        if len(T) == 0:
            raise ValueError("Scan range shorter than the example windows")
        if len(T) > 2000:
            raise ValueError(f"{len(T)} windows to scan; narrow start/end")
        pos = df.index.get_indexer(starts)
        t_starts = [fmt_time(s) for s in starts]
        t_ends = [fmt_time(df.index[p + m - 1]) for p in pos]

    if method == "dtw":
        raise ValueError("dtw is for find_similar; use 'shape', 'features', 'fft' or 'minirocket' here")
    reps = _represent(np.concatenate([X, T]), method, model, series, n_fit=len(X))
    rx, rt = reps[: len(X)], reps[len(X):]
    if method != "shape":
        rx, rt = _standardize(rx, rt)
    trained = None  # minirocket: a ridge classifier trained on the example windows instead of kNN votes
    if method == "minirocket":
        from sklearn.linear_model import RidgeClassifierCV

        trained = RidgeClassifierCV(alphas=np.logspace(-3, 3, 10)).fit(rx, y)
    elif method == "tabpfn":
        from .tabular import TabClassifier

        trained = TabClassifier(model).fit(rx, y)
    d_xx = np.sqrt(((rx[:, None] - rx[None]) ** 2).mean(-1))
    np.fill_diagonal(d_xx, np.inf)
    same = y[:, None] == y[None]
    nn_same = np.where(same, d_xx, np.inf).min(1)
    radius = float(np.nanmax(np.where(np.isfinite(nn_same), nn_same, np.nan))) if np.isfinite(nn_same).any() \
        else float(np.median(d_xx[np.isfinite(d_xx)]))
    unknown_at = 2.0 * radius if radius > 0 else np.inf

    d = np.sqrt(((rt[:, None] - rx[None]) ** 2).mean(-1))  # (n_targets, n_train)
    k = int(max(1, min(k, len(X))))
    labels = sorted({str(v) for v in y})
    results = []
    if trained is not None:
        if hasattr(trained, "predict_proba"):
            P = trained.predict_proba(rt)
        else:
            dec = np.atleast_2d(trained.decision_function(rt))
            if dec.shape[0] == 1 and len(trained.classes_) == 2:
                dec = np.c_[-dec.ravel(), dec.ravel()]
            elif dec.shape[1] == 1:
                dec = np.c_[-dec[:, 0], dec[:, 0]]
            e = np.exp(dec - dec.max(1, keepdims=True))
            P = e / e.sum(1, keepdims=True)
        cls = [str(c) for c in trained.classes_]
    for i in range(len(rt)):
        nn = np.argsort(d[i])[:k]
        w = 1 / (d[i, nn] + 1e-9)
        probs = {lab: float(w[y[nn] == lab].sum() / w.sum()) for lab in labels} if trained is None else \
            {lab: float(P[i, cls.index(lab)]) if lab in cls else 0.0 for lab in labels}
        best = max(probs, key=probs.get)
        label = best if d[i, nn[0]] <= unknown_at else "unknown"
        results.append({"start": t_starts[i], "end": t_ends[i], "label": label,
                        "confidence": round(probs[best], 3), "nearest_example_distance": float(d[i, nn[0]])})

    out: dict[str, Any] = {"series": series, "method": method, "window_samples": m,
                           "n_training_windows": int(len(X)), "labels": labels,
                           "unknown_threshold": float(unknown_at)}
    if windows:  # combine the chunk votes of each requested window
        merged = []
        for wi, w in enumerate(windows):
            rows = [r for r, o in zip(results, owner) if o == wi]
            votes: dict[str, float] = {}
            for r in rows:
                votes[r["label"]] = votes.get(r["label"], 0.0) + r["confidence"]
            label = max(votes, key=votes.get)
            merged.append({"start": w["start"], "end": w["end"], "label": label,
                           "confidence": round(votes[label] / sum(votes.values()), 3), "n_chunks": len(rows),
                           "chunk_labels": {k: sum(r["label"] == k for r in rows) for k in votes}})
        out["results"] = merged
    else:  # merge consecutive scan windows with the same label into segments
        segs: list[dict] = []
        for r in results:
            if segs and segs[-1]["label"] == r["label"]:
                segs[-1]["end"] = r["end"]
                segs[-1]["n_windows"] += 1
                segs[-1]["mean_confidence"] += r["confidence"]
            else:
                segs.append({"start": r["start"], "end": r["end"], "label": r["label"], "n_windows": 1,
                             "mean_confidence": r["confidence"]})
        for s in segs:
            s["mean_confidence"] = round(s["mean_confidence"] / s["n_windows"], 3)
        out["segments"] = segs
        out["label_share"] = {str(lab): float(np.mean([r["label"] == lab for r in results]))
                              for lab in labels + ["unknown"]}
    out["result_id"] = save_result("cls", {"results": results}, {"tool": "classify_window", "series": series,
                                                                  "examples": examples, "method": method})
    return out
