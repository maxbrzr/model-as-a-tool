"""Remaining useful life from run-to-failure histories of similar units.

Two estimators, both trained only on the given fleet (units that ran until failure):

  regression  ridge regression from the (smoothed) sensors to a capped RUL target: early in life
              units look healthy and the exact RUL is unknowable, so the target is min(RUL, cap).
  similarity  a 1-D health index (regression of life fraction on the sensors) for every unit; the
              unit's recent trajectory is matched against each fleet unit's, RUL = what that
              fleet unit had left at the matching point.

recommended_rul is the regression estimate; the similarity estimate is returned as context.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from .data import load_dataset
from .results import save_result


def _signals(fleet: list[pd.DataFrame], unit: pd.DataFrame, signals: list[str] | None) -> list[str]:
    cols = signals or [c for c in unit.columns if pd.api.types.is_numeric_dtype(unit[c])]
    allf = pd.concat(fleet)
    keep = []
    for c in cols:
        if c not in allf or allf[c].std() < 1e-9:
            continue
        # Informative = moves with age in the fleet.
        frac = np.concatenate([np.linspace(0, 1, len(f)) for f in fleet])
        if abs(np.corrcoef(allf[c].values, frac)[0, 1]) > 0.2:
            keep.append(c)
    if not keep:
        raise ValueError("No signal changes with age in the fleet; pass `signals` explicitly")
    return keep


def _ridge(X: np.ndarray, y: np.ndarray, alpha: float = 1.0) -> np.ndarray:
    Xb = np.c_[X, np.ones(len(X))]
    reg = alpha * np.eye(Xb.shape[1])
    reg[-1, -1] = 0
    return np.linalg.solve(Xb.T @ Xb + reg, Xb.T @ y)


def estimate_rul(unit: str, fleet: list[str], signals: list[str] | None = None, smooth: int = 10,
                 cap: int | None = None, window: int = 30) -> dict[str, Any]:
    """unit / fleet: dataset names, one row per cycle (or time step), fleet units ran until failure."""
    if len(fleet) < 2:
        raise ValueError("Give at least 2 run-to-failure fleet datasets")
    fl = [load_dataset(f).dropna(how="all") for f in fleet]
    u = load_dataset(unit).dropna(how="all")
    cols = _signals(fl, u, signals)
    lives = np.array([len(f) for f in fl])
    cap = int(cap or np.percentile(lives, 25) * 0.6)

    mu = pd.concat(fl)[cols].mean()
    sd = pd.concat(fl)[cols].std().replace(0, 1)

    def prep(df):
        return ((df[cols] - mu) / sd).rolling(smooth, min_periods=1).mean().values

    Xf = [prep(f) for f in fl]
    Xu = prep(u)

    # 1) regression on capped RUL
    y = np.concatenate([np.minimum(np.arange(len(f))[::-1], cap) for f in fl]).astype(float)
    w = _ridge(np.concatenate(Xf), y)
    reg = float(np.clip(np.r_[Xu[-1], 1] @ w, 0, None))
    # Leave-one-out spread on the fleet's own last `window` cycles, for an honest error bar.
    loo = []
    for i in range(len(fl)):
        wi = _ridge(np.concatenate([x for j, x in enumerate(Xf) if j != i]),
                    np.concatenate([np.minimum(np.arange(len(f))[::-1], cap) for j, f in enumerate(fl) if j != i]))
        pred = np.c_[Xf[i], np.ones(len(Xf[i]))] @ wi
        true = np.minimum(np.arange(len(fl[i]))[::-1], cap)
        loo.append(np.abs(pred - true)[true < cap].mean() if (true < cap).any() else np.nan)

    # 2) similarity on a health index (0 = new, 1 = failed)
    frac = np.concatenate([np.linspace(0, 1, len(f)) for f in fl])
    wh = _ridge(np.concatenate(Xf), frac)
    hi_f = [np.c_[x, np.ones(len(x))] @ wh for x in Xf]
    hi_u = np.c_[Xu, np.ones(len(Xu))] @ wh
    L = int(min(window, len(hi_u)))
    tail = hi_u[-L:]
    matches = []
    for name, h, life in zip(fleet, hi_f, lives):
        if len(h) < L:
            continue
        ends = np.arange(L, len(h) + 1)
        sse = np.array([np.mean((h[e - L: e] - tail) ** 2) for e in ends])
        k = int(np.argmin(sse))
        matches.append({"fleet_unit": name, "life": int(life), "match_end": int(ends[k]),
                        "rul": int(life - ends[k]), "fit_mse": float(sse[k])})
    if not matches:
        raise ValueError("Unit history longer than every fleet unit's; lower `window`")
    m_w = np.array([1 / (m["fit_mse"] + 1e-6) for m in matches])
    ruls = np.array([m["rul"] for m in matches], dtype=float)
    sim = float(np.sum(m_w * ruls) / np.sum(m_w))

    capped = reg >= 0.9 * cap
    out = {
        "unit": unit, "cycles_so_far": int(len(u)), "signals_used": cols,
        "fleet_lives": {"min": int(lives.min()), "median": float(np.median(lives)), "max": int(lives.max())},
        "regression": {"rul": round(reg, 1), "cap": cap, "at_cap": bool(capped),
                       "loo_mean_abs_error_below_cap": round(float(np.nanmean(loo)), 1)},
        "similarity": {"rul": round(sim, 1), "range": [int(ruls.min()), int(ruls.max())],
                       "matches": sorted(matches, key=lambda m: m["fit_mse"])},
        "health_index_now": round(float(hi_u[-1]), 3),
        # The regression estimate alone: on held-out training engines (scripts/rul_dev.py) it beat the
        # mean of regression and similarity (about 59 % vs 53 % within 20 cycles, no upward bias).
        "recommended_rul": round(reg, 1),
        "note": ("regression is near its cap: the unit still looks healthy, the RUL is probably at least "
                 "about the cap and cannot be pinned down more closely from the sensors yet"
                 if capped else "regression estimate; the similarity estimate is extra context and less accurate")
                + ". health_index 0 = new, 1 = at failure (fleet scale).",
    }
    out["result_id"] = save_result("rul", out, {"tool": "estimate_rul", "unit": unit, "fleet": fleet,
                                                "signals": signals, "smooth": smooth, "cap": cap})
    return out
