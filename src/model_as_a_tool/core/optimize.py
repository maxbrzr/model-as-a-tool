"""Optimisation: suggest the most promising next trial when each trial is expensive.

Bayesian optimisation: a Gaussian process learns how the objective depends on the setpoints from the
trials so far (one row per trial), with its uncertainty. The next setpoints maximise the expected
improvement over the best trial, times the probability that every constraint holds (each constraint
column gets its own Gaussian process). Several suggestions are chosen one after another, each treating
the earlier ones as if their predicted result were already known ("kriging believer").
surrogate='tabpfn' uses TabPFN v2 (its worker) instead of the Gaussian process: mean and spread from its
quantiles; no setpoint_effect then, and no local refinement of the best candidate.
"""

from __future__ import annotations

import warnings
from typing import Any

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.stats import norm, qmc

from .data import SeriesRef, get_series, series_meta
from .results import save_result

# a GP fit that stops early is still usable; the warnings would only fill the server log
warnings.filterwarnings("ignore", module="sklearn.gaussian_process")

N_CANDIDATES = 4096


def _gp(X: np.ndarray, y: np.ndarray, kernel=None):
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import ConstantKernel, Matern, WhiteKernel

    if kernel is None:
        d = X.shape[1]
        kernel = (ConstantKernel(1.0, (1e-3, 1e3)) * Matern(np.full(d, 0.3), (1e-2, 1e2), nu=2.5)
                  + WhiteKernel(1e-2, (1e-6, 1.0)))
        return GaussianProcessRegressor(kernel, normalize_y=True, n_restarts_optimizer=5, random_state=0).fit(X, y)
    return GaussianProcessRegressor(kernel, normalize_y=True, optimizer=None).fit(X, y)


class _Surrogate:
    def __init__(self, kind: str, X: np.ndarray, y: np.ndarray, kernel=None):
        self.kind = kind
        if kind == "gp":
            self.m = _gp(X, y, kernel)
        else:
            from .tabular import TabRegressor

            self.m = TabRegressor().fit(X, y)

    def predict(self, U):
        U = np.atleast_2d(U)
        return self.m.predict(U, return_std=True) if self.kind == "gp" else self.m.predict_mean_sd(U)

    def refit(self, X, y):
        return _Surrogate(self.kind, X, y, self.m.kernel_ if self.kind == "gp" else None)


def _ei(mu, sd, best, xi=0.01):
    sd = np.maximum(sd, 1e-9)
    imp = mu - best - xi
    z = imp / sd
    return imp * norm.cdf(z) + sd * norm.pdf(z)


def suggest_next_setpoint(objective: str, setpoints: list[str], goal: str = "maximize",
                          bounds: dict[str, list[float]] | None = None,
                          constraints: list[dict[str, Any]] | None = None,
                          n_suggestions: int = 1, surrogate: str = "gp") -> dict[str, Any]:
    if goal not in ("maximize", "minimize"):
        raise ValueError("goal must be 'maximize' or 'minimize'")
    if surrogate not in ("gp", "tabpfn"):
        raise ValueError("surrogate must be 'gp' or 'tabpfn'")
    o = SeriesRef.parse(objective)
    qual = lambda c: c if "/" in c else f"{o.dataset}/{c}"  # noqa: E731
    sp = [qual(c) for c in setpoints]
    cons = [{**c, "series": qual(c["series"])} for c in (constraints or [])]
    for c in cons:
        if "max" not in c and "min" not in c:
            raise ValueError(f"constraint {c} needs 'max' or 'min'")
    cols = [str(o), *sp, *[c["series"] for c in cons]]
    df = pd.concat([get_series(c) for c in cols], axis=1)
    df.columns = cols
    df = df.dropna(subset=[str(o), *sp])
    n, d = len(df), len(sp)
    if n < 3:
        raise ValueError(f"only {n} complete trials; need at least 3")

    # search box: given bounds, else metadata limits, else the tried range widened by 10 %
    box = []
    for c in sp:
        b = (bounds or {}).get(c) or (bounds or {}).get(SeriesRef.parse(c).column)
        if b is None:
            meta = series_meta(SeriesRef.parse(c))
            lo, hi = float(df[c].min()), float(df[c].max())
            pad = 0.1 * (hi - lo or abs(hi) or 1.0)
            b = [meta.get("min", lo - pad), meta.get("max", hi + pad)]
        if not b[0] < b[1]:
            raise ValueError(f"bounds for {c} must be [low, high] with low < high, got {b}")
        box.append([float(b[0]), float(b[1])])
    box = np.array(box)
    scale = lambda x: (x - box[:, 0]) / (box[:, 1] - box[:, 0])  # noqa: E731
    unscale = lambda u: box[:, 0] + u * (box[:, 1] - box[:, 0])  # noqa: E731

    X = scale(df[sp].values)
    sign = 1.0 if goal == "maximize" else -1.0
    y = sign * df[str(o)].values
    gp = _Surrogate(surrogate, X, y)
    cgps = []
    for c in cons:
        ok = df[c["series"]].notna().values
        if ok.sum() < 3:
            raise ValueError(f"constraint {c['series']} is known in only {int(ok.sum())} trials")
        cgps.append((c, _Surrogate(surrogate, X[ok], df[c["series"]].values[ok])))

    def feasible_prob(U):
        p = np.ones(len(U))
        for c, g in cgps:
            m, s = g.predict(U)
            s = np.maximum(s, 1e-9)
            if "max" in c:
                p *= norm.cdf((c["max"] - m) / s)
            if "min" in c:
                p *= norm.cdf((m - c["min"]) / s)
        return p

    def trial_ok(row):
        return all((c.get("max") is None or row[c["series"]] <= c["max"])
                   and (c.get("min") is None or row[c["series"]] >= c["min"]) for c in cons)

    feas = np.array([trial_ok(r) for _, r in df.iterrows()])
    best_i = int(np.argmax(np.where(feas, y, -np.inf))) if feas.any() else int(np.argmax(y))

    cand0 = qmc.Sobol(d, seed=0).random(N_CANDIDATES)
    rng = np.random.default_rng(0)
    near = np.clip(X[np.argsort(-y)[:5]].repeat(100, 0) + rng.normal(0, 0.05, (500, d)), 0, 1)
    cand0 = np.vstack([cand0, near])

    suggestions, Xb, yb, g = [], X.copy(), y.copy(), gp
    best = float(y[best_i]) if feas.any() else float(np.max(y))
    for _ in range(max(1, min(int(n_suggestions), 10))):
        def score(U):
            m, s = g.predict(U)
            return _ei(m, s, best) * feasible_prob(np.atleast_2d(U))

        sc = score(cand0)
        starts = cand0[np.argsort(-sc)[:5]]
        top_u, top_s = starts[0], sc.max()
        for s0 in (starts if surrogate == "gp" else []):
            r = minimize(lambda u: -float(score(u)[0]), s0, method="L-BFGS-B", bounds=[(0, 1)] * d)
            if r.success and -r.fun > top_s:
                top_u, top_s = r.x, -r.fun
        m, s = gp.predict(top_u[None])  # report the model of the real trials only
        x = unscale(top_u)
        suggestions.append({
            "setpoints": {c: round(float(v), 6) for c, v in zip(sp, x)},
            "predicted": round(float(sign * m[0]), 6),
            "interval_90": sorted([round(float(sign * (m[0] - 1.645 * s[0])), 6),
                                   round(float(sign * (m[0] + 1.645 * s[0])), 6)]),
            "expected_improvement": round(float(_ei(m, s, best)[0]), 6),
            "prob_constraints_hold": round(float(feasible_prob(top_u[None])[0]), 3) if cons else None,
            "kind": "explore" if s[0] > 0.5 * np.std(y) else "exploit",
        })
        Xb, yb = np.vstack([Xb, top_u]), np.r_[yb, g.predict(top_u[None])[0]]
        g = gp.refit(Xb, yb)

    # where the model itself expects the best result (without the bonus for uncertainty)
    mu_all = gp.predict(cand0)[0]
    m_all = mu_all * np.where(feasible_prob(cand0) >= 0.5, 1, np.nan)
    j = int(np.nanargmax(m_all)) if np.isfinite(m_all).any() else int(np.argmax(mu_all))
    best_row = df.iloc[best_i]
    out = {
        "objective": str(o), "goal": goal, "n_trials": n, "setpoints": sp,
        "bounds": {c: [float(a), float(b)] for c, (a, b) in zip(sp, box)},
        "best_trial": {"setpoints": {c: float(best_row[c]) for c in sp}, "objective": float(best_row[str(o)]),
                       "meets_constraints": bool(feas[best_i]) if cons else None},
        "suggestions": suggestions,
        "best_predicted": {"setpoints": {c: round(float(v), 6) for c, v in zip(sp, unscale(cand0[j]))},
                           "predicted": round(float(sign * mu_all[j]), 6)},
        "surrogate": surrogate,
        "note": ("suggestions maximise expected improvement over best_trial (x probability that the constraints "
                 "hold): 'explore' = the model is unsure there, 'exploit' = predicted good. best_predicted is where "
                 "the model expects the best result now. setpoint_effect: a short length scale (< 0.3 of the range) "
                 "means the objective reacts strongly to that setpoint; > 3 means hardly at all. "
                 + (f"Only {n} trials for {d} setpoints: the model is rough, expect exploration. "
                    if n < 2 * d + 2 else "")
                 + "Check suggestions against safety limits before running them."),
    }
    if surrogate == "gp":
        k = gp.m.kernel_
        out["setpoint_effect"] = sorted(({"setpoint": c, "length_scale_in_range": round(float(v), 3)}
                                         for c, v in zip(sp, np.atleast_1d(k.k1.k2.length_scale))),
                                        key=lambda e: e["length_scale_in_range"])
        out["noise_share"] = round(float(k.k2.noise_level / (k.k1.k1.constant_value + k.k2.noise_level)), 3)
    out["result_id"] = save_result("bo", out, {"tool": "suggest_next_setpoint", "objective": str(o),
                                               "setpoints": sp, "goal": goal, "constraints": cons, "surrogate": surrogate,
                                               "bounds": out["bounds"]})
    return out
