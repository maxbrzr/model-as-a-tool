"""Compare two benchmark runs case by case (same cases, e.g. Python only vs tool suite).

    uv run --extra eval python evals/compare.py logs/rul_python logs/rul_tools

Prints cases right, mean error, how often only one side was right (exact McNemar test), a paired
bootstrap 95 % interval for both differences (B - A), and tokens and tool calls per case.
A case without a usable answer counts as wrong and is left out of the error comparison.
"""

from __future__ import annotations

import glob
import sys

import numpy as np
from inspect_ai.log import read_eval_log
from scipy.stats import binomtest


def load(log_dir: str) -> tuple[dict, dict]:
    log = read_eval_log(sorted(glob.glob(f"{log_dir}/*.eval"))[-1])
    cases = {}
    for s in log.samples or []:
        sc = (s.scores or {}).get("benchmark_scorer")
        if sc is None:  # infrastructure error, no score: not the agent's fault
            continue
        ok = sc.value["correct"] == "C"
        cases[s.id] = {"ok": ok, "err": sc.value["error"] if sc.answer else None,
                       "tokens": sum(u.total_tokens for u in (s.model_usage or {}).values()),
                       "calls": sc.value["tool_calls"], "forced": sc.value["forced"], "answer": sc.answer}
    return cases, {"status": log.status, "model": log.eval.model, "n": len(log.samples or []), **(log.eval.metadata or {})}


def ci(d: np.ndarray, rng: np.random.Generator) -> tuple[float, float]:
    boots = d[rng.integers(0, len(d), (10_000, len(d)))].mean(1)
    return tuple(np.quantile(boots, [0.025, 0.975]))


def compare(a: dict, b: dict) -> dict:
    ids = sorted(a.keys() & b.keys())
    if not ids:
        raise SystemExit("the two runs share no scored cases")
    rng = np.random.default_rng(0)
    ok_a, ok_b = (np.array([x[i]["ok"] for i in ids], float) for x in (a, b))
    only_a, only_b = int(((ok_a == 1) & (ok_b == 0)).sum()), int(((ok_b == 1) & (ok_a == 0)).sum())
    out = {"n": len(ids), "right_A": int(ok_a.sum()), "right_B": int(ok_b.sum()), "only_A_right": only_a,
           "only_B_right": only_b, "diff_right": float((ok_b - ok_a).mean()), "diff_right_ci95": ci(ok_b - ok_a, rng),
           "mcnemar_p": float(binomtest(only_b, only_a + only_b).pvalue) if only_a + only_b else 1.0}
    both = [i for i in ids if a[i]["err"] is not None and b[i]["err"] is not None]
    if both:
        ea, eb = (np.array([x[i]["err"] for i in both], float) for x in (a, b))
        out |= {"n_err": len(both), "mean_err_A": float(ea.mean()), "mean_err_B": float(eb.mean()),
                "diff_err": float((eb - ea).mean()), "diff_err_ci95": ci(eb - ea, rng)}
    return out


def main(dir_a: str, dir_b: str) -> None:
    (a, ma), (b, mb) = load(dir_a), load(dir_b)
    for name, d, m, c in (("A", dir_a, ma, a), ("B", dir_b, mb, b)):
        print(f"{name} = {d}: condition={m.get('condition')} models={m.get('models')} {m['model']} status={m['status']}, "
              f"{len(c)}/{m['n']} cases scored, {sum(not x['answer'] for x in c.values())} without an answer, "
              f"{sum(x['forced'] for x in c.values()):.0f} forced reports")
    r = compare(a, b)
    lo, hi = r["diff_right_ci95"]
    print(f"\ncases compared: {r['n']}\nright: A {r['right_A']}, B {r['right_B']}  "
          f"(only A right {r['only_A_right']}, only B right {r['only_B_right']}, McNemar p = {r['mcnemar_p']:.3f})\n"
          f"difference B - A: {100 * r['diff_right']:+.0f} points, 95 % interval {100 * lo:+.0f} to {100 * hi:+.0f}")
    if "n_err" in r:
        lo, hi = r["diff_err_ci95"]
        print(f"mean error ({r['n_err']} cases with both answers): A {r['mean_err_A']:.1f}, B {r['mean_err_B']:.1f}, "
              f"B - A {r['diff_err']:+.1f} ({lo:+.1f} to {hi:+.1f})")
    ids = a.keys() & b.keys()
    for k in ("tokens", "calls"):
        print(f"{k} per case: A {np.mean([a[i][k] for i in ids]):.0f}, B {np.mean([b[i][k] for i in ids]):.0f}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
