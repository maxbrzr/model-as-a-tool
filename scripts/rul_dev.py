"""Development set for estimate_rul, built only from C-MAPSS FD001 *training* engines.

The benchmark cases use FD001 test engines. To improve estimate_rul without tuning on them, this
script cuts training engines (which ran to failure, so the truth is known) at a random cycle and
gives each a fleet of 6 other training engines, like the benchmark does.

    uv run python -I scripts/rul_dev.py            # score the current estimate_rul
    uv run python -I scripts/rul_dev.py --by-rul   # also break the score down by true RUL

The cut is drawn so the true RUL is uniform in [7, 145] with at least 31 cycles seen, roughly the
range of the benchmark cases. Correct = at most 20 cycles off, as in the benchmark.
"""

from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from model_as_a_tool.core import rul as rul_mod  # noqa: E402

RAW = ROOT / "benchmarks" / "raw" / "cmapss" / "data"


def load_train(fd: str = "FD001") -> dict[int, pd.DataFrame]:
    cols = ["unit", "cycle", "setting1", "setting2", "setting3"] + [f"s{i + 1}" for i in range(21)]
    df = pd.read_csv(RAW / f"train_{fd}.txt", sep=r"\s+", header=None, names=cols)
    return {int(u): g.drop(columns=["unit"]).set_index("cycle") for u, g in df.groupby("unit")}


def make_cases(engines: dict[int, pd.DataFrame], n_per_engine: int = 3, n_fleet: int = 6, seed: int = 0):
    rng = random.Random(seed)
    cases = []
    for u, df in engines.items():
        life = len(df)
        for _ in range(n_per_engine):
            hi = min(145, life - 31)
            if hi < 7:
                continue
            truth = rng.randint(7, hi)
            fleet = rng.sample([v for v in engines if v != u], n_fleet)
            cases.append({"unit": u, "cut": life - truth, "truth": truth, "fleet": fleet})
    return cases


def run(cases, engines, fn=None, **kw):
    """Score `fn` (default: the current estimate_rul) on the cases. Returns a DataFrame per case."""
    fn = fn or rul_mod.estimate_rul
    store: dict[str, pd.DataFrame] = {}
    rul_mod.load_dataset = lambda name: store[name]
    rul_mod.save_result = lambda *a, **k: None
    rows = []
    for c in cases:
        store.clear()
        store["engine"] = engines[c["unit"]].iloc[: c["cut"]]
        names = []
        for j, f in enumerate(c["fleet"]):
            store[f"fleet_{j}"] = engines[f]
            names.append(f"fleet_{j}")
        out = fn("engine", names, **kw)
        rows.append({**c, "pred": out["recommended_rul"], "reg": out["regression"]["rul"],
                     "sim": out["similarity"]["rul"], "at_cap": out["regression"]["at_cap"]})
    df = pd.DataFrame(rows)
    df["err"] = (df["pred"] - df["truth"]).abs()
    df["ok"] = df["err"] <= 20
    return df


def report(df: pd.DataFrame, label: str = "", by_rul: bool = False) -> None:
    print(f"{label:24s} correct {df.ok.mean():.1%}  mean error {df.err.mean():5.1f}  "
          f"bias {(df.pred - df.truth).mean():+5.1f}  (n={len(df)})")
    if by_rul:
        bins = pd.cut(df.truth, [0, 30, 60, 90, 120, 150])
        print(df.groupby(bins, observed=True).agg(n=("ok", "size"), correct=("ok", "mean"),
                                                   mean_err=("err", "mean")).round(2).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--by-rul", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    eng = load_train()
    cs = make_cases(eng, seed=a.seed)
    report(run(cs, eng), "estimate_rul (current)", a.by_rul)
