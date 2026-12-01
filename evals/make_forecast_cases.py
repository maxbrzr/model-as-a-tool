"""Build blind cases for the forecasting eval: the agent sees the past, we keep the future.

energy_*     4 weeks of hourly machine power, plus the production plan for the next 2 days.
             Question: total consumption tomorrow (kWh). Tomorrow is a normal weekday, a
             planned maintenance stop (plan = 0; seasonal patterns get it wrong), or a Saturday.
early_*      a dosing-line run cut at time t. Question: will AT_F2 fall below 10.5 degBx within
             the next hour, and when? Truth from the unseen rest of the simulation.

    uv run python evals/make_forecast_cases.py      # -> evals/build_forecast/
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
LIMIT = 10.5  # AT_F2 lower spec limit (degBx)


def _examples():
    spec = importlib.util.spec_from_file_location("make_examples", ROOT / "examples" / "make_examples.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def energy_case(kind: str, seed: int) -> tuple[pd.DataFrame, dict, float, str]:
    """kind: weekday | maintenance | saturday. Returns visible frame, meta, true kWh, question."""
    rng = np.random.default_rng(1000 + seed)
    days_hist = 28
    # choose tomorrow: a Wednesday (weekday/maintenance) or a Saturday, a few weeks into 2026
    base = pd.Timestamp("2026-03-02") + pd.Timedelta(days=7 * seed)  # a Monday
    tomorrow = base + pd.Timedelta(days=5 if kind == "saturday" else 2)
    start = tomorrow - pd.Timedelta(days=days_hist)
    idx = pd.date_range(start, tomorrow + pd.Timedelta(days=2), freq="h", inclusive="left")
    hour, dow = idx.hour.values, idx.day_of_week.values
    on = (hour >= 6) & (hour < 22)
    plan = (on & (dow < 5)).astype(float)
    # one past maintenance stop in the history, so the plan/power link is learnable
    past_stop = (tomorrow - pd.Timedelta(days=14)).date()
    plan[idx.date == past_stop] = 0.0
    if kind == "maintenance":
        plan[idx.date == tomorrow.date()] = 0.0
    weekend_shift = on & (dow >= 5)
    level = 35 + 10 * rng.random()
    shift_load = 110 + 20 * rng.random()
    load = (level + shift_load * plan + 0.22 * shift_load * weekend_shift + 0.02 * np.arange(len(idx))
            + rng.normal(0, 6, len(idx)))
    n_vis = days_hist * 24
    truth = float(load[n_vis: n_vis + 24].sum())
    power = np.where(np.arange(len(idx)) < n_vis, load, np.nan)
    df = pd.DataFrame({"timestamp": idx, "power_kw": power, "planned_shift": plan})
    meta = {"description": "Hourly power of one machine. planned_shift is the production plan "
                           "(1 = shift scheduled), known 48 h ahead; power is measured up to now.",
            "series": {"power_kw": {"unit": "kW"},
                       "planned_shift": {"description": "1 = shift scheduled; known 48 h ahead"}}}
    q = (f"It is now {tomorrow:%Y-%m-%d} 00:00. Estimate the machine's total energy consumption for "
         f"tomorrow, i.e. {tomorrow:%A %Y-%m-%d} 00:00-24:00, in kWh.")
    return df, meta, truth, q


def early_case(run: str, seed: int, cut: float) -> tuple[pd.DataFrame, dict, dict, str]:
    ex = _examples()
    full = ex.dosing(run, seed=200 + seed)
    smooth = full.set_index("time")["AT_F2"].rolling(30, min_periods=10).mean()  # 5-min mean
    fut = smooth[(smooth.index > cut) & (smooth.index <= cut + 1.0)]
    below = fut[fut < LIMIT]
    truth = {"alert": bool(len(below)), "time": float(below.index[0]) if len(below) else None}
    vis = full[full["time"] <= cut]
    q = (f"It is now t = {cut:.2f} h (the data ends here). Will the product concentration AT_F2 fall "
         f"below its lower limit of {LIMIT} degBx within the next hour? If yes, at what time (in hours)?")
    return vis, ex.DOSING_META, truth, q


def build(out: Path, seeds: list[int]) -> Path:
    if out.exists():
        shutil.rmtree(out)
    (out / "cases").mkdir(parents=True)
    specs = [("energy", k, s) for k in ("weekday", "maintenance", "saturday") for s in seeds]
    specs += [("early", ("pump_wear", 1.30), s) for s in seeds] + [("early", ("pump_wear", 1.55), s) for s in seeds]
    specs += [("early", ("normal", 1.5), s) for s in seeds] + [("early", ("water_step", 1.3), s) for s in seeds]
    # slow pump wear: saturates ~3.5 h, product out of spec ~3.6 h
    specs += [("early", ("slow_wear", 2.0), s) for s in seeds] + [("early", ("slow_wear", 2.8), s) for s in seeds]
    random.Random(1).shuffle(specs)
    key = []
    for i, (kind, arg, seed) in enumerate(specs):
        cid = f"case_{i:02d}"
        d = out / "cases" / cid
        d.mkdir()
        if kind == "energy":
            df, meta, truth, q = energy_case(arg, seed)
            row = {"variant": arg, "truth_kwh": truth}
        else:
            run, cut = arg
            df, meta, truth, q = early_case(run, seed, cut)
            row = {"variant": f"{run}@{cut}", "truth_alert": truth["alert"], "truth_time": truth["time"]}
        df.to_csv(d / "plant.csv", index=False)
        (d / "plant.meta.json").write_text(json.dumps(meta, indent=1))
        key.append({"id": cid, "kind": kind, "seed": seed, "question": q,
                    "sha256": hashlib.sha256((d / "plant.csv").read_bytes()).hexdigest()[:12], **row})
    (out / "answer_key.json").write_text(json.dumps(key, indent=1))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "evals" / "build_forecast")
    ap.add_argument("--seeds", type=int, nargs="+", default=[0, 1])
    a = ap.parse_args()
    out = build(a.out, a.seeds)
    key = json.loads((out / "answer_key.json").read_text())
    for r in sorted(key, key=lambda r: (r["kind"], r["variant"])):
        print(r["id"], r["kind"], r["variant"], r.get("truth_kwh") and round(r["truth_kwh"]),
              r.get("truth_alert"), r.get("truth_time"))


if __name__ == "__main__":
    main()
