"""Classical vs foundation models, tools alone (no LLM), on the same cases.

For each task where a foundation model is an option, the same fixed recipe runs once per model choice:

  steel  forecast of tomorrow's total kWh: seasonal naive (weekly), ETS, and every foundation model,
         with and without the calendar (is_weekday) as a known-future covariate where supported
  skab   the signal-picking recipe of tool_baseline.py, then the detector on the picked signal:
         z-score (classical) vs forecast_band with ETS / Chronos-2 / TiRex-2
  cwru   classify_window: hand-made features, shape, or Chronos-2 embeddings
  tep    detection (fault vs none) and onset: Hotelling T² and z-score vs forecast_band on every
         signal (ETS / Chronos-2); a case counts as detected if any signal is flagged
         Run tep on the default cases (MAT_BENCH_BUILD=benchmarks/build): in the fresh ones the fault is
         active from the first sample, which no detector that forecasts from the signal's own past can see.

Needs the workers (MAT_WORKERS). Uses the fresh cases by default:

    MAT_WORKERS=chronos2=http://localhost:8101,... uv run --extra eval python evals/fm_vs_classical.py [steel skab cwru tep]
"""

from __future__ import annotations

import json
import os
import re
import sys
import time
from pathlib import Path

import numpy as np

os.environ.setdefault("MAT_BENCH_BUILD", str(Path(__file__).resolve().parents[1] / "benchmarks" / "build_fresh"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from tool_baseline import BUILD, cols, judge, use_case  # noqa: E402

from model_as_a_tool.core import anomaly, compare_windows, similarity  # noqa: E402
from model_as_a_tool.core.forecast import forecast as run_forecast  # noqa: E402
from model_as_a_tool.core.results import load_result  # noqa: E402

FOUNDATION = ["chronos2", "tirex2", "toto2", "timesfm25", "timestral"]
WITH_COVARIATES = {"chronos2", "tirex2", "timestral"}


def _err(e: Exception) -> str:
    return f"error {str(e)[:80]}"


# ---------------------------------------------------------------- steel
def steel(row):
    now = re.findall(r"It is now (\d{4}-\d\d-\d\d \d\d:\d\d)", row["question"])[0]
    res = {}
    variants = [("seasonal_naive (weekly)", "seasonal_naive", {"season_length": 96 * 7}),
                ("ets (daily season)", "ets", {"season_length": 96})]
    for m in FOUNDATION:
        variants.append((m, m, {}))
        if m in WITH_COVARIATES:
            variants.append((f"{m} + calendar", m, {"future_covariates": ["plant/is_weekday"]}))
    for name, model, kw in variants:
        try:
            r = run_forecast("plant/Usage_kWh", 96, model=model, context_end=now, **kw)
            total = r["over_horizon"]["sum_of_medians"]
            ok, _, err = judge(row, {"TOMORROW_KWH": str(total)})
            res[name] = {"ok": ok, "err_%": round(err, 1)}
        except Exception as e:  # noqa: BLE001
            res[name] = _err(e)
    return res


# ---------------------------------------------------------------- SKAB
def skab(row):
    stamps, day = [], ""
    for d, t in re.findall(r"(\d{4}-\d\d-\d\d )?(\d\d:\d\d:\d\d)", row["question"]):
        day = d or day
        stamps.append(day + t)
    ex0, ex1, an0, an1, cur0, cur1 = stamps[:6]
    c = cols("plant")
    cw = compare_windows([f"plant/{x}" for x in c], ex0, an0, an0, an1)["series"]
    by_mean = max(cw, key=lambda e: abs(e.get("effect_vs_trend") or 0))
    by_var = max(cw, key=lambda e: e.get("std_ratio") or 0)
    var = by_var["std_ratio"] > 3 and by_var["std_ratio"] > abs(by_mean.get("effect_vs_trend") or 0)
    pick = by_var if var else by_mean
    feature = "rolling_std" if var else "value"
    res = {}
    for name, kw in [("zscore", {"method": "zscore", "threshold": 3.0}),
                     ("forecast_band ets", {"method": "forecast_band", "model": "ets"}),
                     ("forecast_band chronos2", {"method": "forecast_band", "model": "chronos2"}),
                     ("forecast_band tirex2", {"method": "forecast_band", "model": "tirex2"})]:
        try:
            r = anomaly.detect_anomalies([pick["series"]], reference_start=ex0, reference_end=an0, start=cur0,
                                         end=cur1, min_run=5, feature=feature, **kw)
            ev = max(r["events"], key=lambda e: e["n_points"], default=None)
            p = {"ANOMALY_START": str(ev["start"]), "ANOMALY_END": str(ev["end"])} if ev else {}
            ok, _, iou = judge(row, p)
            res[name] = {"ok": ok, "iou": round(iou or 0, 2)}
        except Exception as e:  # noqa: BLE001
            res[name] = _err(e)
    return res


# ---------------------------------------------------------------- CWRU
def cwru(row):
    q = row["question"]
    ex = [{"label": lab, "start": float(a), "end": float(b)}
          for a, b, lab in re.findall(r"([\d.]+)-([\d.]+) s: (\w+)", q)]
    a, b = re.findall(r"unknown recording at ([\d.]+)-([\d.]+) s", q)[0]
    res = {}
    for name, kw in [("features", {"method": "features"}), ("shape", {"method": "shape"}),
                     ("embedding chronos2", {"method": "embedding", "model": "chronos2"})]:
        try:
            r = similarity.classify_window(["vibration/DE_accel"], ex, windows=[{"start": float(a), "end": float(b)}],
                                           **kw)
            ok, _, _ = judge(row, {"BEARING_STATE": r["results"][0]["label"]})
            res[name] = {"ok": ok}
        except Exception as e:  # noqa: BLE001
            res[name] = _err(e)
    return res


# ---------------------------------------------------------------- TEP
def tep(row):
    c = cols("plant")
    truth, extra = row["truth"], row.get("extra") or {}
    fault = truth != "none"
    res = {}

    def score(name, detected, onset):
        onset_err = (round(float(onset) - extra["onset_h"], 2)
                     if detected and onset is not None and extra.get("onset_h") is not None else None)
        res[name] = {"ok": detected == fault, "onset_err_h": onset_err}

    for method in ("hotelling_t2", "zscore"):
        try:
            r = anomaly.detect_anomalies([f"plant/{x}" for x in c], method=method,
                                         reference_series=[f"normal/{x}" for x in c], min_run=5)
            score(method, r["fraction_flagged"] > 0.05, r["first_event_start"])
        except Exception as e:  # noqa: BLE001
            res[method] = _err(e)
    for model in ("ets", "chronos2"):
        try:
            onsets, flagged = [], 0.0
            for x in c:
                # forecast_band forecasts each signal from its own past, so it can only see a fault that
                # starts after some normal history: use the default cases (onset at 8 h), not the fresh ones.
                r = anomaly.detect_anomalies([f"plant/{x}"], method="forecast_band", model=model, min_run=5,
                                             start=2.0)
                flagged = max(flagged, r["fraction_flagged"])
                if r["first_event_start"] is not None:
                    onsets.append(float(r["first_event_start"]))
            score(f"forecast_band {model}", flagged > 0.05, min(onsets) if onsets else None)
        except Exception as e:  # noqa: BLE001
            res[f"forecast_band {model}"] = _err(e)
    return res


RUNNERS = {"steel": steel, "skab": skab, "cwru": cwru, "tep": tep}


def main(benches):
    for b in benches:
        rows = json.loads((BUILD / b / "answer_key.json").read_text())
        print(f"\n== {b} ({len(rows)} cases)", flush=True)
        tot: dict[str, int] = {}
        t = time.time()
        for row in rows:
            use_case(b, row["id"])
            r = RUNNERS[b](row)
            print(f"  {row['id']:10} truth={str(row['truth'])[:24]:26} {json.dumps(r)}", flush=True)
            for k, v in r.items():
                if isinstance(v, dict) and v.get("ok"):
                    tot[k] = tot.get(k, 0) + 1
                tot.setdefault(k, 0)
        print(f"  TOTAL ({time.time() - t:.0f} s)", {k: f"{v}/{len(rows)}" for k, v in tot.items()}, flush=True)


if __name__ == "__main__":
    main(sys.argv[1:] or list(RUNNERS))
