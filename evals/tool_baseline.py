"""Tool-only baseline: call the analysis tools directly on every benchmark case, no LLM.

A fixed, reasonable tool recipe per benchmark (what a careful agent would do), scored with the
same judge as the agent evals. Separates "the tools can't do it" from "the agent didn't".

    uv run --extra eval python evals/tool_baseline.py [tep skab cwru cmapss steel]

Forecasts use the classical backends (or workers if MAT_WORKERS is set).
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
os.environ.setdefault("MAT_RESULTS_DIR", tempfile.mkdtemp(prefix="mat-baseline-"))

from benchmark_tasks import BUILD as DEFAULT_BUILD  # noqa: E402
from benchmark_tasks import judge  # noqa: E402
from model_as_a_tool.core import anomaly, compare_windows, data, rul, signature, similarity  # noqa: E402
from model_as_a_tool.core.forecast import forecast as run_forecast  # noqa: E402
from model_as_a_tool.core.results import load_result  # noqa: E402

# Held-out cases: MAT_BENCH_BUILD=benchmarks/build_fresh
BUILD = Path(os.environ.get("MAT_BENCH_BUILD", DEFAULT_BUILD)).resolve()
TS = r"(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d)"


def use_case(bench: str, cid: str) -> None:
    os.environ["MAT_DATA_DIR"] = str(BUILD / bench / "cases" / cid)


def cols(ds: str) -> list[str]:
    return [c for c in data.load_dataset(ds).columns]


# ---------------------------------------------------------------- TEP
# Which variables a process engineer would expect to move first for each fault (Downs & Vogel 1993).
TEP_KEYS = {"IDV1": "XMEAS4 XMV3 XMEAS1", "IDV2": "XMEAS10 XMEAS28 XMV6", "IDV4": "XMV10 XMEAS9",
            "IDV5": "XMV11 XMEAS22 XMEAS11", "IDV6": "XMEAS1 XMV3", "IDV7": "XMEAS4 XMV4",
            "IDV11": "XMV10 XMEAS9 XMEAS21", "IDV13": "XMEAS7 XMEAS13 XMEAS16", "IDV14": "XMV10 XMEAS9 XMEAS21"}


def tep(row):
    c = cols("plant")
    out = {}
    for method in ("hotelling_t2", "zscore"):
        r = anomaly.detect_anomalies([f"plant/{x}" for x in c], method=method,
                                     reference_series=[f"normal/{x}" for x in c], min_run=5)
        ev = max(r["events"], key=lambda e: e["n_points"], default=None)
        top = [k.split("/")[-1] for k in (ev or {}).get("top_contributors_at_peak", {})][:4]
        onset = r["first_event_start"]
        out[method] = {"flagged": round(r["fraction_flagged"], 2), "onset": onset, "top": top}
    truth, extra = row["truth"], row.get("extra") or {}
    t2 = out["hotelling_t2"]
    # How did the top signals move (from the detected onset)? Separates IDV4 / 11 / 14.
    if t2["onset"] is not None and t2["flagged"] > 0.05:
        sig = signature.characterize_change([f"plant/{x}" for x in c], start=str(t2["onset"]),
                                            reference_series=[f"normal/{x}" for x in c], top=4)
        out["signature_top4"] = [f"{r['series'].split('/')[1]}:{r['pattern']}" for r in sig["changed"]]
    detected = t2["flagged"] > 0.05
    # Name the fault: classify the plant from the detected onset on against the labelled fault log
    # (4-hour examples cut from each history segment).
    if (Path(os.environ["MAT_DATA_DIR"]) / "history.csv").exists():
        try:
            ex = []
            for lab, a, b in re.findall(r"(none|IDV\d+) \(.*?\): hours (\d+(?:\.\d+)?)-(\d+(?:\.\d+)?)",
                                        data.load_meta("history")["description"]):
                a, b = float(a), float(b)
                for s0 in np.arange(a, b - 3.9, 4.0):
                    ex.append({"label": lab, "dataset": "history", "start": float(s0), "end": float(s0 + 3.95)})
            start = float(t2["onset"]) if detected and t2["onset"] is not None else None
            # the 20 signals that moved most against the normal run (fewer, informative inputs)
            pl, nm = data.load_dataset("plant"), data.load_dataset("normal")
            top20 = list(((pl - nm.mean()) / nm.std()).abs().mean().sort_values(ascending=False).index[:20])
            r = similarity.classify_window([f"plant/{x}" for x in top20], ex,
                                           windows=[{"start": start if start is not None else 0.0,
                                                     "end": float(data.load_dataset("plant").index[-1])}])
            lab = r["results"][0]["label"] if detected else "none"
            out["classify_window"] = {"label": lab, "ok": lab == truth, "votes": r["results"][0]["chunk_labels"]}
        except Exception as e:  # noqa: BLE001
            out["classify_window"] = f"error {e}"
    keys = set(TEP_KEYS.get(truth, "").split())
    return {"detected_ok": detected == (truth != "none"),
            "onset_err_h": None if not (detected and extra.get("onset_h") is not None and t2["onset"] is not None)
            else round(float(t2["onset"]) - extra["onset_h"], 2),
            "key_var_in_top4": bool(keys & set(t2["top"] + out["zscore"]["top"])) if keys else None,
            **out}


# ---------------------------------------------------------------- SKAB
def skab(row):
    q = row["question"]
    stamps, day = [], ""
    for d, t in re.findall(r"(\d{4}-\d\d-\d\d )?(\d\d:\d\d:\d\d)", q):
        day = d or day
        stamps.append(day + t)
    ex0, ex1, an0, an1, cur0, cur1 = stamps[:6]
    c = [x for x in cols("plant")]
    res = {}
    # 1) reference run -> anomaly detector on the current experiment
    for method in ("zscore", "hotelling_t2", "isolation_forest"):
        try:
            r = anomaly.detect_anomalies([f"plant/{x}" for x in c], method=method,
                                         reference_series=[f"normal/{x}" for x in c], start=cur0, end=cur1,
                                         min_run=5)
        except Exception as e:  # noqa: BLE001
            res[method] = f"error {e}"
            continue
        if r["events"]:
            ev = max(r["events"], key=lambda e: e["n_points"])
            p = {"ANOMALY_START": str(ev["start"]), "ANOMALY_END": str(ev["end"])}
        else:
            p = {}
        ok, ans, iou = judge(row, p)
        res[method] = {"ok": ok, "iou": round(iou or 0, 2), "answer": ans}
    # 1b) reference = the normal part of the earlier experiment (same session, same operating point)
    for method in ("zscore", "hotelling_t2"):
        try:
            r = anomaly.detect_anomalies([f"plant/{x}" for x in c], method=method, reference_start=ex0,
                                         reference_end=an0, start=cur0, end=cur1, min_run=5)
            ev = max(r["events"], key=lambda e: e["n_points"], default=None)
            p = {"ANOMALY_START": str(ev["start"]), "ANOMALY_END": str(ev["end"])} if ev else {}
            ok, ans, iou = judge(row, p)
            res[f"{method}@earlier_normal"] = {"ok": ok, "iou": round(iou or 0, 2), "answer": ans}
        except Exception as e:  # noqa: BLE001
            res[f"{method}@earlier_normal"] = f"error {str(e)[:80]}"
    # 1c) recipe: pick the signal from the labelled earlier experiment (trend-adjusted effect, or spread
    #     for variance anomalies), then detect on that signal only
    try:
        cw = compare_windows([f"plant/{x}" for x in c], ex0, an0, an0, an1)["series"]
        by_mean = max(cw, key=lambda e: abs(e.get("effect_vs_trend") or 0))
        by_var = max(cw, key=lambda e: e.get("std_ratio") or 0)
        var = by_var["std_ratio"] > 3 and by_var["std_ratio"] > abs(by_mean.get("effect_vs_trend") or 0)
        pick = by_var if var else by_mean
        r = anomaly.detect_anomalies([pick["series"]], method="zscore", reference_start=ex0, reference_end=an0,
                                     start=cur0, end=cur1, threshold=3.0, min_run=5,
                                     feature="rolling_std" if var else "value")
        ev = max(r["events"], key=lambda e: e["n_points"], default=None)
        p = {"ANOMALY_START": str(ev["start"]), "ANOMALY_END": str(ev["end"])} if ev else {}
        ok, ans, iou = judge(row, p)
        res["recipe:pick_signal"] = {"ok": ok, "iou": round(iou or 0, 2), "answer": ans,
                                     "signal": pick["series"], "feature": r["feature"]}
    except Exception as e:  # noqa: BLE001
        res["recipe:pick_signal"] = f"error {str(e)[:80]}"
    # 2) earlier labelled experiment -> few-shot classifier
    try:
        r = similarity.classify_window([f"plant/{x}" for x in c],
                                       [{"label": "normal", "start": ex0, "end": an0},
                                        {"label": "anomaly", "start": an0, "end": an1}],
                                       start=cur0, end=cur1)
        hits = [w for w in r["segments"] if w["label"] == "anomaly"]
        p = {"ANOMALY_START": str(hits[0]["start"]), "ANOMALY_END": str(hits[-1]["end"])} if hits else {}
        ok, ans, iou = judge(row, p)
        res["classify_window"] = {"ok": ok, "iou": round(iou or 0, 2), "answer": ans}
    except Exception as e:  # noqa: BLE001
        res["classify_window"] = f"error {e}"
    return res


# ---------------------------------------------------------------- CWRU
def cwru(row):
    q = row["question"]
    ex = [{"label": lab, "start": float(a), "end": float(b)}
          for a, b, lab in re.findall(r"([\d.]+)-([\d.]+) s: (\w+)", q)]
    a, b = re.findall(r"unknown recording at ([\d.]+)-([\d.]+) s", q)[0]
    r = similarity.classify_window(["vibration/DE_accel"], ex, windows=[{"start": float(a), "end": float(b)}])
    lab = r["results"][0]["label"]
    ok, ans, _ = judge(row, {"BEARING_STATE": lab})
    return {"classify_window": {"ok": ok, "answer": ans, "confidence": r["results"][0].get("confidence")}}


# ---------------------------------------------------------------- C-MAPSS (no RUL tool exists yet)
def cmapss(row):
    fleet = [data.load_dataset(f"fleet_{i:02d}") for i in range(1, 7)]
    eng = data.load_dataset("engine")
    lives = [len(f) for f in fleet]
    res = {}
    p = {"RUL": str(max(0, np.mean(lives) - len(eng)))}
    ok, ans, err = judge(row, p)
    res["mean_fleet_life"] = {"ok": ok, "answer": ans, "err": round(err, 1)}
    # Similarity-based RUL: health index = 1st principal component of the informative sensors
    # (fitted on the fleet), match the engine's recent trajectory against each fleet engine.
    sens = [c for c in eng.columns if c.startswith("s") and pd.concat(fleet)[c].std() > 1e-6]
    allf = pd.concat(fleet)[sens]
    mu, sd = allf.mean(), allf.std()
    z = ((allf - mu) / sd).values
    w = np.linalg.svd(z - z.mean(0), full_matrices=False)[2][0]

    def hi(df):
        return pd.Series(((df[sens] - mu) / sd).values @ w).rolling(10, min_periods=1).mean().values

    h_e = hi(eng)
    L = min(40, len(h_e))
    tail = h_e[-L:]
    ests = []
    for f in fleet:
        h_f = hi(f)
        best = min(range(0, len(h_f) - L + 1), key=lambda s: np.sum((h_f[s:s + L] - tail) ** 2))
        ests.append(len(h_f) - (best + L))
    ok, ans, err = judge(row, {"RUL": str(float(np.median(ests)))})
    res["hi_similarity (pandas, not a tool)"] = {"ok": ok, "answer": ans, "err": round(err, 1)}
    o = rul.estimate_rul("engine", [f"fleet_{i:02d}" for i in range(1, 7)])
    for k, v in (("estimate_rul", o["recommended_rul"]), ("estimate_rul.regression", o["regression"]["rul"]),
                 ("estimate_rul.similarity", o["similarity"]["rul"])):
        ok, ans, err = judge(row, {"RUL": str(v)})
        res[k] = {"ok": ok, "answer": ans, "err": round(err, 1)}
    return res


# ---------------------------------------------------------------- steel
def steel(row):
    now = pd.Timestamp(re.findall(r"It is now (\d{4}-\d\d-\d\d \d\d:\d\d)", row["question"])[0])
    df = data.load_dataset("plant")
    hist = df["Usage_kWh"].dropna()
    res = {}

    def score(name, v):
        ok, ans, err = judge(row, {"TOMORROW_KWH": str(v)})
        res[name] = {"ok": ok, "answer": round(float(ans)), "err_%": round(err, 1)}

    score("same_weekday_last_week", hist.loc[now - pd.Timedelta(days=7) + pd.Timedelta(minutes=15):
                                             now - pd.Timedelta(days=6)].sum())
    for model, kw in (("seasonal_naive", {"season_length": 96 * 7}), ("ets", {"season_length": 96}),
                      ("chronos2", {"future_covariates": ["plant/is_weekday"]})):
        try:
            r = run_forecast("plant/Usage_kWh", 96, model=model, **kw)
            pl = load_result(r["result_id"])["payload"]
            score(f"forecast[{r['model']}]", float(np.sum(pl["values"][pl["quantiles"].index(0.5)])))
        except Exception as e:  # noqa: BLE001
            res[f"forecast[{model}]"] = f"error {str(e)[:80]}"
    return res


RUNNERS = {"tep": tep, "skab": skab, "cwru": cwru, "cmapss": cmapss, "steel": steel, "cmapss_fd003": cmapss}


def main(benches):
    summary = {}
    for b in benches:
        rows = json.loads((BUILD / b / "answer_key.json").read_text())
        print(f"\n== {b}")
        per = []
        for row in rows:
            use_case(b, row["id"])
            try:
                r = RUNNERS[b](row)
            except Exception as e:  # noqa: BLE001
                r = {"error": repr(e)[:200]}
            per.append(r)
            print(f"  {row['id']:10} {row['variant']:12} truth={str(row['truth'])[:40]:42} {json.dumps(r, default=str)}")
        summary[b] = per
        tot: dict[str, int] = {}
        for r in per:
            for k, v in r.items():
                if isinstance(v, dict) and "ok" in v:
                    tot[k] = tot.get(k, 0) + bool(v["ok"])
        if tot:
            print("  TOTAL", {k: f"{v}/{len(per)}" for k, v in tot.items()})
    return summary


if __name__ == "__main__":
    main(sys.argv[1:] or [b for b in RUNNERS if b != "cmapss_fd003"])
