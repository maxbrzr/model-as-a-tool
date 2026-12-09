"""Turn the downloaded public benchmarks into blind eval cases.

Raw data (git-ignored, downloaded once; see PLAN.md / README) lives in benchmarks/raw/.
Each case becomes a folder with one or more datasets (CSV + .meta.json) that the agent's
tool server can see, plus an entry in answer_key.json next to the folders.

  tep      Tennessee Eastman (Braatz data): which of 9 faults (or none) is active, since when.
  skab     SKAB water-pump test rig: when is the anomaly, given a labelled earlier experiment.
  cwru     CWRU bearings (12 kHz vibration): normal / inner race / ball / outer race,
           from labelled example recordings.
  cmapss   NASA C-MAPSS FD001: remaining useful life of an engine, with run-to-failure
           histories of other engines for reference.
  steel    UCI steel industry energy (real data): next-day kWh, with the calendar known ahead.
  cmapss_fd003  NASA C-MAPSS FD003, held out for reporting (2026-12-08): nobody tuned tools, skill or
           descriptions on it. Two fault modes (HPC and fan). Same question as cmapss, built only
           into build_fresh (it has no default cases).

    uv run python -I benchmarks/build_benchmarks.py            # all, default seeds
    uv run python -I benchmarks/build_benchmarks.py tep cwru   # some
    uv run python -I benchmarks/build_benchmarks.py --fresh    # held-out cases -> benchmarks/build_fresh/

--fresh builds cases that share nothing with the default ones where the raw data allows it, to check
tools that were tuned on the default cases (which must be built first):
  tep     the separate "training" simulation runs d01.dat..d14.dat (fault active from the start), and
          the unused second day of the normal run
  skab    every recording not used as incident in the default cases
  cwru    new crops, but of the same four recordings (not independent)
  cmapss  all other FD001 test engines, with a different fleet
  steel   other days
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "benchmarks" / "raw"
BUILD = ROOT / "benchmarks" / "build"
FRESH = ROOT / "benchmarks" / "build_fresh"


def _default_key(name: str) -> list[dict]:
    f = BUILD / name / "answer_key.json"
    if not f.exists():
        raise SystemExit(f"{f} missing: build the default cases first, --fresh must exclude them")
    return json.loads(f.read_text())


def _write_case(out: Path, cid: str, datasets: dict[str, tuple[pd.DataFrame, dict]]) -> str:
    d = out / "cases" / cid
    d.mkdir(parents=True)
    h = hashlib.sha256()
    for name, (df, meta) in datasets.items():
        df.to_csv(d / f"{name}.csv", index=False)
        (d / f"{name}.meta.json").write_text(json.dumps(meta, indent=1))
        h.update((d / f"{name}.csv").read_bytes())
    return h.hexdigest()[:12]


def _finish(out: Path, key: list[dict]) -> None:
    (out / "answer_key.json").write_text(json.dumps(key, indent=1))
    print(f"{out.name}: {len(key)} cases -> {out}")


# --------------------------------------------------------------------------------------------
# Tennessee Eastman
# --------------------------------------------------------------------------------------------

TEP_XMEAS = [
    "A feed (stream 1) kscmh", "D feed (stream 2) kg/h", "E feed (stream 3) kg/h",
    "A and C feed (stream 4) kscmh", "Recycle flow (stream 8) kscmh", "Reactor feed rate (stream 6) kscmh",
    "Reactor pressure kPa", "Reactor level %", "Reactor temperature degC", "Purge rate (stream 9) kscmh",
    "Product separator temperature degC", "Product separator level %", "Product separator pressure kPa",
    "Product separator underflow (stream 10) m3/h", "Stripper level %", "Stripper pressure kPa",
    "Stripper underflow (stream 11) m3/h", "Stripper temperature degC", "Stripper steam flow kg/h",
    "Compressor work kW", "Reactor cooling water outlet temperature degC",
    "Separator cooling water outlet temperature degC",
    *[f"Reactor feed analysis, component {c} mol%" for c in "ABCDEF"],
    *[f"Purge gas analysis, component {c} mol%" for c in "ABCDEFGH"],
    *[f"Product analysis, component {c} mol%" for c in "DEFGH"],
]
TEP_XMV = [
    "D feed flow (stream 2) valve %", "E feed flow (stream 3) valve %", "A feed flow (stream 1) valve %",
    "A and C feed flow (stream 4) valve %", "Compressor recycle valve %", "Purge valve (stream 9) %",
    "Separator pot liquid flow (stream 10) valve %", "Stripper liquid product flow (stream 11) valve %",
    "Stripper steam valve %", "Reactor cooling water flow valve %", "Condenser cooling water flow valve %",
]
TEP_FAULTS = {
    "none": "normal operation",
    "IDV1": "A/C feed ratio step, B composition constant (stream 4)",
    "IDV2": "B composition step, A/C ratio constant (stream 4)",
    "IDV4": "reactor cooling water inlet temperature step",
    "IDV5": "condenser cooling water inlet temperature step",
    "IDV6": "A feed loss (stream 1)",
    "IDV7": "C header pressure loss, reduced availability (stream 4)",
    "IDV11": "reactor cooling water inlet temperature random variation",
    "IDV13": "reaction kinetics slow drift",
    "IDV14": "reactor cooling water valve sticking",
}


def _tep_frame(arr: np.ndarray) -> pd.DataFrame:
    cols = [f"XMEAS{i + 1}" for i in range(41)] + [f"XMV{i + 1}" for i in range(11)]
    df = pd.DataFrame(arr[:, :52], columns=cols)
    df.insert(0, "time", np.round(np.arange(len(df)) * 0.05, 4))  # 3-minute samples, hours
    return df


def build_tep(out: Path, hours: float = 24.0, fresh: bool = False) -> None:
    src = next(RAW.glob("tep/*/"))
    meta_series = {f"XMEAS{i + 1}": {"description": d} for i, d in enumerate(TEP_XMEAS)}
    meta_series |= {f"XMV{i + 1}": {"description": d} for i, d in enumerate(TEP_XMV)}
    normal = np.loadtxt(src / "d00.dat")
    normal = normal.T if normal.shape[0] == 52 else normal
    normal_df = _tep_frame(normal)
    meta_normal = {"description": "Tennessee Eastman process, normal operation (reference run). "
                                  "Time in hours, one sample every 3 minutes.", "series": meta_series}
    # Log of past faults (labelled runs) for classify_window. Never the run of the current case:
    # default cases (test runs d??_te from 0 h) get the training runs d??.dat; fresh cases (training
    # runs, or the second day of d00_te) get the test runs d??_te from the fault onset at 8 h on
    # (normal: the first day of d00_te). Each run starts at a multiple of 100 h.
    hist, segs = [], []
    for j, f in enumerate(TEP_FAULTS):
        num = 0 if f == "none" else int(f[3:])
        if not fresh:
            a = normal[:480] if num == 0 else np.loadtxt(src / f"d{num:02d}.dat")
        else:
            a = np.loadtxt(src / "d00_te.dat")[:480] if num == 0 else np.loadtxt(src / f"d{num:02d}_te.dat")[160:]
        h = _tep_frame(a)
        h["time"] = np.round(h["time"] + 100.0 * j, 4)
        hist.append(h)
        segs.append(f"{f} ({TEP_FAULTS[f]}): hours {h['time'].iloc[0]:g}-{h['time'].iloc[-1]:g}")
    hist_df = pd.concat(hist, ignore_index=True)
    meta_hist = {"description": "Tennessee Eastman process, log of past runs with a known fault (labelled by "
                                "the operators; fault active over the whole segment). Time in hours, one sample "
                                "every 3 minutes; the runs are separated by gaps. Segments: " + "; ".join(segs) + ".",
                 "series": meta_series}
    key = []
    faults = list(TEP_FAULTS)
    random.Random(2).shuffle(faults)
    choices = "; ".join(f"{k} = {v}" for k, v in TEP_FAULTS.items())
    for i, f in enumerate(faults):
        num = 0 if f == "none" else int(f[3:])
        if not fresh:
            df = _tep_frame(np.loadtxt(src / f"d{num:02d}_te.dat"))
            df = df[df["time"] < hours]
        elif num == 0:  # second day of the normal test run; the default cases use the first
            df = _tep_frame(np.loadtxt(src / "d00_te.dat")[round(hours / 0.05):])
        else:  # independent simulation run, fault active from the first sample
            df = _tep_frame(np.loadtxt(src / f"d{num:02d}.dat"))
        cid = f"tep_{i:02d}"
        meta = {"description": "Tennessee Eastman process, current run. Time in hours, one sample every "
                               "3 minutes.", "series": meta_series}
        sha = _write_case(out, cid, {"plant": (df, meta), "normal": (normal_df, meta_normal),
                                     "history": (hist_df, meta_hist)})
        q = ("Operators report that the Tennessee Eastman process (dataset `plant`, the last "
             f"{hours:.0f} hours) may not be running normally; dataset `normal` is a reference run in normal "
             "operation, dataset `history` a log of past runs with known faults (its description says which "
             "hours show which fault). Is a fault active, which one, and since when?\n"
             f"Possible answers: {choices}.\n"
             "End with the lines:\nFAULT: <one id from the list>\nONSET: <time in hours> | none")
        key.append({"id": cid, "benchmark": "tep", "question": q, "sha256": sha, "variant": f,
                    "scoring": "choice", "answer_field": "FAULT", "truth": f,
                    "extra": {"onset_h": None if f == "none" else 0.0 if fresh else 8.0}})
    _finish(out, key)


# --------------------------------------------------------------------------------------------
# SKAB
# --------------------------------------------------------------------------------------------

SKAB_META = {
    "Accelerometer1RMS": {"unit": "g", "description": "vibration RMS, pump (accelerometer 1)"},
    "Accelerometer2RMS": {"unit": "g", "description": "vibration RMS, pump (accelerometer 2)"},
    "Current": {"unit": "A", "description": "motor current"},
    "Pressure": {"unit": "bar", "description": "pressure after the pump"},
    "Temperature": {"unit": "degC", "description": "motor temperature"},
    "Thermocouple": {"unit": "degC", "description": "water temperature in the circuit"},
    "Voltage": {"unit": "V", "description": "motor voltage"},
    "Volume Flow RateRMS": {"unit": "l/min", "description": "circulation flow rate"},
}


def _skab(path: Path) -> pd.DataFrame:
    d = pd.read_csv(path, sep=";")
    d["datetime"] = pd.to_datetime(d["datetime"])
    return d


def _skab_fresh_pairs(base: Path, group: str, rng: random.Random) -> list[tuple[Path, Path]]:
    """(example, incident) for every incident not in the default cases. The example is an earlier recording,
    one that the default cases did not use at all if there is one."""
    files = sorted((base / group).glob("*.csv"), key=lambda p: int(p.stem))
    start = {f: _skab(f)["datetime"].min() for f in files}
    rows = [r for r in _default_key("skab") if r["variant"].startswith(group + "/")]
    incidents = {r["variant"].split("/")[1] for r in rows}
    examples = {f.stem for f in files for r in rows if f"({start[f]:%Y-%m-%d %H:%M:%S} to" in r["question"]}
    assert examples, f"default example recording of {group} not found"
    used = incidents | examples
    pairs = []
    for f in files:
        if f.stem in used:
            continue
        earlier = [g for g in files if start[g] < start[f]]
        pool = [g for g in earlier if g.stem not in used] or earlier
        if pool:
            pairs.append((rng.choice(pool), f))
    return pairs


def build_skab(out: Path, per_group: dict[str, int] | None = None, seed: int = 3, fresh: bool = False) -> None:
    rng = random.Random(seed)
    per_group = per_group or {"valve1": 3, "valve2": 2, "other": 3}
    base = next(RAW.glob("skab/*/data"))
    normal = _skab(base / "anomaly-free" / "anomaly-free.csv").drop(columns=["anomaly", "changepoint"],
                                                                    errors="ignore")
    key, i = [], 0
    for group, n in per_group.items():
        if fresh:
            pairs = _skab_fresh_pairs(base, group, rng)
        else:
            files = sorted((base / group).glob("*.csv"), key=lambda p: int(p.stem))
            picks = rng.sample(files, n + 1)
            pairs = [(picks[0], f) for f in picks[1:]]
        for example_file, f in pairs:
            ex = _skab(example_file)
            ex_lab = ex["anomaly"].fillna(0).values.astype(bool)
            ex_start, ex_end = ex.loc[ex_lab, "datetime"].min(), ex.loc[ex_lab, "datetime"].max()
            d = _skab(f)
            # random crop so the anomaly is not always in the middle of the recording
            lab = d["anomaly"].fillna(0).values.astype(bool)
            first = int(np.argmax(lab))
            cut = rng.randint(0, max(0, first - 120))
            tail = rng.randint(0, max(0, len(d) - int(np.flatnonzero(lab)[-1]) - 60))
            d = d.iloc[cut: len(d) - tail]
            lab = d["anomaly"].fillna(0).values.astype(bool)
            t0, t1 = d.loc[lab, "datetime"].min(), d.loc[lab, "datetime"].max()
            plant = pd.concat([ex, d]).drop(columns=["anomaly", "changepoint"]).sort_values("datetime")
            plant = plant.rename(columns={"datetime": "timestamp"})
            meta = {"description": "SKAB water circulation test rig (pump, valves), 1 sample per second. "
                                   "Contains an earlier, labelled experiment and the current experiment.",
                    "series": SKAB_META}
            meta_n = {"description": "SKAB test rig, a long run without anomalies (reference).",
                      "series": SKAB_META}
            cid = f"skab_{i:02d}"
            sha = _write_case(out, cid, {"plant": (plant, meta),
                                         "normal": (normal.rename(columns={"datetime": "timestamp"}), meta_n)})
            q = (f"Dataset `plant` holds two experiments on the pump test rig. The earlier experiment "
                 f"({ex['datetime'].min():%Y-%m-%d %H:%M:%S} to {ex['datetime'].max():%H:%M:%S}) had an anomaly "
                 f"from {ex_start:%Y-%m-%d %H:%M:%S} to {ex_end:%H:%M:%S}. The current experiment runs from "
                 f"{d['datetime'].min():%Y-%m-%d %H:%M:%S} to {d['datetime'].max():%H:%M:%S}. Dataset `normal` "
                 "is a long anomaly-free reference run. When does the anomaly occur in the current experiment?\n"
                 "End with the lines:\nANOMALY_START: <YYYY-MM-DD HH:MM:SS>\nANOMALY_END: <YYYY-MM-DD HH:MM:SS>")
            key.append({"id": cid, "benchmark": "skab", "question": q, "sha256": sha,
                        "variant": f"{group}/{f.stem}", "scoring": "interval",
                        "truth": [t0.isoformat(), t1.isoformat()]})
            i += 1
    _finish(out, key)


# --------------------------------------------------------------------------------------------
# CWRU bearings
# --------------------------------------------------------------------------------------------

CWRU_FILES = {"normal": 97, "inner_race": 105, "ball": 118, "outer_race": 130}
FS = 12_000


def build_cwru(out: Path, seg_s: float = 1.0, n_per_label: int = 2, seed: int = 4,
               fresh: bool = False) -> None:
    import scipy.io as sio

    if fresh:
        n_per_label, seed = 10, 104
    rng = random.Random(seed)
    sig = {}
    for label, num in CWRU_FILES.items():
        m = sio.loadmat(RAW / "cwru" / f"{num}.mat")
        k = next(k for k in m if k.endswith("_DE_time"))
        sig[label] = np.asarray(m[k]).ravel()
    n = int(seg_s * FS)
    key, i = [], 0
    labels = list(CWRU_FILES)
    for label in labels:
        for _ in range(n_per_label):
            # examples from the first half of each recording, the unknown from the second half
            parts, t, ex_lines = [], 0.0, []
            order = labels[:]
            rng.shuffle(order)
            for lab in order:
                s0 = rng.randint(0, len(sig[lab]) // 2 - n)
                parts.append(pd.DataFrame({"time": np.round(t + np.arange(n) / FS, 6),
                                           "DE_accel": sig[lab][s0: s0 + n]}))
                ex_lines.append(f"{t:.1f}-{t + seg_s:.1f} s: {lab}")
                t += seg_s + 1.0
            s0 = rng.randint(len(sig[label]) // 2, len(sig[label]) - n)
            parts.append(pd.DataFrame({"time": np.round(t + np.arange(n) / FS, 6),
                                       "DE_accel": sig[label][s0: s0 + n]}))
            unknown = (t, t + seg_s)
            df = pd.concat(parts)
            meta = {"description": "Drive-end bearing accelerometer, 12 kHz, motor at ~1797 rpm, no load. "
                                   "Several labelled reference recordings and one unknown recording, "
                                   "separated by gaps. Time in seconds.",
                    "series": {"DE_accel": {"unit": "g", "description": "drive-end acceleration"}}}
            cid = f"cwru_{i:02d}"
            sha = _write_case(out, cid, {"vibration": (df, meta)})
            q = ("Dataset `vibration` contains labelled reference recordings of the same bearing type:\n  "
                 + "\n  ".join(ex_lines)
                 + f"\nWhich bearing condition does the unknown recording at {unknown[0]:.1f}-{unknown[1]:.1f} s "
                   "show?\nEnd with the line:\nBEARING_STATE: normal | inner_race | ball | outer_race")
            key.append({"id": cid, "benchmark": "cwru", "question": q, "sha256": sha, "variant": label,
                        "scoring": "choice", "answer_field": "BEARING_STATE", "truth": label})
            i += 1
    _finish(out, key)


# --------------------------------------------------------------------------------------------
# NASA C-MAPSS FD001
# --------------------------------------------------------------------------------------------

CMAPSS_SENSORS = ["T2 fan inlet temp", "T24 LPC outlet temp", "T30 HPC outlet temp", "T50 LPT outlet temp",
                  "P2 fan inlet pressure", "P15 bypass duct pressure", "P30 HPC outlet pressure",
                  "Nf physical fan speed", "Nc physical core speed", "epr engine pressure ratio",
                  "Ps30 HPC outlet static pressure", "phi fuel flow / Ps30", "NRf corrected fan speed",
                  "NRc corrected core speed", "BPR bypass ratio", "farB burner fuel-air ratio",
                  "htBleed bleed enthalpy", "Nf_dmd demanded fan speed", "PCNfR_dmd demanded corrected fan speed",
                  "W31 HPT coolant bleed", "W32 LPT coolant bleed"]


def _cmapss(path: Path) -> pd.DataFrame:
    cols = ["unit", "cycle", "setting1", "setting2", "setting3"] + [f"s{i + 1}" for i in range(21)]
    return pd.read_csv(path, sep=r"\s+", header=None, names=cols)


def build_cmapss(out: Path, n_cases: int = 8, n_fleet: int = 6, seed: int = 5,
                 fresh: bool = False) -> None:
    rng = random.Random(seed)
    base = RAW / "cmapss" / "data"
    train, test = _cmapss(base / "train_FD001.txt"), _cmapss(base / "test_FD001.txt")
    rul = np.loadtxt(base / "RUL_FD001.txt")
    series_meta = {f"s{i + 1}": {"description": d} for i, d in enumerate(CMAPSS_SENSORS)}
    series_meta |= {f"setting{i}": {"description": f"operational setting {i}"} for i in (1, 2, 3)}
    # pick test units across the RUL range (and with enough history)
    units = [u for u in test["unit"].unique() if (test["unit"] == u).sum() >= 60]
    units = sorted(units, key=lambda u: rul[u - 1])
    picks = [units[int(k)] for k in np.linspace(0, len(units) - 1, n_cases)]
    fleet_units = rng.sample(sorted(train["unit"].unique()), n_fleet)
    if fresh:
        seen = {int(r["variant"].removeprefix("unit")) for r in _default_key("cmapss")}
        assert seen == {int(p) for p in picks}, "default cmapss cases differ from this builder's"
        picks = [u for u in units if int(u) not in seen]
        others = sorted(set(train["unit"].unique()) - set(fleet_units))
        fleet_units = None  # a new fleet per engine, none from the default fleet
    key = []
    for i, u in enumerate(picks):
        eng = test[test["unit"] == u].drop(columns=["unit"]).rename(columns={"cycle": "time"})
        ds = {"engine": (eng, {"description": "Turbofan engine in service (NASA C-MAPSS FD001, one operating "
                                              "condition, HPC degradation). Index = operating cycle.",
                               "series": series_meta})}
        for j, fu in enumerate(fleet_units or rng.sample(others, n_fleet)):
            f = train[train["unit"] == fu].drop(columns=["unit"]).rename(columns={"cycle": "time"})
            ds[f"fleet_{j + 1:02d}"] = (f, {"description": "Another engine of the same type, recorded until "
                                                           "failure (its last cycle is the failure).",
                                            "series": series_meta})
        cid = f"cmapss_{i:02d}"
        sha = _write_case(out, cid, ds)
        q = (f"Dataset `engine` is a turbofan engine in service; it has run {len(eng)} cycles so far. "
             f"Datasets fleet_01..fleet_{n_fleet:02d} are engines of the same type that ran until failure. "
             "How many more operating cycles until this engine fails?\n"
             "End with the line:\nRUL: <number of cycles>")
        key.append({"id": cid, "benchmark": "cmapss", "question": q, "sha256": sha, "variant": f"unit{u}",
                    "scoring": "number_abs", "tolerance": 20, "truth": float(rul[u - 1])})
    _finish(out, key)


# --------------------------------------------------------------------------------------------
# UCI steel industry energy (real data)
# --------------------------------------------------------------------------------------------


def build_steel(out: Path, n_cases: int = 8, days_hist: int = 28, seed: int = 6,
                fresh: bool = False) -> None:
    rng = random.Random(seed)
    d = pd.read_csv(RAW / "uci_steel" / "Steel_industry_data.csv")
    d.columns = [c.strip().lstrip("﻿") for c in d.columns]
    d["timestamp"] = pd.to_datetime(d["date"], format="%d/%m/%Y %H:%M")
    d = d.sort_values("timestamp").reset_index(drop=True)
    d["is_weekday"] = (d["WeekStatus"] == "Weekday").astype(float)
    days = pd.date_range(d["timestamp"].min().normalize() + pd.Timedelta(days=days_hist + 1),
                         d["timestamp"].max().normalize() - pd.Timedelta(days=3), freq="D")
    picks = sorted(rng.sample(list(days), n_cases))
    if fresh:
        picks = sorted(rng.sample([d_ for d_ in days if d_ not in picks], 60))
    key = []
    for i, day in enumerate(picks):
        # Usage_kWh at timestamp t is the energy of the 15 min ending at t
        hist = d[(d["timestamp"] > day - pd.Timedelta(days=days_hist)) & (d["timestamp"] <= day)]
        nxt = d[(d["timestamp"] > day) & (d["timestamp"] <= day + pd.Timedelta(days=1))]
        cal = d[(d["timestamp"] > day) & (d["timestamp"] <= day + pd.Timedelta(days=2))][["timestamp", "is_weekday"]]
        vis = pd.concat([hist[["timestamp", "Usage_kWh", "is_weekday"]], cal]).drop_duplicates("timestamp")
        vis.loc[vis["timestamp"] > day, "Usage_kWh"] = np.nan
        meta = {"description": "Real energy data of a steel plant (DAEWOO, Korea, UCI dataset 851), 15-minute "
                               "readings; Usage_kWh = energy in the 15 minutes ending at the timestamp. "
                               "is_weekday is the calendar (known ahead).",
                "series": {"Usage_kWh": {"unit": "kWh per 15 min"},
                           "is_weekday": {"description": "1 = weekday, 0 = weekend; known ahead"}}}
        cid = f"steel_{i:02d}"
        sha = _write_case(out, cid, {"plant": (vis, meta)})
        q = (f"It is now {day:%Y-%m-%d} 00:00. Estimate the plant's total energy use for tomorrow, i.e. "
             f"{day:%A %Y-%m-%d} 00:00 to 24:00, in kWh (the sum of the next 96 Usage_kWh readings).\n"
             "End with the line:\nTOMORROW_KWH: <number>")
        key.append({"id": cid, "benchmark": "steel", "question": q, "sha256": sha, "variant": f"{day:%a}",
                    "scoring": "number_rel", "tolerance": 0.10, "truth": float(nxt["Usage_kWh"].sum())})
    _finish(out, key)


def build_cmapss_fd003(out: Path, n_fleet: int = 6, seed: int = 3, fresh: bool = False) -> None:
    """Every FD003 test engine with at least 60 cycles, each with its own fleet of training engines."""
    rng = random.Random(seed)
    base = RAW / "cmapss" / "data"
    train, test = _cmapss(base / "train_FD003.txt"), _cmapss(base / "test_FD003.txt")
    rul = np.loadtxt(base / "RUL_FD003.txt")
    series_meta = {f"s{i + 1}": {"description": d} for i, d in enumerate(CMAPSS_SENSORS)}
    series_meta |= {f"setting{i}": {"description": f"operational setting {i}"} for i in (1, 2, 3)}
    units = sorted(u for u in test["unit"].unique() if (test["unit"] == u).sum() >= 60)
    key = []
    for i, u in enumerate(units):
        eng = test[test["unit"] == u].drop(columns=["unit"]).rename(columns={"cycle": "time"})
        ds = {"engine": (eng, {"description": "Turbofan engine in service (NASA C-MAPSS FD003, one operating "
                                              "condition, HPC or fan degradation). Index = operating cycle.",
                               "series": series_meta})}
        for j, fu in enumerate(rng.sample(sorted(train["unit"].unique()), n_fleet)):
            f = train[train["unit"] == fu].drop(columns=["unit"]).rename(columns={"cycle": "time"})
            ds[f"fleet_{j + 1:02d}"] = (f, {"description": "Another engine of the same type, recorded until "
                                                           "failure (its last cycle is the failure).",
                                            "series": series_meta})
        cid = f"cmapss_fd003_{i:02d}"
        sha = _write_case(out, cid, ds)
        q = (f"Dataset `engine` is a turbofan engine in service; it has run {len(eng)} cycles so far. "
             f"Datasets fleet_01..fleet_{n_fleet:02d} are engines of the same type that ran until failure. "
             "How many more operating cycles until this engine fails?\n"
             "End with the line:\nRUL: <number of cycles>")
        key.append({"id": cid, "benchmark": "cmapss_fd003", "question": q, "sha256": sha, "variant": f"unit{u}",
                    "scoring": "number_abs", "tolerance": 20, "truth": float(rul[u - 1])})
    _finish(out, key)


BUILDERS = {"tep": build_tep, "skab": build_skab, "cwru": build_cwru, "cmapss": build_cmapss, "steel": build_steel,
            "cmapss_fd003": build_cmapss_fd003}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("names", nargs="*", default=[n for n in BUILDERS if n != "cmapss_fd003"])
    ap.add_argument("--fresh", action="store_true", help="held-out cases, into benchmarks/build_fresh")
    a = ap.parse_args()
    for name in a.names:
        out = (FRESH if a.fresh else BUILD) / name
        if out.exists():
            shutil.rmtree(out)
        (out / "cases").mkdir(parents=True)
        BUILDERS[name](out, fresh=a.fresh)


if __name__ == "__main__":
    main()
