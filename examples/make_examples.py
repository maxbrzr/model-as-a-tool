"""Generate small synthetic example datasets into ./data (or the dir given as argv[1]).

dosing_<run>.csv  A ratio-controlled dosing loop (water + concentrate), 4 h at 10 s, time in hours.
                  Runs (all events start at 1 h):
                    normal               nothing happens                          -> root cause none
                    water_step           water pump P-A steps up 16 % (the loop
                                         follows; product stays in spec)          -> none
                    sensor_drift         concentrate flow meter FT-B reads up to
                                         +20 % high (the loop doses too little)   -> ft_b
                    pump_wear            concentrate pump P-B loses capacity
                                         100 -> 40 % over 1 h, then saturates     -> pump_b
                    concentrate_offspec  new concentrate batch 65 -> 59 degBx,
                                         nothing measures it directly             -> tank_b
                    stuck_sensor         FT-B freezes at a low reading (0.17); the
                                         loop overdoses until the pump saturates  -> ft_b
                    analyser_bias        AT-F2 reads up to 1.2 degBx too low; the
                                         process itself is fine                   -> at_f2
                    intermittent_pump    P-B loses 50 % capacity for ~3 min every
                                         ~20 min (cavitation); short dips         -> pump_b
                    double_fault         sensor_drift and concentrate_offspec at
                                         the same time                            -> ft_b,tank_b
                    slow_wear            P-B loses capacity 100 -> 40 % over 3 h;
                                         saturates late (early-warning cases)     -> pump_b
                  Inspired by the SUPSI toy case; generated independently, not their data.
energy.csv        Hourly machine energy use with daily/weekly pattern, 8 weeks, datetime index.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd


def dosing(run: str, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    dt_h = 10 / 3600
    t = np.arange(0, 4, dt_h)
    n = len(t)
    fault = t >= 1.0
    ramp = np.clip((t - 1.0) / 0.33, 0, 1)  # 20 min ramp

    water = 1.0 + 0.01 * np.sin(2 * np.pi * t / 1.7) + rng.normal(0, 0.004, n)
    if run == "water_step":
        water = water + 0.16 * fault
    capacity = np.ones(n)
    if run == "pump_wear":
        capacity = np.where(fault, 1 - 0.6 * np.clip((t - 1.0) / 1.0, 0, 1), 1.0)
    elif run == "slow_wear":
        capacity = np.where(fault, 1 - 0.6 * np.clip((t - 1.0) / 3.0, 0, 1), 1.0)
    elif run == "intermittent_pump":
        minute = (t - 1.0) * 60
        burst = fault & ((minute % 20) < 3)
        capacity = np.where(burst, 0.5, 1.0)
    meter_gain = 1 + 0.2 * ramp if run in ("sensor_drift", "double_fault") else np.ones(n)
    stuck = fault if run == "stuck_sensor" else np.zeros(n, bool)

    speed = np.empty(n)
    true_flow = np.empty(n)
    meas_flow = np.empty(n)
    s = 50.0
    for i in range(n):
        true_flow[i] = 0.004 * s * capacity[i] + rng.normal(0, 0.0008)
        meas_flow[i] = 0.17 if stuck[i] else true_flow[i] * meter_gain[i] + rng.normal(0, 0.0008)
        err = 0.2 * water[i] - meas_flow[i]
        s = float(np.clip(s + 40 * err, 30, 100))  # integral (velocity-form) ratio controller
        speed[i] = s

    brix_conc = np.where(fault, 59.0, 65.0) if run in ("concentrate_offspec", "double_fault") else 65.0
    brix = (true_flow * brix_conc) / (water + true_flow) + rng.normal(0, 0.05, n)
    if run == "analyser_bias":
        brix = brix - 1.2 * np.clip((t - 1.0) / 0.5, 0, 1)
    return pd.DataFrame({"time": t, "FT_A": water, "SC_B": speed, "FT_B": meas_flow, "AT_F2": brix})


DOSING_META = {
    "description": "Ratio-controlled dosing line: FFC keeps FT_B = 0.2 * FT_A by adjusting pump speed SC_B. "
                   "AT_F2 measures product concentration. Time in hours.",
    "series": {
        "FT_A": {"unit": "m3/h", "description": "water flow", "normal": 1.0},
        "SC_B": {"unit": "%", "description": "concentrate pump speed (controller output)", "normal": 50,
                 "min": 30, "max": 100},
        "FT_B": {"unit": "m3/h", "description": "concentrate flow (measured)", "normal": 0.2},
        "AT_F2": {"unit": "degBx", "description": "product concentration", "normal": 10.8,
                  "min": 10.5, "max": 11.2},
    },
    "equipment": {
        "tank_a": "water supply tank",
        "pump_a": "water pump P-A (fixed speed); its flow is measured by FT_A",
        "ft_a": "water flow meter (signal FT_A)",
        "tank_b": "concentrate tank, about 65 degBx concentrate (not measured)",
        "pump_b": "concentrate pump P-B; speed SC_B is set by the ratio controller",
        "ft_b": "concentrate flow meter (signal FT_B)",
        "ffc_1": "ratio controller: adjusts SC_B so that FT_B = 0.2 * FT_A",
        "mixer_1": "static mixer",
        "at_f2": "concentration analyser at the filler (signal AT_F2)",
    },
}

RUNS = {"normal": "none", "water_step": "none", "sensor_drift": "ft_b",
        "pump_wear": "pump_b", "concentrate_offspec": "tank_b", "stuck_sensor": "ft_b",
        "analyser_bias": "at_f2", "intermittent_pump": "pump_b", "double_fault": "ft_b,tank_b"}
EARLY_ONLY_RUNS = {"slow_wear": "pump_b"}  # used by the early-warning eval, not the diagnosis eval


def energy(seed: int = 1) -> pd.DataFrame:
    """Hourly machine power over 8 weeks plus a production plan that runs 2 days further.

    planned_shift is known ahead (1 = shift scheduled). Three weekdays are planned
    maintenance stops (no shift), one of them in the 2 days after the last power reading,
    so seasonal models get them wrong and models using the plan get them right.
    """
    rng = np.random.default_rng(seed)
    n_obs, n_plan = 24 * 7 * 8, 24 * 7 * 8 + 48
    idx = pd.date_range("2026-01-05", periods=n_plan, freq="h")
    hour, dow = idx.hour.values, idx.day_of_week.values
    plan = (((hour >= 6) & (hour < 22)) & (dow < 5)).astype(float)
    weekend_shift = ((hour >= 6) & (hour < 22)) & (dow >= 5)
    stop_days = [pd.Timestamp("2026-02-11").date(), pd.Timestamp("2026-02-25").date(),
                 pd.Timestamp("2026-03-03").date()]  # the last one lies after the observed data
    plan[np.isin(idx.date, stop_days)] = 0.0
    load = 40 + 120 * plan + 25 * weekend_shift + 0.02 * np.arange(n_plan) + rng.normal(0, 6, n_plan)
    power = np.where(np.arange(n_plan) < n_obs, load, np.nan)
    return pd.DataFrame({"timestamp": idx, "power_kw": power, "planned_shift": plan})


def main(out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    for k, run in enumerate(RUNS):
        dosing(run, seed=k).to_csv(out / f"dosing_{run}.csv", index=False)
        (out / f"dosing_{run}.meta.json").write_text(json.dumps(DOSING_META, indent=1))
    energy().to_csv(out / "energy.csv", index=False)
    (out / "energy.meta.json").write_text(json.dumps(
        {"description": "Hourly power of one machine, two shifts on weekdays",
         "series": {"power_kw": {"unit": "kW", "max": 200},
                    "planned_shift": {"description": "production plan, 1 = weekday shift scheduled; "
                                                     "known 48 h ahead"}}}, indent=1))
    print(f"wrote examples to {out}")


if __name__ == "__main__":
    main(Path(sys.argv[1] if len(sys.argv) > 1 else "data"))
