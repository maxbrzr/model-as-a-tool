"""End-to-end checks of the core tools on the synthetic example datasets."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="session", autouse=True)
def workspace(tmp_path_factory):
    data = tmp_path_factory.mktemp("data")
    spec = importlib.util.spec_from_file_location("make_examples", ROOT / "examples" / "make_examples.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(data)
    mp = pytest.MonkeyPatch()
    mp.setenv("MAT_DATA_DIR", str(data))
    mp.setenv("MAT_RESULTS_DIR", str(tmp_path_factory.mktemp("results")))
    yield data
    mp.undo()


from model_as_a_tool import core  # noqa: E402
from model_as_a_tool.core.results import compact, load_result  # noqa: E402


def test_list_and_describe():
    names = {d["dataset"] for d in core.list_datasets()}
    assert {"dosing_normal", "dosing_sensor_drift", "dosing_pump_wear", "energy"} <= names
    d = core.describe_series("dosing_normal/AT_F2")
    assert d["meta"]["unit"] == "degBx" and 10.5 < d["mean"] < 11.2
    v = core.view_series("dosing_normal/SC_B", max_points=20)
    assert v["n_returned"] == 20


def test_quality_flags_saturated_pump():
    q = core.check_quality("dosing_pump_wear/SC_B")
    assert any(i["type"] == "flatline" and i["value"] == 100.0 for i in q["issues"])
    assert core.check_quality("dosing_normal/FT_A")["verdict"] == "clean"


@pytest.mark.parametrize("method", ["zscore", "hotelling_t2", "isolation_forest"])
def test_anomalies_found_in_faults_not_normal(method):
    refs = lambda run: [f"dosing_{run}/{c}" for c in ("FT_A", "SC_B", "FT_B", "AT_F2")]  # noqa: E731
    for run in ("pump_wear", "sensor_drift"):
        fault = core.detect_anomalies(refs(run), method=method, reference_end="0.9")
        assert fault["n_events"] >= 1 and 0.9 < fault["first_event_start"] < 1.3
        if method != "zscore":
            assert fault["fraction_flagged"] > 0.8
    # The 0-0.9 h reference covers only part of the normal water-flow oscillation, so the
    # multivariate detectors raise some false alarms; they must still separate clearly.
    normal = core.detect_anomalies(refs("normal"), method=method, reference_end="0.9")
    assert normal["fraction_flagged"] < 0.2


def test_forecast_band_anomaly():
    out = core.detect_anomalies(["dosing_sensor_drift/AT_F2"], method="forecast_band", model="ets",
                                reference_end="0.9", resample_every=0.05)
    assert out["n_events"] >= 1


def test_change_points_at_fault_onset():
    out = core.detect_change_points("dosing_sensor_drift/SC_B", kind="slope")
    assert any(0.95 < c["time"] < 1.3 for c in out["change_points"])


def test_relation_check_detects_drifting_meter():
    """Measured flow vs pump speed: holds in normal run, breaks when the meter drifts."""
    ok = core.relation_check("dosing_normal/FT_B", ["dosing_normal/SC_B"], reference_end="0.9")
    bad = core.relation_check("dosing_sensor_drift/FT_B", ["dosing_sensor_drift/SC_B"], reference_end="0.9")
    assert ok["first_break_time"] is None
    assert bad["first_break_time"] is not None and 1.0 <= bad["first_break_time"] < 1.5
    assert "above" in bad["interpretation"]  # meter reads more than the pump speed implies


def test_relation_check_gp():
    out = core.relation_check("dosing_sensor_drift/FT_B", ["dosing_sensor_drift/SC_B"],
                              reference_end="0.9", model="gp")
    assert "kernel" in out["fit_on_reference"]


def test_compare_windows_ranks_pump_speed_first():
    out = core.compare_windows([f"dosing_sensor_drift/{c}" for c in ("FT_A", "SC_B", "FT_B", "AT_F2")],
                               "0", "0.9", "2", "4")
    assert out["series"][0]["series"] == "dosing_sensor_drift/SC_B"


def test_forecast_and_backtest():
    fc = core.forecast("energy/power_kw", 48, model="seasonal_naive", season_length=24)
    assert fc["horizon_steps"] == 48 and load_result(fc["result_id"])["kind"] == "fc"
    bt = core.backtest_compare("energy/power_kw", 24, models=["naive", "seasonal_naive", "nope"],
                               season_length=24)
    assert bt["best_model"] == "seasonal_naive"
    assert any("error" in r for r in bt["ranking"])


def test_outputs_are_compact_json():
    out = compact(core.detect_anomalies(["dosing_pump_wear/SC_B"], reference_end="0.9"))
    assert len(json.dumps(out)) < 8000


@pytest.mark.skipif(importlib.util.find_spec("matplotlib") is None, reason="plot extra not installed")
def test_plot_with_overlay():
    fc = core.forecast("energy/power_kw", 24, model="naive")
    assert Path(core.plot_series(["energy/power_kw"], start="2026-02-20", result_overlay=fc["result_id"])).exists()


def test_mcp_server_lists_tools():
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    import os

    async def run():
        params = StdioServerParameters(command=sys.executable, args=["-m", "model_as_a_tool.mcp_server"],
                                       env=dict(os.environ))
        async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
            await s.initialize()
            tools = {t.name for t in (await s.list_tools()).tools}
            res = await s.call_tool("describe_series", {"series": "dosing_normal/FT_B"})
            return tools, json.loads(res.content[0].text)

    tools, desc = anyio.run(run)
    assert {"forecast", "detect_anomalies", "relation_check", "compare_windows"} <= tools
    assert desc["series"] == "dosing_normal/FT_B"


def test_characterize_change_patterns(tmp_path, monkeypatch):
    rng = np.random.default_rng(0)
    n = 600
    t = np.arange(n, dtype=float)
    noise = lambda: rng.normal(0, 1, n)  # noqa: E731
    fault = t >= 300
    df = pd.DataFrame({"time": t,
                       "flat": noise(),
                       "step": noise() + 8 * fault,
                       "drift": noise() + np.where(fault, (t - 300) * 0.05, 0),
                       "noisy": noise() * np.where(fault, 5, 1),
                       "osc": noise() + np.where(fault, 6 * np.sin(2 * np.pi * t / 12), 0)})
    df.to_csv(tmp_path / "sig.csv", index=False)
    monkeypatch.setenv("MAT_DATA_DIR", str(tmp_path))
    out = core.characterize_change([f"sig/{c}" for c in ("flat", "step", "drift", "noisy", "osc")],
                                   start="300", reference_end="299", top=10)
    got = {r["series"].split("/")[1]: r for r in out["changed"]}
    assert got["flat"]["pattern"] == "unchanged"
    assert got["step"]["pattern"] == "step"
    assert got["drift"]["pattern"] == "drift"
    assert got["noisy"]["pattern"] == "variance_increase"
    assert got["osc"]["pattern"] == "oscillation" and abs(got["osc"]["period_samples"] - 12) <= 1


def test_rolling_std_and_trend_effect(tmp_path, monkeypatch):
    rng = np.random.default_rng(1)
    n = 400
    t = np.arange(n, dtype=float)
    noisy = rng.normal(0, 1, n) * np.where((t >= 250) & (t < 320), 6, 1)
    warming = 0.05 * t + rng.normal(0, 0.3, n)  # drifts the whole time, no fault
    pd.DataFrame({"time": t, "vib": noisy, "temp": warming}).to_csv(tmp_path / "rig.csv", index=False)
    monkeypatch.setenv("MAT_DATA_DIR", str(tmp_path))
    out = core.detect_anomalies(["rig/vib"], feature="rolling_std", window=10, reference_end="200",
                                start="200", threshold=3.0)
    ev = max(out["events"], key=lambda e: e["n_points"])
    assert 240 <= float(ev["start"]) <= 265 and 310 <= float(ev["end"]) <= 335
    cw = {r["series"]: r for r in core.compare_windows(["rig/temp", "rig/vib"], "0", "199", "250", "320")["series"]}
    assert abs(cw["rig/temp"]["effect_size"]) > 3 and abs(cw["rig/temp"]["effect_vs_trend"]) < 3
    assert cw["rig/vib"]["std_ratio"] > 3


def test_estimate_rul(tmp_path, monkeypatch):
    rng = np.random.default_rng(2)

    def unit(life, run=None):
        c = np.arange(1, (run or life) + 1)
        wear = (c / life) ** 2
        return pd.DataFrame({"time": c, "s1": 10 * wear + rng.normal(0, 0.3, len(c)),
                             "s2": -5 * wear + rng.normal(0, 0.3, len(c)), "flat": rng.normal(0, 1, len(c))})

    for i, life in enumerate((180, 200, 220, 240, 260), 1):
        unit(life).to_csv(tmp_path / f"fleet_{i}.csv", index=False)
    unit(210, run=170).to_csv(tmp_path / "eng.csv", index=False)  # true RUL 40
    monkeypatch.setenv("MAT_DATA_DIR", str(tmp_path))
    out = core.estimate_rul("eng", [f"fleet_{i}" for i in range(1, 6)])
    assert "flat" not in out["signals_used"]
    assert abs(out["recommended_rul"] - 40) <= 20


def test_register_dataset(tmp_path, monkeypatch):
    import pandas as pd

    src = tmp_path / "upload"
    src.mkdir()
    pd.DataFrame({"ts": pd.date_range("2026-01-01", periods=50, freq="min"), "temp": range(50),
                  "op": ["a"] * 50}).to_csv(src / "oven.csv", index=False)
    monkeypatch.setenv("MAT_USER_DATA_DIR", str(tmp_path / "store"))

    monkeypatch.delenv("MAT_IMPORT_DIRS", raising=False)
    with pytest.raises(PermissionError):  # no import folder allowed by default
        core.register_dataset(str(src / "oven.csv"), "oven")

    monkeypatch.setenv("MAT_IMPORT_DIRS", str(src))
    out = core.register_dataset(str(src / "oven.csv"), "oven", time_column="ts",
                                series_meta={"temp": {"unit": "degC"}})
    assert out["series"] == ["temp"] and out["n_rows"] == 50 and out["time_is_datetime"]
    assert out["dropped_non_numeric_columns"] == ["op"]
    assert core.describe_series("oven/temp")["meta"]["unit"] == "degC"
    assert "oven" in {d["dataset"] for d in core.list_datasets()}
    with pytest.raises(FileExistsError):
        core.register_dataset(str(src / "oven.csv"), "oven")
    with pytest.raises(ValueError):
        core.register_dataset(str(src / "oven.csv"), "../evil")


def _mcp_call(tool, args):
    """-> (is_error, text) of a tool call through a real MCP client session (in-memory stdio server)."""
    import os

    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def run():
        params = StdioServerParameters(command=sys.executable, args=["-m", "model_as_a_tool.mcp_server"],
                                       env=dict(os.environ))
        async with stdio_client(params) as (r, w), ClientSession(r, w) as s:
            await s.initialize()
            res = []
            for t, a in zip(tool, args):
                out = await s.call_tool(t, a)
                res.append((out.is_error, out.content[0].text))
            return res

    return anyio.run(run)


def test_tool_arguments_accept_what_agents_send():
    """Calls that agents really made in the evals and that used to be rejected."""
    d = "dosing_normal"
    calls = [("view_series", {"series": f"{d}/FT_A", "start": 0.97, "end": 1.06}),
             ("compare_windows", {"series": f"{d}/FT_A", "a_start": 0, "a_end": 1, "b_start": 2.0, "b_end": 3}),
             ("check_quality", {"series": [f"{d}/FT_A", f"{d}/FT_B"]}),
             ("describe_series", {"series": [f"{d}/FT_A"]}),
             ("compare_windows", {"series": f"{d}/FT_A", "a_start": "0", "a_end": "1", "b_start": "2", "b_end": "3"})]
    out = _mcp_call(*zip(*calls))
    for (tool, _), (is_error, text) in zip(calls, out):
        assert not is_error and "error" not in json.loads(text), (tool, text[:300])
    assert set(json.loads(out[2][1])["results"]) == {f"{d}/FT_A", f"{d}/FT_B"}
    assert json.loads(out[1][1])["series"] == json.loads(out[4][1])["series"]  # 0 and "0" mean the same


def test_tool_arguments_reject_unknown_with_usage():
    d = "dosing_normal"
    calls = [("compare_windows", {"series": [f"{d}/FT_A"], "window_a_start": 0, "window_a_end": 1,
                                  "window_b_start": 2, "window_b_end": 3}),
             # used to be ignored silently: the result was for another window than the agent asked for
             ("relation_check", {"target": f"{d}/FT_B", "inputs": [f"{d}/SC_B"], "test_start": 1.5}),
             ("backtest_compare", {"series": f"{d}/FT_B"}),
             ("forecast", {"series": f"{d}/FT_B", "horizon": "many"}),
             ("describe_serie", {"series": f"{d}/FT_B"}),
             ("compare_windows", {"series": f"{d}/FT_B", "start_a": 0, "end_a": 1, "start_b": 2, "end_b": 3})]
    out = _mcp_call(*zip(*calls))
    assert all(is_error for is_error, _ in out)
    assert "did you mean 'a_start'" in out[0][1] and "Usage: compare_windows(series: list, a_start: str|number" in out[0][1]
    assert "did you mean 'start'" in out[1][1]
    assert "missing argument 'horizon'" in out[2][1]
    assert "argument 'horizon'" in out[3][1] and "Usage: forecast(" in out[3][1]
    assert "'describe_series'" in out[4][1]
    assert "'start_a' (did you mean 'a_start'?)" in out[5][1]


def test_time_type_must_match_dataset():
    with pytest.raises(ValueError, match="uses timestamps"):
        core.describe_series("energy/power_kw", start=8.0)
    with pytest.raises(ValueError, match="numeric"):
        core.describe_series("dosing_normal/FT_A", start="2026-01-01")


def test_zero_is_a_start_time():
    kw = dict(reference_start=1.0, reference_end=2.0)
    a = core.detect_anomalies(["dosing_normal/FT_A"], start=0.0, **kw)
    assert a["test_window"][0] == 0 and a["test_window"] == core.detect_anomalies(["dosing_normal/FT_A"], start="0", **kw)["test_window"]


def test_find_similar_bounds_memory(tmp_path, monkeypatch):
    from model_as_a_tool.core import similarity

    n = 57_000
    pd.DataFrame({"time": np.arange(n), "v": np.random.default_rng(0).normal(size=n)}).to_csv(tmp_path / "vib.csv", index=False)
    monkeypatch.setenv("MAT_DATA_DIR", str(tmp_path))
    out = core.find_similar(["vib/v"], 0, 11_999)
    assert out["candidates_compared"] * out["window_samples"] <= similarity.MAX_VALUES * 1.01


# --- planned tasks: filling gaps, soft sensor, optimisation ---------------------------------------


def _write(workspace, name, df):
    df.to_csv(workspace / f"{name}.csv", index=False)


def test_fill_gaps_kalman_and_regression(workspace):
    rng = np.random.default_rng(1)
    t = np.arange(2000.0)
    drive = np.sin(t / 15) + 0.3 * rng.normal(size=len(t)).cumsum() / 10  # fast-moving input
    temp = 50 + 3 * drive + 0.05 * rng.normal(size=len(t))
    holes = temp.copy()
    for a in range(100, 1900, 150):
        holes[a: a + 12] = np.nan
    _write(workspace, "gappy", pd.DataFrame({"t": t, "temp": holes, "drive": drive}))
    # also a time gap: rows 1950-1959 dropped entirely
    df = pd.read_csv(workspace / "gappy.csv")
    _write(workspace, "gappy", df[(df.t < 1950) | (df.t >= 1960)])

    k = core.fill_gaps("gappy/temp")
    assert k["method"] == "kalman" and k["n_missing"] == 12 * 12 + 10
    from model_as_a_tool.core.data import get_series
    filled = get_series(k["saved_as"])
    assert filled.notna().all() and len(filled) == 2000
    assert get_series("gappy_filled/temp_estimated").sum() == k["n_missing"]

    r = core.fill_gaps("gappy/temp", using=["drive"], save_as="gappy_reg")
    chk = r["check_on_known_values"]
    assert r["method"] == "regression"
    assert chk["mae"] < 0.5 * chk["mae_linear_interpolation"]  # the input explains what the line misses
    truth = 50 + 3 * pd.read_csv(workspace / "gappy.csv").set_index("t")["drive"]
    est = get_series("gappy_reg/temp")
    hole = est.index[get_series("gappy_reg/temp_estimated") == 1]
    hole = hole[hole < 1950]
    assert np.mean(np.abs(est[hole] - truth[hole])) < 0.3


def test_estimate_quality_beats_last_lab_value(workspace):
    rng = np.random.default_rng(2)
    t = np.arange(3000.0)
    a = np.sin(t / 40) + 0.1 * rng.normal(size=len(t))
    b = np.cos(t / 90) + 0.1 * rng.normal(size=len(t))
    noise = 0.1 * rng.normal(size=len(t))
    true_q = 10 + 2 * a - b
    lab = np.full(len(t), np.nan)
    lab[::50] = true_q[::50] + noise[::50]  # a lab sample every 50 steps
    _write(workspace, "plant", pd.DataFrame({"t": t, "a": a, "b": b, "c": rng.normal(size=len(t)), "brix": lab}))
    (workspace / "plant.meta.json").write_text(json.dumps({"series": {"brix": {"unit": "degBx", "max": 12.5}}}))

    q = core.estimate_quality("plant/brix", ["a", "b", "c"])
    assert q["n_lab_values"] == 60 and q["better_than_holding_last_value"]
    assert q["cv_mae"][q["method"]] < 0.3 * q["mae_hold_last_lab_value"]
    assert q["input_importance"][-1]["series"] == "plant/c"  # the unrelated input matters least
    from model_as_a_tool.core.data import get_series
    est = get_series(q["saved_as"])
    assert len(est) == 3000 and np.mean(np.abs(est.values - true_q)) < 0.2
    assert any(p["type"] == "estimate_outside_limits" for p in q["limit_periods"])


def test_suggest_next_setpoint_finds_optimum(workspace):
    rng = np.random.default_rng(3)

    def run(temp, dose):  # yield peaks at temp 72, dose 1.4; impurity rises with temp
        return 90 - 0.05 * (temp - 72) ** 2 - 20 * (dose - 1.4) ** 2 + 0.1 * rng.normal(), 0.02 * temp

    trials = [(T, D, *run(T, D)) for T, D in zip(rng.uniform(50, 90, 5), rng.uniform(0.5, 2.5, 5))]
    for _ in range(12):
        _write(workspace, "trials", pd.DataFrame([(i, *tr) for i, tr in enumerate(trials)],
                                                 columns=["trial", "temp", "dose", "yield", "impurity"]))
        s = core.suggest_next_setpoint("trials/yield", ["temp", "dose"],
                                       bounds={"temp": [50, 90], "dose": [0.5, 2.5]})
        nxt = s["suggestions"][0]["setpoints"]
        trials.append((nxt["trials/temp"], nxt["trials/dose"], *run(nxt["trials/temp"], nxt["trials/dose"])))
    best = max(trials, key=lambda r: r[2])
    assert best[2] > 89.5 and abs(best[0] - 72) < 4 and abs(best[1] - 1.4) < 0.15

    # with an impurity limit below the unconstrained optimum's (0.02 * 72 = 1.44), suggestions respect it
    c = core.suggest_next_setpoint("trials/yield", ["temp", "dose"], bounds={"temp": [50, 90], "dose": [0.5, 2.5]},
                                   constraints=[{"series": "impurity", "max": 1.3}], n_suggestions=3)
    assert len(c["suggestions"]) == 3
    assert all(sg["setpoints"]["trials/temp"] < 66 for sg in c["suggestions"])


# --- more classical models (2026-12-09) -----------------------------------------------------------


def test_drift_control_charts():
    refs = lambda run: [f"dosing_{run}/SC_B"]  # noqa: E731  (the pump speed shows the meter drift)
    for method in ("cusum", "ewma"):
        drift = core.detect_anomalies(refs("sensor_drift"), method=method, reference_end="0.9")
        assert drift["n_events"] >= 1 and 0.9 < drift["first_event_start"] < 1.2 and drift["fraction_flagged"] > 0.8
    c = core.detect_anomalies(refs("sensor_drift"), method="cusum", reference_end="0.9")
    assert 0.95 < c["drift_onsets"][0]["estimated_onset"] < 1.1
    q = core.check_quality("dosing_sensor_drift/SC_B", reference_end="0.9")
    assert any(i["type"] == "drift" and i["mean_shift_since_onset"] < -3 for i in q["issues"])
    assert not any(i["type"] == "drift" for i in core.check_quality("dosing_normal/SC_B")["issues"])


@pytest.mark.parametrize("method", ["matrix_profile", "autoencoder"])
def test_shape_and_autoencoder_detectors(method, workspace):
    rng = np.random.default_rng(5)
    t = np.arange(4000.0)
    x = np.sin(t / 10) + 0.05 * rng.normal(size=len(t))
    x[3000:3060] = np.sign(np.sin(t[3000:3060] / 10))  # the wave turns square for a while
    _write(workspace, "wave", pd.DataFrame({"t": t, "x": x}))
    r = core.detect_anomalies(["wave/x"], method=method, reference_end="2000", start="2001", window=40)
    assert r["n_events"] >= 1
    assert any(2950 <= e["peak_time"] <= 3110 for e in r["events"])
    assert r["fraction_flagged"] < 0.1


def test_fill_gaps_gp(workspace):
    rng = np.random.default_rng(6)
    t = np.arange(1500.0)
    y = np.sin(t / 30) + 0.02 * rng.normal(size=len(t))
    for a in range(100, 1400, 120):
        y[a: a + 15] = np.nan
    _write(workspace, "smooth", pd.DataFrame({"t": t, "y": y}))
    r = core.fill_gaps("smooth/y", method="gp", save_as="smooth_gp")
    chk = r["check_on_known_values"]
    assert chk["mae"] < chk["mae_linear_interpolation"] and r["gaps"][0]["max_sd"] > 0


def test_granger_direction(workspace):
    rng = np.random.default_rng(0)
    n = 3000
    x = np.zeros(n)
    for i in range(1, n):
        x[i] = 0.8 * x[i - 1] + rng.normal()
    y = np.r_[np.zeros(4), x[:-4]] * 1.5 + rng.normal(size=n)
    _write(workspace, "cause", pd.DataFrame({"t": np.arange(n, dtype=float), "x": x, "y": y}))
    g = core.lagged_correlation("cause/x", "cause/y", max_lag=10, granger=True)["granger"]
    assert g["x_causes_y"]["significant"] and not g["y_causes_x"]["significant"]
    assert g["x_causes_y"]["best_lag_samples"] == 4


@pytest.mark.parametrize("method", ["fft", "minirocket"])
def test_classify_new_methods(method, workspace):
    rng = np.random.default_rng(7)
    t = np.arange(6000) / 1000.0
    hum = np.sin(2 * np.pi * 50 * t)
    x = 0.3 * rng.normal(size=len(t)) + hum
    x[2000:3000] += 0.8 * np.sin(2 * np.pi * 230 * t[2000:3000])  # a fault adds a high tone
    x[5000:6000] += 0.8 * np.sin(2 * np.pi * 230 * t[5000:6000])
    _write(workspace, "vib", pd.DataFrame({"t": t, "x": x}))
    ex = [{"label": "normal", "start": 0.0, "end": 1.0}, {"label": "fault", "start": 2.0, "end": 3.0}]
    r = core.classify_window(["vib/x"], ex, windows=[{"start": 3.5, "end": 4.5}, {"start": 5.0, "end": 5.999}],
                             method=method)
    assert [w["label"] for w in r["results"]] == ["normal", "fault"]


def test_find_similar_dtw(workspace):
    t = np.arange(3000.0)
    x = np.zeros(len(t))
    bump = np.sin(np.linspace(0, np.pi, 60)) ** 2
    x[500:560] = bump
    x[2000:2072] = np.interp(np.linspace(0, 59, 72), np.arange(60), bump)  # same bump, 20 % slower
    x += 0.01 * np.random.default_rng(8).normal(size=len(t))
    _write(workspace, "bumps", pd.DataFrame({"t": t, "x": x}))
    r = core.find_similar(["bumps/x"], query_start=490, query_end=570, method="dtw", top_k=1)
    assert 1980 <= r["matches"][0]["start"] <= 2020 and r["matches"][0]["distance"] < 0.5 * r["median_distance"]


@pytest.mark.parametrize("model", ["sarimax", "gbm"])
def test_classical_forecast_uses_the_plan(model):
    r = core.backtest_compare("energy/power_kw", horizon=24, models=[model, "ets"], n_windows=2, season_length=24,
                              future_covariates=["energy/planned_shift"])
    mase = {x["model"]: x["MASE"] for x in r["ranking"]}
    assert mase[model] < 0.5 * mase["ets"]


def test_rul_extras(workspace):
    rng = np.random.default_rng(9)
    for i, life in enumerate([180, 200, 220, 240, 210, 190]):
        c = np.arange(life)
        wear = np.exp(c / life * 3) / np.exp(3)
        _write(workspace, f"unit_{i}", pd.DataFrame({"cycle": c, "s1": wear + 0.02 * rng.normal(size=life),
                                                     "s2": -2 * wear + 0.02 * rng.normal(size=life)}))
    c = np.arange(150)
    wear = np.exp(c / 200 * 3) / np.exp(3)
    _write(workspace, "unit_test", pd.DataFrame({"cycle": c, "s1": wear, "s2": -2 * wear}))
    r = core.estimate_rul("unit_test", [f"unit_{i}" for i in range(6)], extra=["gp", "weibull", "wear_curve"])
    assert r["recommended_rul"] == r["regression"]["rul"]  # the extras don't change the answer
    assert r["gp"]["interval_90"][0] <= r["gp"]["rul"] <= r["gp"]["interval_90"][1]
    assert 0 < r["weibull"]["rul"] < 120 and r["weibull"]["range_10_90"][0] < r["weibull"]["range_10_90"][1]
    assert r["wear_curve"]["model"] == "trend" and r["wear_curve"]["rul"] is not None
    with pytest.raises(ValueError):
        core.estimate_rul("unit_test", ["unit_0", "unit_1"], extra=["bogus"])


# --- foundation-model workers: only with MAT_TEST_WORKERS="tabpfn=http://localhost:8106,moment=...,tspulse=..."


def _with_workers():
    import os

    from model_as_a_tool.backends import RemoteBackend, register

    spec = os.environ.get("MAT_TEST_WORKERS", "")
    if not spec:
        pytest.skip("set MAT_TEST_WORKERS to test the model workers")
    names = []
    for item in spec.split(","):
        name, _, url = item.partition("=")
        register(RemoteBackend(name.strip(), url.strip()))
        names.append(name.strip())
    return names


def test_workers_end_to_end(workspace):
    names = _with_workers()
    rng = np.random.default_rng(10)
    t = np.arange(2000.0)
    temp = 50 + 3 * np.sin(t / 15) + 0.05 * rng.normal(size=len(t))
    for a in range(100, 1900, 150):
        temp[a: a + 12] = np.nan
    _write(workspace, "gappy", pd.DataFrame({"t": t, "temp": temp}))
    a_, b_ = np.sin(t / 40), np.cos(t / 90)
    lab = np.full(len(t), np.nan)
    lab[::40] = (10 + 2 * a_ - b_)[::40]
    _write(workspace, "plant", pd.DataFrame({"t": t, "a": a_, "b": b_, "c": rng.normal(size=len(t)), "brix": lab}))
    T, D = rng.uniform(50, 90, 8), rng.uniform(0.5, 2.5, 8)
    _write(workspace, "trials", pd.DataFrame({"trial": range(8), "temp": T, "dose": D,
                                              "yield": 90 - 0.05 * (T - 72) ** 2 - 20 * (D - 1.4) ** 2}))
    for m in {"moment", "tspulse"} & set(names):
        r = core.fill_gaps("gappy/temp", method=m, save_as=f"gappy_{m}")
        assert r["n_missing"] > 0 and r["check_on_known_values"]["mae"] < r["check_on_known_values"]["signal_std"]
        a = core.detect_anomalies(["dosing_normal/SC_B"], method="reconstruction", model=m, reference_end="0.9")
        assert a["fraction_flagged"] < 0.05
        s = core.find_similar(["dosing_pump_wear/SC_B"], query_start="1.5", query_end="1.8", method="embedding",
                              model=m, top_k=1)
        assert s["matches"]
    if "tabpfn" in names:
        q = core.estimate_quality("plant/brix", ["a", "b", "c"], method="tabpfn")
        assert q["better_than_holding_last_value"]
        o = core.suggest_next_setpoint("trials/yield", ["temp", "dose"], surrogate="tabpfn",
                                       bounds={"temp": [50, 90], "dose": [0.5, 2.5]})
        assert o["suggestions"] and o["surrogate"] == "tabpfn"
        f = core.forecast("energy/power_kw", horizon=12, model="tabpfn", future_covariates=["energy/planned_shift"])
        assert f["horizon_steps"] == 12
