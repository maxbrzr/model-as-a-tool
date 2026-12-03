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
