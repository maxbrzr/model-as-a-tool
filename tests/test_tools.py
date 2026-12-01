"""End-to-end checks of the core tools on the synthetic example datasets."""

from __future__ import annotations

import importlib.util
import json
import sys
from pathlib import Path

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
