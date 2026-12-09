"""Workers, remote backends, covariates and the few-shot tools (no torch needed)."""

from __future__ import annotations

import importlib.util
import socket
import threading
import time
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def data_dir(tmp_path_factory):
    d = tmp_path_factory.mktemp("data")
    spec = importlib.util.spec_from_file_location("make_examples", ROOT / "examples" / "make_examples.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(d)
    return d


@pytest.fixture(autouse=True)
def env(data_dir, tmp_path, monkeypatch):
    monkeypatch.setenv("MAT_DATA_DIR", str(data_dir))
    monkeypatch.setenv("MAT_RESULTS_DIR", str(tmp_path / "results"))


def test_map_quantiles_interpolates_and_reports_clamping():
    from model_as_a_tool.worker.adapters import map_quantiles

    levels = [0.1, 0.5, 0.9]
    native = np.array([[0.0, 0.0], [10.0, 20.0], [20.0, 40.0]])
    out, clamped = map_quantiles(levels, native, [0.01, 0.3, 0.5, 0.99])
    assert np.allclose(out[:, 0], [0, 5, 10, 20]) and np.allclose(out[:, 1], [0, 10, 20, 40])
    assert clamped == [0.01, 0.99]


class FakeAdapter:
    """Stands in for a foundation model: forecasts last value + sum of known-future covariates."""

    name = "fake"
    supports_embed = True

    def info(self):
        return {"model": "fake", "model_id": "test/fake", "license": "MIT", "commercial_use": True,
                "native_quantiles": [0.1, 0.5, 0.9], "past_covariates": True, "future_covariates": True,
                "embeddings": True, "note": ""}

    def load(self):
        pass

    def predict(self, ctx, horizon, quantiles, past, future):
        base = np.full(horizon, ctx[-1]) + sum((v for v in future.values()), np.zeros(horizon))
        return np.stack([base + (q - 0.5) for q in quantiles]), [], sorted(past)

    def embed(self, windows):
        return np.stack([[np.mean(w), np.std(w)] for w in windows])


@pytest.fixture(scope="module")
def worker_url():
    import uvicorn

    from model_as_a_tool.worker import server

    server._adapter = FakeAdapter()
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    cfg = uvicorn.Config(server.app, host="127.0.0.1", port=port, log_level="error")
    srv = uvicorn.Server(cfg)
    t = threading.Thread(target=srv.run, daemon=True)
    t.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.05)
    yield f"http://127.0.0.1:{port}"
    srv.should_exit = True


def test_remote_backend_with_covariates(worker_url):
    from model_as_a_tool.backends import RemoteBackend, list_backends, register
    from model_as_a_tool.core import forecast

    register(RemoteBackend("fake", worker_url))
    row = next(r for r in list_backends() if r["model"] == "fake")
    assert row["available"] and row["covariates"] and row["license"] == "MIT"

    out = forecast("energy/power_kw", 48, model="fake", future_covariates=["energy/planned_shift"])
    assert out["covariates_used"] == ["planned_shift"] and "warning" not in out
    # the fake model adds the known-future plan to the last value: the median must equal that exactly,
    # which proves the plan's future values (not its past) reached the model, aligned to the horizon
    import pandas as pd

    from model_as_a_tool.core.data import get_series
    from model_as_a_tool.core.results import load_result

    p = load_result(out["result_id"])["payload"]
    median = np.asarray(p["values"])[p["quantiles"].index(0.5)]
    plan = get_series("energy/planned_shift").reindex(pd.to_datetime(p["time"])).values
    assert np.allclose(median - out["context"]["last_value"], plan, atol=1e-4)  # worker uses float32


def test_worker_rejects_bad_input(worker_url):
    from model_as_a_tool.backends.remote import _http

    with pytest.raises(RuntimeError, match="future covariate"):
        _http(f"{worker_url}/predict", {"context": [1, 2, 3], "horizon": 2, "future_covariates": {"x": [1, 2]}})


def test_covariates_ignored_by_classical_model_are_flagged():
    from model_as_a_tool.core import forecast

    out = forecast("energy/power_kw", 24, model="ets", season_length=24, future_covariates=["energy/planned_shift"])
    assert "ignores covariates" in out["warning"]


def test_future_covariate_must_cover_horizon():
    from model_as_a_tool.core import forecast

    with pytest.raises(ValueError, match="no values"):
        forecast("energy/power_kw", 96, model="ets", future_covariates=["energy/planned_shift"])  # plan: 48 h


def test_license_filter(monkeypatch, worker_url):
    from model_as_a_tool.backends import RemoteBackend, get_backend, register

    b = register(RemoteBackend("fake_restricted", worker_url))
    b.available()
    b.available = lambda: (True, "ok")  # keep the flag set below
    b.commercial_use = False
    monkeypatch.setenv("MAT_ALLOW_RESTRICTED", "0")
    with pytest.raises(RuntimeError, match="restricts commercial use"):
        get_backend("fake_restricted")


def test_find_similar_finds_the_other_maintenance_day():
    from model_as_a_tool.core import find_similar

    out = find_similar(["energy/power_kw"], "2026-02-11T00:00", "2026-02-11T23:00")
    best = out["matches"][0]
    assert best["start"].startswith("2026-02-25") and best["distance"] < out["median_distance"] / 3


def test_classify_window_scans_pump_wear():
    from model_as_a_tool.core import classify_window

    refs = [f"dosing_pump_wear/{c}" for c in ("SC_B", "FT_B", "AT_F2")]
    out = classify_window(refs, [{"label": "normal", "start": "0.1", "end": "0.6"},
                                 {"label": "saturated", "start": "2.2", "end": "2.6"}], start="0", end="4")
    segs = out["segments"]
    assert segs[0]["label"] == "normal" and segs[-1]["label"] == "saturated"
    assert 1.6 < next(s["start"] for s in segs if s["label"] == "saturated") < 2.3
    with pytest.raises(ValueError, match="two labels"):
        classify_window(refs, [{"label": "normal", "start": "0.1", "end": "0.6"}])


def test_classify_window_takes_examples_from_another_dataset():
    from model_as_a_tool.core import classify_window

    cols = ("SC_B", "FT_B", "AT_F2")
    # labelled log = the pump-wear run; classify the late part of the same run read as the target
    ex = [{"label": "normal", "dataset": "dosing_pump_wear", "start": "0.1", "end": "0.6"},
          {"label": "saturated", "dataset": "dosing_pump_wear", "start": "2.2", "end": "2.6"}]
    out = classify_window([f"dosing_normal/{c}" for c in cols], ex, windows=[{"start": "0.5", "end": "1.5"}])
    assert out["results"][0]["label"] == "normal"
    out = classify_window([f"dosing_pump_wear/{c}" for c in cols], ex, windows=[{"start": "3", "end": "4"}])
    assert out["results"][0]["label"] == "saturated"
