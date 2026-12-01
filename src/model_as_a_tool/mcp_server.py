"""MCP adapter: exposes the core tools to any MCP-capable harness.

Run over stdio (default, for harnesses that spawn the server) or streamable
HTTP (for Docker / shared deployments):

    mat-mcp                      # stdio
    mat-mcp --http --port 8000   # http://host:8000/mcp
"""

from __future__ import annotations

import argparse
import json
import os
from typing import Any, Callable

from mcp.server.mcpserver import Image, MCPServer

from . import __version__, core
from .backends import list_backends
from .core.results import compact, load_result

MAX_CHARS = int(os.environ.get("MAT_MAX_CHARS", "8000"))

INSTRUCTIONS = """\
Time-series model tools for manufacturing data. The data stays on the server:
refer to series as "dataset/column" (see list_datasets), never paste values.
Times are ISO timestamps or plain numbers (e.g. hours), matching the dataset.
Prefer these tools over computing statistics yourself: they return calibrated
uncertainty, reference-window comparisons and model provenance. Results with a
result_id are stored and can be plotted (plot_series result_overlay=...).
Typical flow: list_datasets -> describe_series / check_quality ->
detect_anomalies / detect_change_points / compare_windows -> relation_check /
lagged_correlation to locate the cause -> forecast for what happens next.
"""

mcp = MCPServer("model-as-a-tool", instructions=INSTRUCTIONS, version=__version__)


def _run(fn: Callable[..., Any], **kwargs) -> dict[str, Any]:
    """Call a core function; turn errors into a message the agent can act on; cap size."""
    try:
        out = compact(fn(**kwargs))
    except Exception as exc:  # noqa: BLE001 - surfaced to the agent
        return {"error": f"{type(exc).__name__}: {exc}"}
    text = json.dumps(out)
    if len(text) > MAX_CHARS:
        return {"truncated": True, "note": f"output over {MAX_CHARS} chars; narrow the window or "
                "ask for fewer series", "preview": text[:MAX_CHARS]}
    return out


@mcp.tool()
def list_datasets() -> dict:
    """List available datasets with their time range and series names."""
    return _run(lambda: {"datasets": core.list_datasets()})


@mcp.tool()
def register_dataset(source: str, name: str, time_column: str | None = None, description: str | None = None,
                     series_meta: dict | None = None, overwrite: bool = False) -> dict:
    """Load a CSV or Parquet file the user provides into the tool server as dataset `name`, so it can be
    analysed by reference ("name/column") without pasting data. source: an http(s) URL, or a server-side
    path inside the allowed import folders. series_meta: optional {column: {unit, description, normal,
    min, max}}. Returns rows, time range and series names, never the data."""
    return _run(core.register_dataset, source=source, name=name, time_column=time_column,
                description=description, series_meta=series_meta, overwrite=overwrite)


@mcp.tool()
def list_models() -> dict:
    """List forecasting models (foundation models, classical, baselines) and whether each is available."""
    return _run(lambda: {"models": list_backends()})


@mcp.tool()
def describe_series(series: str, start: str | None = None, end: str | None = None) -> dict:
    """Summary statistics of one series: sampling, missing values, quantiles, trend,
    first-third vs last-third mean, and metadata (unit, normal value, limits)."""
    return _run(core.describe_series, ref=series, start=start, end=end)


@mcp.tool()
def view_series(series: str, start: str | None = None, end: str | None = None, max_points: int = 60) -> dict:
    """Values of one series in a window, bucket-averaged (with min/max) to at most max_points (<=200) rows.
    Use for a quick look; use the analysis tools for conclusions."""
    return _run(core.view_series, ref=series, start=start, end=end, max_points=max_points)


@mcp.tool()
def plot_series(series: list[str], start: str | None = None, end: str | None = None,
                title: str | None = None, result_overlay: str | None = None) -> Image | dict:
    """Plot one or more series (stacked) as a PNG. result_overlay: a forecast result_id to draw its band."""
    try:
        path = core.plot_series(series, start, end, title, result_overlay)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}
    return Image(path=path)


@mcp.tool()
def check_quality(series: str, start: str | None = None, end: str | None = None) -> dict:
    """Data-quality check: missing values, time gaps, flatlines (stuck sensor), spikes, out-of-range values.
    Run this before trusting a signal: a sensor fault can look like a process fault."""
    return _run(core.check_quality, ref=series, start=start, end=end)


@mcp.tool()
def forecast(series: str, horizon: int, model: str = "auto", quantiles: list[float] | None = None,
             context_start: str | None = None, context_end: str | None = None,
             season_length: int | None = None, resample_every: float | None = None,
             covariates: list[str] | None = None, future_covariates: list[str] | None = None) -> dict:
    """Probabilistic forecast of one series for `horizon` steps after context_end (default: last reading).
    model: 'auto' (best available foundation model, else ETS) or a name from list_models
    (chronos2, tirex2, toto2, timesfm25, timestral, ets, naive, seasonal_naive).
    covariates: other series observed up to now (e.g. related sensors).
    future_covariates: series whose future values are already known (production plan, planned
    setpoints, shift schedule); they must extend past the forecast start. Needs a model with
    covariates=true (chronos2, tirex2, timestral).
    resample_every: average into buckets first (seconds for datetime data, else index units).
    Returns quantiles at a few horizons, and when the forecast crosses the series' limits."""
    return _run(core.forecast, ref=series, horizon=horizon, model=model, quantiles=quantiles,
                context_start=context_start, context_end=context_end,
                season_length=season_length, resample_every=resample_every,
                covariates=covariates, future_covariates=future_covariates)


@mcp.tool()
def backtest_compare(series: str, horizon: int, models: list[str] | None = None, n_windows: int = 3,
                     start: str | None = None, end: str | None = None,
                     season_length: int | None = None, resample_every: float | None = None,
                     covariates: list[str] | None = None, future_covariates: list[str] | None = None) -> dict:
    """Compare forecasting models on this series with a rolling-origin backtest (MAE, MASE, pinball loss,
    interval coverage). Use before trusting a forecast on a new signal. With covariates, shows whether
    models that use them (e.g. a production plan) beat those that don't."""
    return _run(core.backtest_compare, ref=series, horizon=horizon, models=models, n_windows=n_windows,
                start=start, end=end, season_length=season_length, resample_every=resample_every,
                covariates=covariates, future_covariates=future_covariates)


@mcp.tool()
def detect_anomalies(series: list[str], method: str = "zscore",
                     reference_start: str | None = None, reference_end: str | None = None,
                     reference_series: list[str] | None = None,
                     start: str | None = None, end: str | None = None,
                     threshold: float | None = None, min_run: int = 3, model: str = "auto",
                     resample_every: float | None = None) -> dict:
    """Find anomalous periods in a test window relative to a normal reference window
    (default: reference = first 25% of the data, test = the rest). reference_series: the same signals in
    a separate known-good run (e.g. ["normal/x", "normal/y"] for series ["plant/x", "plant/y"]);
    then the whole of `series` (or start..end) is tested against that run.
    method: 'zscore' (per series, SPC-like), 'hotelling_t2' (multivariate, catches broken correlations),
    'isolation_forest' (multivariate, nonlinear), 'forecast_band' (one series; points outside a
    foundation-model 1-99% forecast band). Returns events with peak scores and top contributing series."""
    return _run(core.detect_anomalies, refs=series, method=method, reference_start=reference_start,
                reference_end=reference_end, reference_series=reference_series, start=start, end=end, threshold=threshold,
                min_run=min_run, model=model, resample_every=resample_every)


@mcp.tool()
def detect_change_points(series: str, start: str | None = None, end: str | None = None,
                         kind: str = "mean", penalty_scale: float = 3.0, min_effect_sigma: float = 6.0) -> dict:
    """Find times where a series changes regime. kind: 'mean' (level shift), 'mean_var' (level or noise),
    'slope' (trend change, e.g. slow drift or wear). Higher penalty_scale = fewer change points;
    min_effect_sigma drops shifts smaller than that many noise sigmas. A ramp shows up as a run of
    close change points: use kind='slope' to get its start and end."""
    return _run(core.detect_change_points, ref=series, start=start, end=end, kind=kind,
                penalty_scale=penalty_scale, min_effect_sigma=min_effect_sigma)


@mcp.tool()
def compare_windows(series: list[str], a_start: str, a_end: str, b_start: str, b_end: str) -> dict:
    """Compare series between window A (e.g. normal) and window B (e.g. incident): means, deltas,
    effect sizes, deviation from the metadata normal value. Sorted by strength of change."""
    return _run(core.compare_windows, refs=series, a_start=a_start, a_end=a_end, b_start=b_start, b_end=b_end)


@mcp.tool()
def lagged_correlation(x: str, y: str, max_lag: int = 50, start: str | None = None, end: str | None = None,
                       difference: bool = True) -> dict:
    """Cross-correlation between two series over +/- max_lag samples: which one leads, by how much."""
    return _run(core.lagged_correlation, x=x, y=y, max_lag=max_lag, start=start, end=end, difference=difference)


@mcp.tool()
def relation_check(target: str, inputs: list[str], reference_start: str | None = None,
                   reference_end: str | None = None, start: str | None = None, end: str | None = None,
                   model: str = "linear", lag: int = 0) -> dict:
    """Learn how `target` normally depends on `inputs` (on a normal reference window), then check whether
    that relation still holds in the test window. model: 'linear' or 'gp' (Gaussian process with
    uncertainty). A broken relation points at a faulty sensor, actuator or a hidden cause even when each
    signal looks normal on its own (e.g. pump speed falls while the measured flow stays on target)."""
    return _run(core.relation_check, target=target, inputs=inputs, reference_start=reference_start,
                reference_end=reference_end, start=start, end=end, model=model, lag=lag)


@mcp.tool()
def find_similar(series: list[str], query_start: str, query_end: str, search_start: str | None = None,
                 search_end: str | None = None, top_k: int = 5, method: str = "features",
                 model: str | None = None) -> dict:
    """Find the periods that look most like a query window (e.g. an operator's example of a problem).
    method: 'features' (level, spread, trend, roughness; default), 'shape' (pattern only, ignores
    level/scale), 'embedding' (foundation-model embeddings, needs a model with embeddings=true).
    Returns non-overlapping matches with distances; compare with median_distance."""
    return _run(core.find_similar, series=series, query_start=query_start, query_end=query_end,
                search_start=search_start, search_end=search_end, top_k=top_k, method=method, model=model)


@mcp.tool()
def classify_window(series: list[str], examples: list[dict], start: str | None = None, end: str | None = None,
                    windows: list[dict] | None = None, method: str = "features", k: int = 3,
                    model: str | None = None) -> dict:
    """Label periods from a few operator examples, without training data.
    examples: [{"label": "normal", "start": ..., "end": ...}, {"label": "clogging", ...}] (2+ labels;
    several examples per label help). Classify given `windows` [{"start", "end"}], or scan
    [start, end] and get labelled segments. Periods unlike every example are labelled 'unknown'.
    method: 'features' (default), 'shape' or 'embedding'."""
    return _run(core.classify_window, series=series, examples=examples, start=start, end=end,
                windows=windows, method=method, k=k, model=model)


@mcp.tool()
def get_result(result_id: str) -> dict:
    """Provenance of a stored result (tool, inputs, model, time). Payload arrays are not returned."""
    return _run(lambda: {k: v for k, v in load_result(result_id).items() if k != "payload"})


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--http", action="store_true", help="serve streamable HTTP instead of stdio")
    ap.add_argument("--host", default=os.environ.get("MAT_HOST", "127.0.0.1"))
    ap.add_argument("--port", type=int, default=int(os.environ.get("MAT_PORT", "8000")))
    args = ap.parse_args()
    if args.http:
        mcp.run(transport="streamable-http", host=args.host, port=args.port)
    else:
        mcp.run()


if __name__ == "__main__":
    main()
