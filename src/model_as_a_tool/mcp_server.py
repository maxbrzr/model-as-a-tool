"""MCP adapter: exposes the core tools to any MCP-capable harness.

Run over stdio (default, for harnesses that spawn the server) or streamable
HTTP (for Docker / shared deployments):

    mat-mcp                      # stdio
    mat-mcp --http --port 8000   # http://host:8000/mcp
"""

from __future__ import annotations

import argparse
import difflib
import json
import os
from typing import Annotated, Any, Callable

from mcp.server.mcpserver import Image, MCPServer
from mcp.server.mcpserver.exceptions import ToolError
from pydantic import BeforeValidator, ValidationError

from . import __version__, core
from .backends import list_backends
from .core.results import compact, load_result
from .usage import usage

MAX_CHARS = int(os.environ.get("MAT_MAX_CHARS", "8000"))

INSTRUCTIONS = """\
Time-series model tools for manufacturing data. The data stays on the server:
refer to series as "dataset/column" (see list_datasets), never paste values.
Times are ISO timestamps or plain numbers (e.g. hours), matching the dataset.
Prefer these tools over computing statistics yourself: they return calibrated
uncertainty, reference-window comparisons and model provenance. Results with a
result_id are stored and can be plotted (plot_series result_overlay=...).
Typical flow: list_datasets -> describe_series / check_quality ->
detect_anomalies / detect_change_points / compare_windows -> characterize_change
(how each signal moved) / relation_check /
lagged_correlation to locate the cause -> forecast for what happens next.
Holes in a signal: fill_gaps. A value measured only rarely (lab): estimate_quality.
Next trial to run when trials are expensive: suggest_next_setpoint.
"""

# Agents pass 8.0 as often as "8.0", and "ds/x" as often as ["ds/x"]. Accept both.
Time = str | float
StrList = Annotated[list[str], BeforeValidator(lambda v: [v] if isinstance(v, str) else v)]
OneStr = Annotated[str, BeforeValidator(lambda v: v[0] if isinstance(v, list) and len(v) == 1 else v)]


class Server(MCPServer):
    """MCPServer that rejects unknown arguments (the SDK drops them silently, so a misspelt window
    would return a result for the wrong window) and answers bad calls with the tool's usage."""

    async def call_tool(self, name, arguments, context=None):
        tool = self._tool_manager.get_tool(name)
        if tool is None:
            close = difflib.get_close_matches(name, [t.name for t in self._tool_manager.list_tools()], 1)
            raise ToolError(f"Unknown tool {name!r}." + (f" Did you mean {close[0]!r}?" if close else ""))
        arguments = arguments or {}
        known = tool.parameters.get("properties", {})
        problems = []
        for arg in arguments:
            if arg not in known:
                # shorter names often sit inside the guess: window_a_start -> a_start
                close = ([k for k in known if sorted(k.split("_")) == sorted(arg.split("_"))]  # start_a -> a_start
                         or [k for k in known if arg.endswith("_" + k)]
                         or difflib.get_close_matches(arg, known, 1, cutoff=0.8))
                problems.append(f"unknown argument {arg!r}" + (f" (did you mean {close[0]!r}?)" if close else ""))
        problems += [f"missing argument {r!r}" for r in tool.parameters.get("required", []) if r not in arguments]
        if not problems:
            try:
                return await super().call_tool(name, arguments, context)
            except ToolError as exc:
                if not isinstance(exc.__cause__, ValidationError):
                    raise
                problems = list(dict.fromkeys(
                    f"argument {e['loc'][0]!r}: {e['msg']}" for e in exc.__cause__.errors() if e["loc"]))
        raise ToolError(f"{name} was not run: {'; '.join(problems)}. Usage: {usage(name, tool.parameters)}")


mcp = Server("model-as-a-tool", instructions=INSTRUCTIONS, version=__version__)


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


def _run_each(fn: Callable[..., Any], series: str | list[str], **kwargs) -> dict[str, Any]:
    """Single-series tools also accept a list and return one result per series."""
    if isinstance(series, list) and len(series) != 1:
        if not series:
            return {"error": "ValueError: series is empty"}
        return _run(lambda: {"results": {r: _run(fn, ref=r, **kwargs) for r in series}})
    return _run(fn, ref=series if isinstance(series, str) else series[0], **kwargs)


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
def describe_series(series: str | list[str], start: Time | None = None, end: Time | None = None) -> dict:
    """Summary statistics of one series: sampling, missing values, quantiles, trend,
    first-third vs last-third mean, and metadata (unit, normal value, limits)."""
    return _run_each(core.describe_series, series, start=start, end=end)


@mcp.tool()
def view_series(series: str | list[str], start: Time | None = None, end: Time | None = None,
                max_points: int = 60) -> dict:
    """Values of one series in a window, bucket-averaged (with min/max) to at most max_points (<=200) rows.
    Use for a quick look; use the analysis tools for conclusions."""
    return _run_each(core.view_series, series, start=start, end=end, max_points=max_points)


@mcp.tool()
def plot_series(series: StrList, start: Time | None = None, end: Time | None = None,
                title: str | None = None, result_overlay: str | None = None) -> Image | dict:
    """Plot one or more series (stacked) as a PNG. result_overlay: a forecast result_id to draw its band."""
    try:
        path = core.plot_series(series, start, end, title, result_overlay)
    except Exception as exc:  # noqa: BLE001
        return {"error": f"{type(exc).__name__}: {exc}"}
    return Image(path=path)


@mcp.tool()
def check_quality(series: str | list[str], start: Time | None = None, end: Time | None = None,
                  reference_end: Time | None = None) -> dict:
    """Data-quality check: missing values, time gaps, flatlines (stuck sensor), spikes, out-of-range values.
    With reference_end (end of a stretch known to be good), also slow drift (CUSUM control chart: a sensor
    losing calibration, with estimated onset). Run this before trusting a signal: a sensor fault can look like
    a process fault."""
    return _run_each(core.check_quality, series, start=start, end=end, reference_end=reference_end)


@mcp.tool()
def forecast(series: OneStr, horizon: int, model: str = "auto", quantiles: list[float] | None = None,
             context_start: Time | None = None, context_end: Time | None = None,
             season_length: int | None = None, resample_every: float | None = None,
             covariates: StrList | None = None, future_covariates: StrList | None = None) -> dict:
    """Probabilistic forecast of one series for `horizon` steps after context_end (default: last reading).
    model: 'auto' (best available foundation model, else ETS) or a name from list_models
    (chronos2, tirex2, toto2, timesfm25, timestral, ets, naive, seasonal_naive).
    covariates: other series observed up to now (e.g. related sensors).
    future_covariates: series whose future values are already known (production plan, planned
    setpoints, shift schedule); they must extend past the forecast start. Needs a model with
    covariates=true (chronos2, tirex2, timestral).
    resample_every: average into buckets first (seconds for datetime data, else index units).
    Returns quantiles at a few horizons, totals over the whole horizon (over_horizon.sum_of_medians, e.g.
    for "how much tomorrow"), and when the forecast crosses the series' limits."""
    return _run(core.forecast, ref=series, horizon=horizon, model=model, quantiles=quantiles,
                context_start=context_start, context_end=context_end,
                season_length=season_length, resample_every=resample_every,
                covariates=covariates, future_covariates=future_covariates)


@mcp.tool()
def backtest_compare(series: OneStr, horizon: int, models: StrList | None = None, n_windows: int = 3,
                     start: Time | None = None, end: Time | None = None,
                     season_length: int | None = None, resample_every: float | None = None,
                     covariates: StrList | None = None, future_covariates: StrList | None = None) -> dict:
    """Compare forecasting models on this series with a rolling-origin backtest (MAE, MASE, pinball loss,
    interval coverage). Use before trusting a forecast on a new signal. With covariates, shows whether
    models that use them (e.g. a production plan) beat those that don't."""
    return _run(core.backtest_compare, ref=series, horizon=horizon, models=models, n_windows=n_windows,
                start=start, end=end, season_length=season_length, resample_every=resample_every,
                covariates=covariates, future_covariates=future_covariates)


@mcp.tool()
def detect_anomalies(series: StrList, method: str = "zscore",
                     reference_start: Time | None = None, reference_end: Time | None = None,
                     reference_series: StrList | None = None,
                     start: Time | None = None, end: Time | None = None,
                     threshold: float | None = None, min_run: int = 3, model: str = "auto",
                     resample_every: float | None = None, feature: str = "value", window: int = 20) -> dict:
    """Find anomalous periods in a test window relative to a normal reference window
    (default: reference = first 25% of the data, test = the rest). reference_series: the same signals in
    a separate known-good run (e.g. ["normal/x", "normal/y"] for series ["plant/x", "plant/y"]);
    then the whole of `series` (or start..end) is tested against that run.
    method: 'zscore' (per series, SPC-like), 'hotelling_t2' (multivariate, catches broken correlations),
    'isolation_forest' (multivariate, nonlinear), 'cusum' / 'ewma' (control charts: slow drift that no single
    value shows, e.g. a sensor losing calibration; cusum also returns drift_onsets), 'matrix_profile' (unusual
    shapes vs the reference windows of `window` samples; ignores level shifts), 'autoencoder' (neural network
    rebuilding normal windows of all signals), 'reconstruction' (a foundation model, model='moment' or
    'tspulse', rebuilds each point from its surroundings), 'forecast_band' (one series; points outside a
    foundation-model 1-99% forecast band from the signal's own past: catches sudden jumps, but follows a
    lasting anomaly and ignores the reference; for start and end of an anomaly prefer zscore). feature: 'value' (default) or 'rolling_std' (spread over `window`
    samples: finds periods where a signal gets noisier, e.g. vibration). Tip: test only the signals that
    matter (a slowly drifting signal such as a temperature will otherwise flag everything).
    Returns events with peak scores and top contributing series."""
    return _run(core.detect_anomalies, refs=series, method=method, reference_start=reference_start,
                reference_end=reference_end, reference_series=reference_series, start=start, end=end, threshold=threshold,
                min_run=min_run, model=model, resample_every=resample_every, feature=feature, window=window)


@mcp.tool()
def detect_change_points(series: str | list[str], start: Time | None = None, end: Time | None = None,
                         kind: str = "mean", penalty_scale: float = 3.0, min_effect_sigma: float = 6.0) -> dict:
    """Find times where a series changes regime. kind: 'mean' (level shift), 'mean_var' (level or noise),
    'slope' (trend change, e.g. slow drift or wear). Higher penalty_scale = fewer change points;
    min_effect_sigma drops shifts smaller than that many noise sigmas. A ramp shows up as a run of
    close change points: use kind='slope' to get its start and end."""
    return _run_each(core.detect_change_points, series, start=start, end=end, kind=kind,
                penalty_scale=penalty_scale, min_effect_sigma=min_effect_sigma)


@mcp.tool()
def compare_windows(series: StrList, a_start: Time, a_end: Time, b_start: Time, b_end: Time) -> dict:
    """Compare series between window A (e.g. normal) and window B (e.g. incident): means, deltas,
    effect sizes, deviation from the metadata normal value. Sorted by strength of change."""
    return _run(core.compare_windows, refs=series, a_start=a_start, a_end=a_end, b_start=b_start, b_end=b_end)


@mcp.tool()
def characterize_change(series: StrList, start: Time | None = None, end: Time | None = None,
                        reference_start: Time | None = None, reference_end: Time | None = None,
                        reference_series: StrList | None = None, top: int = 10) -> dict:
    """How did each signal change in [start, end] vs a normal reference (a window of the same series, or
    a separate normal run via reference_series, same signals in the same order)? Per signal: pattern
    (step, drift, variance_increase, oscillation with period, stick_slip, unchanged) and its numbers.
    Faults that move the same signals often differ in HOW they move them (step vs random variation vs
    a sticking valve), so use this to tell similar root causes apart. Start at the anomaly onset."""
    return _run(core.characterize_change, refs=series, start=start, end=end, reference_start=reference_start,
                reference_end=reference_end, reference_series=reference_series, top=top)


@mcp.tool()
def estimate_rul(unit: str, fleet: StrList, signals: StrList | None = None, smooth: int = 10,
                 cap: int | None = None, window: int = 30, extra: StrList | None = None, model: str = "trend") -> dict:
    """Remaining useful life of `unit` (dataset name, one row per cycle) from `fleet`: datasets of similar
    units that ran until failure. Uses the signals that change with age (or `signals`). Returns a
    regression estimate (capped while the unit still looks healthy), a trajectory-similarity estimate
    with the range over fleet units, a health index (0 new, 1 failed) and recommended_rul (= the regression
    estimate, the more accurate one). extra: more estimates for context, not more accurate on C-MAPSS:
    'gp' (Gaussian process with an interval), 'weibull' (fleet lives only), 'wear_curve' (extrapolate the health
    index to failure; model: 'trend' or a forecasting model)."""
    return _run(core.estimate_rul, unit=unit, fleet=fleet, signals=signals, smooth=smooth, cap=cap, window=window,
                extra=extra, model=model)


@mcp.tool()
def fill_gaps(series: OneStr, method: str = "auto", using: StrList | None = None, start: Time | None = None,
              end: Time | None = None, save_as: str | None = None) -> dict:
    """Fill missing values and time gaps of one signal, when another tool or a report needs it complete.
    method: 'kalman' (default without `using`: smooth line with an uncertainty that grows inside long gaps),
    'regression' (default with `using`: from other signals that move with this one, e.g. the pump speed for
    a flow; follows changes inside the gap), 'gp' (Gaussian process on the values around each gap),
    'moment' / 'tspulse' (foundation model rebuilds the gap; gaps up to 256 points), 'linear'. Checks itself by hiding known stretches as long as the
    real gaps (check_on_known_values, next to plain linear interpolation). Saves the complete signal as a
    dataset (default "<dataset>_filled", same column name, plus "<column>_estimated" = 1 where filled):
    pass that reference to other tools. Run check_quality first: a frozen sensor is not a gap."""
    return _run(core.fill_gaps, ref=series, method=method, using=using, start=start, end=end, save_as=save_as)


@mcp.tool()
def estimate_quality(target: str, inputs: StrList, start: Time | None = None, end: Time | None = None,
                     method: str = "auto", window: int = 1, lag: int = 0, save_as: str | None = None) -> dict:
    """Soft sensor: estimate a value that is only measured rarely (a lab value, a quality check) at every
    time step from signals measured all the time. target: the rare series (empty between samples);
    inputs: the process signals that should explain it. method: 'auto' (lowest cross-validated error of
    'ridge', 'pls', 'gp', 'gbm', and 'tabpfn' when its worker runs) or one of them. window: average the inputs over that many samples before each lab value;
    lag: the lab value reacts that many samples after the inputs. Returns the estimate now with a 90 %
    interval, the error on unseen lab values next to "hold the last lab value", input importance, periods
    outside the target's limits, and saves the estimate as a dataset (default "<dataset>_soft",
    column "<target>_estimate") for forecast, detect_anomalies or plot_series. end: use only lab values
    known by then."""
    return _run(core.estimate_quality, target=target, inputs=inputs, start=start, end=end, method=method,
                window=window, lag=lag, save_as=save_as)


@mcp.tool()
def suggest_next_setpoint(objective: str, setpoints: StrList, goal: str = "maximize",
                          bounds: dict[str, list[float]] | None = None, constraints: list[dict] | None = None,
                          n_suggestions: int = 1, surrogate: str = "gp") -> dict:
    """Optimisation when each trial is expensive: the most promising next setpoints from the trials so far
    (Bayesian optimisation with a Gaussian process). objective: "dataset/column" of a table with one row per
    trial; setpoints: its setting columns ("temp" or "dataset/temp"). goal: 'maximize' or 'minimize'.
    bounds: {"temp": [low, high]} (default: series limits, else the tried range +10 %). constraints:
    [{"series": "impurity", "max": 0.5}] (or "min"), each modelled from the trials too.
    Returns the best trial, suggestions (predicted result, 90 % interval, explore or exploit, probability
    that the constraints hold), where the model expects the best result, and which setpoints matter.
    surrogate: 'gp' (default) or 'tabpfn' (TabPFN v2 worker)."""
    return _run(core.suggest_next_setpoint, objective=objective, setpoints=setpoints, goal=goal, bounds=bounds,
                constraints=constraints, n_suggestions=n_suggestions, surrogate=surrogate)


@mcp.tool()
def lagged_correlation(x: str, y: str, max_lag: int = 50, start: Time | None = None, end: Time | None = None,
                       difference: bool = True, granger: bool = False) -> dict:
    """Cross-correlation between two series over +/- max_lag samples: which one leads, by how much.
    granger=True adds a Granger causality test in both directions (does one's past help predict the other?)."""
    return _run(core.lagged_correlation, x=x, y=y, max_lag=max_lag, start=start, end=end, difference=difference,
                granger=granger)


@mcp.tool()
def relation_check(target: str, inputs: StrList, reference_start: Time | None = None,
                   reference_end: Time | None = None, start: Time | None = None, end: Time | None = None,
                   model: str = "linear", lag: int = 0) -> dict:
    """Learn how `target` normally depends on `inputs` (on a normal reference window), then check whether
    that relation still holds in the test window. model: 'linear', 'gp' (Gaussian process with
    uncertainty), or 'chronos2' / 'tirex2' (foundation model predicts the target from the inputs alone over the
    test window; catches nonlinear and delayed relations; test window up to ~5000 points). A broken relation points at a faulty sensor, actuator or a hidden cause even when each
    signal looks normal on its own (e.g. pump speed falls while the measured flow stays on target)."""
    return _run(core.relation_check, target=target, inputs=inputs, reference_start=reference_start,
                reference_end=reference_end, start=start, end=end, model=model, lag=lag)


@mcp.tool()
def find_similar(series: StrList, query_start: Time, query_end: Time, search_start: Time | None = None,
                 search_end: Time | None = None, top_k: int = 5, method: str = "features",
                 model: str | None = None) -> dict:
    """Find the periods that look most like a query window (e.g. an operator's example of a problem).
    method: 'features' (level, spread, trend, roughness; default), 'shape' (pattern only, ignores
    level/scale), 'dtw' (shape that may be stretched or shifted in time), 'fft' (features plus frequency
    bands), 'minirocket' (convolution features), 'embedding' (foundation-model embeddings, model= a worker
    with embeddings=true: chronos2, moment, tspulse).
    Returns non-overlapping matches with distances; compare with median_distance.
    To decide which of several labelled conditions a window shows, use classify_window instead."""
    return _run(core.find_similar, series=series, query_start=query_start, query_end=query_end,
                search_start=search_start, search_end=search_end, top_k=top_k, method=method, model=model)


@mcp.tool()
def classify_window(series: StrList, examples: list[dict], start: Time | None = None, end: Time | None = None,
                    windows: list[dict] | None = None, method: str = "features", k: int = 3,
                    model: str | None = None) -> dict:
    """Label periods from a few operator examples, without training data. Use this whenever labelled
    examples of the conditions exist and the question is which condition a window or recording shows.
    examples: [{"label": "normal", "start": ..., "end": ...}, {"label": "clogging", ...}] (2+ labels;
    several examples per label help; an example may add "dataset": "<name>" to take its window from
    another dataset with the same series names, e.g. a log of past faults). Classify given `windows` [{"start", "end"}], or scan
    [start, end] and get labelled segments. Periods unlike every example are labelled 'unknown'.
    method: 'features' (default), 'shape', 'fft' (features plus frequency bands; vibration),
    'minirocket' (convolution features with a trained ridge classifier), 'tabpfn' (fft features classified by
    TabPFN v2, needs its worker) or 'embedding' (model='chronos2', 'moment' or 'tspulse' when that worker runs)."""
    return _run(core.classify_window, series=series, examples=examples, start=start, end=end,
                windows=windows, method=method, k=k, model=model)


@mcp.tool()
def get_result(result_id: str) -> dict:
    """Provenance of a stored result (tool, inputs, model, time). Payload arrays are not returned."""
    return _run(lambda: {k: v for k, v in load_result(result_id).items() if k != "payload"})


for _tool in mcp._tool_manager.list_tools():
    _tool.parameters["additionalProperties"] = False  # tell schema-aware clients too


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
