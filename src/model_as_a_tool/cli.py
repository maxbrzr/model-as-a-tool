"""CLI adapter: the same tools from a shell, for harnesses that prefer bash + skills (e.g. pi).

Every command prints compact JSON, identical to the MCP tool output.

    mat datasets
    mat describe syrup/SC_B
    mat anomalies syrup/SC_B syrup/FT_B --method hotelling_t2 --reference-end 0.9
    mat relation syrup/FT_B syrup/SC_B --reference-end 0.9
"""

from __future__ import annotations

import json
from typing import Optional

import typer

from . import core
from .backends import list_backends
from .core.results import compact
from .usage import usage

app = typer.Typer(add_completion=False, no_args_is_help=True, help=__doc__)
Opt = Optional


def _print(fn, **kw):
    try:
        out = compact(fn(**kw))
    except Exception as exc:  # noqa: BLE001
        out = {"error": f"{type(exc).__name__}: {exc}"}
    typer.echo(json.dumps(out, indent=1))


@app.command()
def datasets():
    """List datasets."""
    _print(lambda: {"datasets": core.list_datasets()})


@app.command()
def register(source: str, name: str, time_column: Opt[str] = None, description: Opt[str] = None,
             overwrite: bool = False):
    """Import a CSV/Parquet file (allowed folder or URL) as a dataset."""
    _print(core.register_dataset, source=source, name=name, time_column=time_column,
           description=description, overwrite=overwrite)


@app.command()
def models():
    """List forecasting models."""
    _print(lambda: {"models": list_backends()})


@app.command()
def describe(series: str, start: Opt[str] = None, end: Opt[str] = None):
    """Summary statistics of one series."""
    _print(core.describe_series, ref=series, start=start, end=end)


@app.command()
def view(series: str, start: Opt[str] = None, end: Opt[str] = None, max_points: int = 60):
    """Bucket-averaged values of one series."""
    _print(core.view_series, ref=series, start=start, end=end, max_points=max_points)


@app.command()
def plot(series: list[str], start: Opt[str] = None, end: Opt[str] = None, title: Opt[str] = None,
         overlay: Opt[str] = None):
    """Plot series to a PNG; prints the file path."""
    _print(lambda: {"path": core.plot_series(series, start, end, title, overlay)})


@app.command()
def quality(series: str, start: Opt[str] = None, end: Opt[str] = None):
    """Data-quality check."""
    _print(core.check_quality, ref=series, start=start, end=end)


@app.command()
def forecast(series: str, horizon: int, model: str = "auto", quantile: Opt[list[float]] = None,
             context_start: Opt[str] = None, context_end: Opt[str] = None,
             season_length: Opt[int] = None, resample_every: Opt[float] = None,
             covariate: Opt[list[str]] = None, future_covariate: Opt[list[str]] = None):
    """Probabilistic forecast (optionally with covariates)."""
    _print(core.forecast, ref=series, horizon=horizon, model=model, quantiles=quantile,
           context_start=context_start, context_end=context_end,
           season_length=season_length, resample_every=resample_every,
           covariates=covariate, future_covariates=future_covariate)


@app.command()
def backtest(series: str, horizon: int, model: Opt[list[str]] = None, n_windows: int = 3,
             season_length: Opt[int] = None, resample_every: Opt[float] = None,
             covariate: Opt[list[str]] = None, future_covariate: Opt[list[str]] = None):
    """Rolling-origin model comparison."""
    _print(core.backtest_compare, ref=series, horizon=horizon, models=model, n_windows=n_windows,
           season_length=season_length, resample_every=resample_every,
           covariates=covariate, future_covariates=future_covariate)


@app.command()
def anomalies(series: list[str], method: str = "zscore", reference_start: Opt[str] = None,
              reference_end: Opt[str] = None, start: Opt[str] = None, end: Opt[str] = None,
              threshold: Opt[float] = None, min_run: int = 3, model: str = "auto",
              resample_every: Opt[float] = None, reference_series: Opt[list[str]] = None,
              feature: str = "value", window: int = 20):
    """Anomalous periods vs a reference window (or a separate reference run)."""
    _print(core.detect_anomalies, refs=series, method=method, reference_start=reference_start,
           reference_end=reference_end, reference_series=reference_series, start=start, end=end, threshold=threshold, min_run=min_run,
           model=model, resample_every=resample_every, feature=feature, window=window)


@app.command()
def changepoints(series: str, start: Opt[str] = None, end: Opt[str] = None, kind: str = "mean",
                 penalty_scale: float = 3.0, min_effect_sigma: float = 6.0):
    """Regime changes (level, variance, slope)."""
    _print(core.detect_change_points, ref=series, start=start, end=end, kind=kind, penalty_scale=penalty_scale,
           min_effect_sigma=min_effect_sigma)


@app.command()
def compare(series: list[str], a_start: str = typer.Option(...), a_end: str = typer.Option(...),
            b_start: str = typer.Option(...), b_end: str = typer.Option(...)):
    """Window A vs window B statistics."""
    _print(core.compare_windows, refs=series, a_start=a_start, a_end=a_end, b_start=b_start, b_end=b_end)


@app.command()
def signature(series: list[str], start: Opt[str] = None, end: Opt[str] = None,
              reference_start: Opt[str] = None, reference_end: Opt[str] = None,
              reference_series: Opt[list[str]] = typer.Option(None), top: int = 10):
    """How each signal changed vs a reference: step, drift, variance, oscillation, stick-slip."""
    _print(core.characterize_change, refs=series, start=start, end=end, reference_start=reference_start,
           reference_end=reference_end, reference_series=reference_series, top=top)


@app.command()
def rul(unit: str, fleet: list[str], signals: Opt[list[str]] = typer.Option(None), smooth: int = 10,
        cap: Opt[int] = None, window: int = 30):
    """Remaining useful life from run-to-failure fleet datasets."""
    _print(core.estimate_rul, unit=unit, fleet=fleet, signals=signals, smooth=smooth, cap=cap, window=window)


@app.command()
def fill(series: str, method: str = "auto", using: Opt[list[str]] = typer.Option(None), start: Opt[str] = None,
         end: Opt[str] = None, save_as: Opt[str] = None):
    """Fill missing values and time gaps (kalman, regression from other signals, linear)."""
    _print(core.fill_gaps, ref=series, method=method, using=using, start=start, end=end, save_as=save_as)


@app.command()
def softsensor(target: str, inputs: list[str], start: Opt[str] = None, end: Opt[str] = None, method: str = "auto",
               window: int = 1, lag: int = 0, save_as: Opt[str] = None):
    """Estimate a rarely measured value (lab) from signals measured all the time."""
    _print(core.estimate_quality, target=target, inputs=inputs, start=start, end=end, method=method,
           window=window, lag=lag, save_as=save_as)


@app.command()
def setpoint(objective: str, setpoints: list[str], goal: str = "maximize",
             bounds: Opt[str] = typer.Option(None, help='JSON {"temp": [50, 90]}'),
             constraints: Opt[str] = typer.Option(None, help='JSON [{"series": "impurity", "max": 0.5}]'),
             n_suggestions: int = 1):
    """Suggest the next trial's setpoints (Bayesian optimisation)."""
    _print(core.suggest_next_setpoint, objective=objective, setpoints=setpoints, goal=goal,
           bounds=json.loads(bounds) if bounds else None,
           constraints=json.loads(constraints) if constraints else None, n_suggestions=n_suggestions)


@app.command()
def lagcorr(x: str, y: str, max_lag: int = 50, start: Opt[str] = None, end: Opt[str] = None,
            no_difference: bool = False):
    """Lagged cross-correlation."""
    _print(core.lagged_correlation, x=x, y=y, max_lag=max_lag, start=start, end=end,
           difference=not no_difference)


@app.command()
def relation(target: str, inputs: list[str], reference_start: Opt[str] = None, reference_end: Opt[str] = None,
             start: Opt[str] = None, end: Opt[str] = None, model: str = "linear", lag: int = 0):
    """Does target ~ inputs still hold? (linear or gp)"""
    _print(core.relation_check, target=target, inputs=inputs, reference_start=reference_start,
           reference_end=reference_end, start=start, end=end, model=model, lag=lag)


@app.command()
def similar(series: list[str], query_start: str = typer.Option(...), query_end: str = typer.Option(...),
            top_k: int = 5, method: str = "features"):
    """Periods that look like the query window."""
    _print(core.find_similar, series=series, query_start=query_start, query_end=query_end, top_k=top_k,
           method=method)


@app.command()
def classify(series: list[str], examples: str = typer.Option(..., help='JSON list of {"label","start","end"}'),
             start: Opt[str] = None, end: Opt[str] = None, method: str = "features"):
    """Label periods from a few labelled examples."""
    _print(core.classify_window, series=series, examples=json.loads(examples), start=start, end=end,
           method=method)


def _remote(url: str, tool: str | None, args: dict, about: str | None = None):
    """Call a tool on a running MCP server (streamable HTTP); tool=None lists the tools."""
    import anyio
    from mcp import ClientSession
    from mcp.client.streamable_http import streamable_http_client

    async def run():
        async with streamable_http_client(url) as streams, ClientSession(streams[0], streams[1]) as s:
            await s.initialize()
            if tool is None:
                tools = (await s.list_tools()).tools
                if about:
                    hit = [t for t in tools if t.name == about]
                    if not hit:
                        raise ValueError(f"no tool {about!r}; tools: {', '.join(t.name for t in tools)}")
                    return {"usage": usage(about, hit[0].input_schema), "description": hit[0].description}
                return {"tools": [usage(t.name, t.input_schema) for t in tools],
                        "details": "mat remote-tools <tool>"}
            res = await s.call_tool(tool, args)
            out = []
            for c in res.content:
                if getattr(c, "type", None) == "text":
                    try:
                        out.append(json.loads(c.text))
                    except json.JSONDecodeError:
                        out.append(c.text)
                elif getattr(c, "type", None) == "image":
                    import base64
                    import tempfile

                    ext = c.mime_type.split("/")[-1]
                    with tempfile.NamedTemporaryFile("wb", suffix=f".{ext}", delete=False) as f:
                        f.write(base64.b64decode(c.data))
                    out.append({"image_path": f.name, "mime_type": c.mime_type})
            return out[0] if len(out) == 1 else out

    try:
        return anyio.run(run)
    except BaseExceptionGroup as group:  # anyio wraps the real error; show that one
        exc: BaseException = group
        while isinstance(exc, BaseExceptionGroup):
            exc = exc.exceptions[0]
        if "connect" in f"{type(exc).__name__} {exc}".lower():
            raise RuntimeError(f"tool server at {url} is not reachable ({exc}). It may be restarting after a "
                               "crash: wait a few seconds and retry with a smaller window") from group
        raise exc from group


DEFAULT_URL = "http://localhost:8000/mcp"


@app.command("remote-tools")
def remote_tools(tool: Opt[str] = typer.Argument(None, help="show one tool in full"),
                 url: str = typer.Option(DEFAULT_URL, envvar="MAT_URL")):
    """List the tools of a running MCP tool server with their arguments, or describe one tool."""
    _print(lambda: _remote(url, None, {}, about=tool))


@app.command("call")
def call(tool: str, args: str = typer.Argument("{}", help="JSON object of tool arguments"),
         url: str = typer.Option(DEFAULT_URL, envvar="MAT_URL")):
    """Call a tool on a running MCP tool server, e.g.  mat call describe_series '{"series": "d/x"}'.

    This lets harnesses without MCP (pi) share one tool server over bash.
    """
    _print(lambda: _remote(url, tool, json.loads(args)))


if __name__ == "__main__":
    app()
