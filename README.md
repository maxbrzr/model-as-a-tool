# model-as-a-tool

Agent-friendly time-series model tools for manufacturing data, part of euroFMX
WP4 (T4.2 GenAI tools for industrial agentic systems, T4.3 reasoning tools).

An operator asks an LLM agent a question ("Bottles from filler 2 fail the
concentration check. Why?"). The agent doesn't do the math itself. It calls
tools that run foundation models (Chronos-2, ...) and classical models
(ETS, Gaussian processes, Hotelling T², isolation forest, PELT, ...) on data
that stays server-side, then explains the result.

```
           opencode / Claude Code / Inspect AI        pi (no MCP by design)
                      │  MCP (HTTP or stdio)              │  bash: `mat call <tool> '<json>'`
                      ▼                                   ▼
             ┌────────────────── tool server (mat-mcp) ──────────────────┐
             │  thin adapters: mcp_server.py · cli.py                     │
             │  core/: data · quality · explore · forecast · anomaly ·    │
             │         relations · results (ids + provenance)             │
             │  backends/: chronos2 · ets · naive · seasonal_naive · ...  │
             └───────────────────────────┬────────────────────────────────┘
                                         ▼
                         /data (CSV/Parquet + .meta.json)   /results
```

**Design rules**

- **References, not arrays.** The agent passes `dataset/column` and time
  windows. Outputs are compact JSON (rounded, lists capped, ≤ 8000 chars by
  default). Heavy results stay on the server under a `result_id`.
- **Every detector compares against a normal reference window.** By default
  that's the first 25 % of the data; the operator's examples become explicit
  windows.
- **Uncertainty and provenance in every result**: quantiles, coverage,
  standardized residuals; tool, inputs and model version are stored with each
  result.
- **Harness-agnostic.** One core library has two adapters: MCP and a CLI. The
  CLI works locally, or as an MCP client against the shared server (`mat call`).

## Tools

| Tool | What it answers | Models |
|---|---|---|
| `register_dataset` | Load the operator's file (URL or import folder) as a dataset | – |
| `list_datasets`, `list_models`, `describe_series`, `view_series`, `plot_series` | What data is there, what does it look like | – |
| `check_quality` | Can I trust this sensor (gaps, flatlines, spikes, range)? | rules |
| `detect_anomalies` | Is something abnormal, since when, which signals contribute? | z-score/SPC, Hotelling T², isolation forest, forecast bands (TSFM/ETS) |
| `detect_change_points` | When did the regime change (level, variance, slope)? | PELT (ruptures) |
| `compare_windows` | What changed between normal and incident? | effect sizes |
| `relation_check` | Does a signal still agree with the ones driving it? Which one is off? | ridge regression, Gaussian process |
| `lagged_correlation` | Does A lead B? | cross-correlation |
| `forecast`, `backtest_compare` | What happens next, will it cross a limit, which model to trust? With covariates: other sensors, and known-ahead plans | foundation models (workers), ETS, (seasonal) naive |
| `find_similar` | Where else did the data look like this example? | window features, shape matching, or foundation-model embeddings |
| `classify_window` | Label periods from a few operator examples (open set: "unknown") | k-nearest neighbours on features, shape or embeddings |

## Foundation models

Each foundation model runs in **its own worker container**
([docker/worker.Dockerfile](docker/worker.Dockerfile)). This keeps their
conflicting torch and numpy pins apart: Toto needs `torch==2.7`, TiRex-2 needs
`torch>=2.8`.

- **Worker API:** `/info`, `/predict` (quantiles, past and known-future
  covariates) and `/embed`.
- **Connecting workers:** the tool server reaches them through `MAT_WORKERS`.
- **Availability and licenses:** `list_models` shows each model's license,
  covariate and embedding support. `model="auto"` uses the first available one
  in `MAT_AUTO_ORDER`.
- **License switch:** models whose license restricts commercial use can be
  hidden with `MAT_ALLOW_RESTRICTED=0`.

All models are open weights and run locally on CPU. A GPU is optional (`MAT_DEVICE=cuda`).

| Worker | Checkpoint | License | Covariates | Embeddings | Notes |
|---|---|---|---|---|---|
| `chronos2` | amazon/chronos-2 (120M) | Apache-2.0 | past + known-future | yes | Most accurate in our energy backtest; quantiles 0.01–0.99 |
| `tirex2` | NX-AI/TiRex-2 | Apache-2.0 | past + known-future | – | sLSTM; best-calibrated bands; best use of a production plan |
| `toto2` | Datadog/Toto-2.0-22m | Apache-2.0 | – | – | Small and fast; built for observability/sensor data; 80 % bands hit 80 % |
| `timesfm25` | google/timesfm-2.5-200m-pytorch | Apache-2.0 | – (JAX-only path) | – | Quantiles 0.1–0.9 only |
| `timestral` | mistralai/Timestral-28M | Mistral modified MIT (restricted above a revenue threshold) | past + known-future | – | 21 quantiles; long context; `commercial_use=false` |

Not included: TimesFM 3.0 and Moirai 2.0, whose licenses are non-commercial.

### Which model for which task

| Task | Tool | Use | Why |
|---|---|---|---|
| Short-term forecast of a sensor or KPI | `forecast` | any foundation model; check with `backtest_compare` | All four working models had MASE 0.40–0.46 on the energy example, against 1.67 (seasonal naive) and 2.04 (ETS) |
| Forecast that depends on a known plan (shifts, recipes, setpoints, maintenance) | `forecast(future_covariates=[...])` | **TiRex-2**, **Timestral**, then Chronos-2 | Next-day energy on a planned maintenance stop: +18–34 % error with the plan, against over +120 % without it |
| Weekly patterns from hourly data | `forecast` | any foundation model | On Saturdays, seasonal naive and ETS err by +49–87 %, foundation models by −9 to +8 % |
| Calibrated uncertainty (alarms, safety margins) | `forecast`, `detect_anomalies(method="forecast_band")` | **TiRex-2**, **Toto 2** | Closest to nominal interval coverage; Chronos-2 bands were narrower than nominal |
| Low latency, many tags, edge | `forecast` | **Toto 2.0-22m**, Timestral-28M | Small checkpoints, CPU |
| Anomaly bands on one signal | `detect_anomalies(method="forecast_band")` | any; ETS when no worker runs | A band from a forecast; flags drift and level shifts |
| "It looked like this before" | `find_similar(method="embedding")` | **Chronos-2** (the only one exposing embeddings) | `features`/`shape` work without any model |
| Few-shot labelling from operator examples | `classify_window` | `features` by default; `embedding` with Chronos-2 | Works from 2+ labelled windows; says "unknown" for unseen patterns |
| Small, expensive data (lab values, soft sensors, setpoint tuning) | `relation_check(model="gp")`; later BO | Gaussian process | Calibrated uncertainty from few points; foundation models don't help here |

These numbers come from our synthetic examples, so treat them as hypotheses to
re-check on pilot data with `backtest_compare`.

## Quick start (local)

```bash
uv sync --extra plot                    # add --extra tsfm for Chronos-2 (pulls torch)
uv run python examples/make_examples.py data
uv run pytest -q
```

```bash
uv run mat datasets
uv run mat relation dosing_sensor_drift/FT_B dosing_sensor_drift/SC_B --reference-end 0.9
uv run mat-mcp                          # MCP over stdio
uv run mat-mcp --http --port 8000       # MCP over HTTP at /mcp
MAT_URL=http://localhost:8000/mcp uv run mat call describe_series '{"series": "energy/power_kw"}'
```

Env vars: `MAT_WORKERS` (e.g. `chronos2=http://localhost:8101,tirex2=...`),
`MAT_ALLOW_RESTRICTED` (1), `MAT_AUTO_ORDER`, `MAT_DATA_DIR` (default `./data`), `MAT_RESULTS_DIR` (`./results`),
`MAT_MAX_CHARS` (8000), `MAT_DEVICE` (`cpu`), `MAT_CHRONOS_MODEL`
(`amazon/chronos-2`), `MAT_URL` (for `mat call`).

## Docker

```bash
docker compose up -d tools                              # light image, classical models
docker compose --profile models up -d                   # + all five model workers
docker compose --profile models up -d chronos2 tirex2   # or only some
docker compose --profile harness run --rm opencode run "Bottles fail the Brix check since 1 h. Why? Data: dosing_sensor_drift"
docker compose --profile harness run --rm pi -p "..."
```

The LLM runs outside the containers (Ollama or vLLM). Set `LLM_BASE_URL` and
`LLM_MODEL` for opencode; edit [harness/pi/models.json](harness/pi/models.json)
for pi.

Harness files:

- [harness/AGENTS.md](harness/AGENTS.md): system context. Read by both
  opencode and pi.
- [skills/time-series-tools/SKILL.md](skills/time-series-tools/SKILL.md): when to
  use which tool (Agent Skills format, works in pi, opencode and Claude Code).
- [harness/opencode/agent/ts-analyst.md](harness/opencode/agent/ts-analyst.md):
  an optional subagent that only sees the `mat_*` tools and returns a short
  finding, which keeps the main agent's context small.

## Evaluation (Inspect AI)

The eval is root-cause diagnosis on blind incidents from the dosing line. It
follows the SUPSI setup (one tool server per incident, no run names, answer key
outside the sandbox), but uses our own generated data.

| Run | What happens at 1 h | Right answer |
|---|---|---|
| `normal` | nothing; the operator's claim is false | `none` |
| `water_step` | water flow +16 %; the loop follows, product stays in spec | `none` |
| `sensor_drift` | concentrate flow meter reads up to +20 % high; it looks perfect | `ft_b` |
| `pump_wear` | concentrate pump loses capacity, then saturates | `pump_b` |
| `concentrate_offspec` | weaker concentrate batch; no sensor sees it directly | `tank_b` |

The agent gets the same complaint for every incident. It must end with
`ROOT CAUSE ELEMENT: <id>`. The scorer reports `correct` (accuracy),
`tool_calls` and `answered`.

**Harness** (`-T harness=...`):

- **`pi`** (default): pi runs in Docker, one container per incident with only
  that incident's data. It loads the time-series skill and calls the tools with
  `mat call`, as in production. Build the image first with
  `docker build -f docker/pi.Dockerfile -t model-as-a-tool/pi .`
- **`inspect`**: Inspect's built-in agent with the MCP tools. It supports the
  ablation conditions below.

**Tool budget** (`-T tool_budget=30`): when the agent has used its tool calls,
it's stopped and asked once more, with tools disabled, for its final report, as
the SUPSI runner does. Every attempt therefore ends with an answer; `forced` in
the scores shows how often this happened. The message limit (200) is only a
safety net.

With `harness=inspect`, there are three conditions, for the ablation:

- **`tools`**: all tools.
- **`primitives`**: only `list_datasets`, `describe_series` and
  `view_series`, so the agent has to reason over raw values.
- **`no_relation`**: all tools except `relation_check`.

**LLM endpoint.** Any OpenAI-compatible endpoint works, including KIT's LLM
service. Copy `.env.example` to `.env` (it's git-ignored) and set
`LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`. The same three variables drive
Inspect (`openai-api/llm/...`), opencode and pi.

```bash
uv sync --extra eval --extra plot
uv run python evals/make_incidents.py                      # 5 runs x 3 seeds -> evals/build/
set -a; source .env; set +a
uv run inspect eval evals/dosing_task.py --model openai-api/llm/$LLM_MODEL            # pi, all tools
uv run inspect eval evals/dosing_task.py --model openai-api/llm/$LLM_MODEL -T harness=inspect -T condition=primitives
uv run inspect view                                        # transcripts, scores, tool calls
```

`tests/test_eval.py` checks the whole pipeline with a scripted mock model, so
it needs no LLM.

### Forecasting eval

[evals/forecast_task.py](evals/forecast_task.py) asks questions where the
forecast decides the answer. The cases come from
[make_forecast_cases.py](evals/make_forecast_cases.py), with a hidden future.

- **`energy`:** "how many kWh tomorrow?". It comes with a production plan
  known 48 h ahead; tomorrow is a weekday, a Saturday or a planned
  maintenance stop. Correct within ±10 %.
- **`early`:** "will AT_F2 drop below 10.5 °Bx within the next hour, and
  when?", on a dosing run cut at time *t*. Correct if yes/no matches and the
  time is within ±0.25 h.

The `models=foundation|classical` switch measures whether foundation models
help the agent.

```bash
docker network create mat-eval
for m in chronos2 tirex2 toto2 timesfm25 timestral; do
  docker run -d --name mat-$m --network mat-eval -v mat-hf-cache:/cache model-as-a-tool/worker-$m; done
export MAT_EVAL_NETWORK=mat-eval
export MAT_EVAL_WORKERS=chronos2=http://mat-chronos2:8100,tirex2=http://mat-tirex2:8100,toto2=http://mat-toto2:8100,timesfm25=http://mat-timesfm25:8100,timestral=http://mat-timestral:8100
uv run python evals/make_forecast_cases.py
uv run inspect eval evals/forecast_task.py --model openai-api/llm/$LLM_MODEL -T models=foundation
uv run inspect eval evals/forecast_task.py --model openai-api/llm/$LLM_MODEL -T models=classical
uv run --extra eval python evals/summarize.py logs/<dir> ...     # per-variant table
```

### Public benchmarks

[benchmarks/build_benchmarks.py](benchmarks/build_benchmarks.py) turns the
downloaded datasets into blind cases. [evals/benchmark_tasks.py](evals/benchmark_tasks.py)
holds one Inspect task per benchmark. The raw data isn't in the repository;
download it once into `benchmarks/raw/` (git-ignored, not redistributed):

| Benchmark | Source (size, license) | Task | Scoring | Tools it exercises |
|---|---|---|---|---|
| Tennessee Eastman (`tep_diagnosis`) | Braatz TEP data, GitHub mirror camaramm/tennessee-eastman-profBraatz (4.5 MB) | Which of 9 faults (or none), since when; a separate normal run is the reference | exact fault id | `detect_anomalies(reference_series=...)`, `compare_windows`, `relation_check` |
| SKAB (`skab_anomaly`) | GitHub waico/SKAB (5 MB zip, GPL-3.0) | When is the anomaly, given an earlier labelled experiment (cropped at random) | interval IoU ≥ 0.5 | `classify_window`, `find_similar`, `detect_change_points` |
| CWRU bearings (`cwru_bearing`) | engineering.case.edu files 97/105/118/130 (4 × 3–4 MB) | Bearing condition of an unknown 1 s recording, from labelled reference recordings | exact class | `classify_window` (kurtosis and crest factor features) |
| NASA C-MAPSS FD001 (`cmapss_rul`) | NASA PHM S3 (12 MB) | Remaining cycles of an engine; run-to-failure fleet histories for reference | abs. error ≤ 20 cycles | trend and change-point tools (no dedicated RUL tool yet) |
| UCI steel industry energy (`steel_energy`) | UCI dataset 851 (0.5 MB, CC BY 4.0) — **real data** | Next-day kWh with the calendar known ahead | rel. error ≤ 10 % | `forecast` with covariates, `backtest_compare` |

```bash
uv run python -I benchmarks/build_benchmarks.py           # -> benchmarks/build/<name>/
uv run inspect eval evals/benchmark_tasks.py@tep_diagnosis --model openai-api/llm/$LLM_MODEL
```

Tool-level checks without an LLM:
- **CWRU:** `classify_window` gets 8/8.
- **TEP:** `detect_anomalies` with a normal run as reference flags 0–3 % of the
  normal case and detects every fault at about 8 h (the true onset). The top
  contributors are physically plausible, e.g. the cooling-water faults point at
  the cooling-water valve.

## Bringing your own data: `register_dataset`

The operator's data reaches the tools by reference, never through the chat:

```
register_dataset(source="/import/line3_2026-11-24.csv", name="line3_tue", time_column="ts")
→ {"dataset": "line3_tue", "n_rows": 86400, "series": [...], "start": ..., "end": ...}
```

- `source` is an http(s) URL, or a server-side path inside `MAT_IMPORT_DIRS`.
  No local folder is allowed by default; in Docker it's `./import`, mounted at
  `/import`.
- The data is copied as Parquet into a writable store, `MAT_USER_DATA_DIR`
  (default `$MAT_RESULTS_DIR/datasets`), next to the read-only `MAT_DATA_DIR`.
- Size cap: `MAT_MAX_IMPORT_MB` (200). Names are restricted to
  `[A-Za-z0-9_-]`, and existing datasets are only replaced with
  `overwrite=true`.
- The tool is left out of the blind eval.

## Data format

CSV or Parquet. The time column is named `timestamp`/`time`/`t` (or is the
first column); it can hold datetimes or numbers. All other numeric columns are
series. An optional `<dataset>.meta.json` adds `unit`, `description`, `normal`,
`min` and `max` per series. Limits are used by `check_quality` and by
forecast limit-crossing.

Example data (`examples/make_examples.py`):

- **dosing_{normal,sensor_drift,pump_wear}**: a ratio-controlled dosing loop
  with a drifting flow meter or a wearing pump. Modelled on the SUPSI toy case,
  generated independently.
- **energy**: hourly machine power with a shift pattern.

## Status and roadmap

Verified:

- The 14 tests pass, including a real MCP stdio round trip.
- The HTTP transport and `mat call`, including plot images, work.
- Chronos-2 beats ETS and seasonal naive on the energy example (MASE 0.41 vs 1.87).

Not yet verified:

- The Docker builds.
- The opencode config, skill and subagent paths inside the containers.

Next:

1. **Evaluation**: run the dosing eval on real models; add Tennessee Eastman as a second task,
   matching the SUPSI setup. Compare raw tools (`series` + `python`), these
   high-level tools, and the ts-analyst subagent.
2. **Models**: GPU workers on a KIT node; embeddings for the other workers;
   multivariate targets; TimesFM covariates (JAX path).
3. **Few-shot**: TabPFN as the classifier in `classify_window`; check the
   embedding methods on real labelled incidents.
4. **Prognostics and optimisation**: `estimate_rul` (GP with a trend kernel),
   `soft_sensor`, `suggest_next_setpoint` (BoTorch).
5. **T4.3**: `check_constraints(action)` over rules from the plant graph,
   optionally enforced by the harness rather than left to the LLM.
6. **Agent-as-a-tool**: `analyze(question, data_refs)` runs a small dedicated
   agent loop inside the server and returns a verdict. It's an ablation arm
   next to the plain tools.
