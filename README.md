# model-as-a-tool

A toolbox that lets an LLM agent analyse manufacturing sensor data, and an
evaluation that tests whether the toolbox helps. Part of euroFMX WP4 (T4.2
GenAI tools for industrial agentic systems, T4.3 reasoning tools).

An operator asks: "Bottles from filler 2 fail the concentration check. Why?"
The agent calls tools that run classical and foundation models on the data,
then explains the result.

**Where we are (2026-12-02):** the toolbox and the evaluation work. We have
**not yet shown that the toolbox beats an agent without it**. See
[What the benchmarks show](#what-the-benchmarks-show) and
[What's open](#whats-open).

**Contents:** [How it fits together](#how-it-fits-together) ·
[Tools](#tools) · [What the agent does with the tools](#what-the-agent-does-with-the-tools) ·
[What the benchmarks show](#what-the-benchmarks-show) · [What's open](#whats-open) ·
[Quick start](#quick-start-local) · [Foundation models](#foundation-models) ·
[Docker](#docker) · [Running the evaluation](#running-the-evaluation-inspect-ai) ·
[Your own data](#bringing-your-own-data-register_dataset)

## How it fits together

```
 Question ──► Agent: pi (default), opencode or Inspect AI's built-in agent
              │      the LLM runs elsewhere (KIT KI-Toolbox, Ollama, vLLM, ...)
              │
              │  tool calls that name data, e.g. "plant/XMV10", 8 h to 24 h
              │  pi: `mat call <tool> '<json>'` · others: MCP
              ▼
       Tool server (src/model_as_a_tool)
              ├── core/       the tools
              ├── backends/   ETS, naive, seasonal naive (in-process)
              └── workers     Chronos-2, TiRex-2, Toto 2, TimesFM 2.5, Timestral
              │               (one container each, over HTTP)
              ▼
       Short JSON result ──► Agent ──► Answer
                                         │  evaluation only
                                         ▼
                       Inspect AI compares it with a hidden answer key
```

| Folder | Contents |
|---|---|
| [src/model_as_a_tool/](src/model_as_a_tool) | tools, model backends, worker, MCP server and CLI |
| [skills/](skills/time-series-tools/SKILL.md), [harness/](harness) | what the agent is told about the tools, and the pi and opencode config |
| [examples/](examples/make_examples.py) | simulators for the dosing line and the energy data |
| [benchmarks/](benchmarks/build_benchmarks.py) | turns public datasets into blind cases |
| [evals/](evals) | Inspect tasks, the pi runner, summaries and the tool-only baseline |
| [docker/](docker) | images for the tools, pi, opencode and the workers |
| [PLAN.md](PLAN.md) | detailed plan and ideas for later |

**Design rules**

- **References, not arrays.** The agent passes `dataset/column` and time
  windows. Outputs are compact JSON (≤ 8000 characters by default); heavy
  results stay on the server under a `result_id`. One exception: in the pi
  evals the case data is mounted in pi's own container, so pi can also read the
  CSV directly, and sometimes does.
- **Compare against normal.** Detectors need a reference: a window of the same
  data (default: the first 25 %) or a separate normal run (`reference_series`).
- **Provenance.** Stored results record the tool, its inputs and the version.
- **Harness-agnostic.** One core library, with MCP and a CLI on top.

## Tools

There are 22, grouped by the question they answer. Many have several methods: the table names them.

| Question | Tool | Method |
|---|---|---|
| **What data is there?** | `list_datasets`, `describe_series`, `view_series`, `plot_series` | – |
| Load my file | `register_dataset` | – |
| Can I trust this sensor? | `check_quality` | rules: gaps, flatlines, spikes, range; CUSUM for slow drift (with `reference_end`) |
| **What's abnormal, and since when?** | `detect_anomalies` | z-score, Hotelling T², isolation forest, CUSUM and EWMA control charts, matrix profile, autoencoder, forecast bands, reconstruction by MOMENT or TSPulse; on the level or the spread (`feature="rolling_std"`) |
| When did the behaviour change? | `detect_change_points` | PELT: level, variance or slope |
| **What's the cause?** What changed? | `compare_windows` | effect size, effect against the trend, spread ratio |
| *How* did each signal change? | `characterize_change` (new) | step, drift, variance increase, oscillation, stick-slip |
| Does a signal still agree with what drives it? | `relation_check` | ridge regression, Gaussian process, Chronos-2 or TiRex-2 with the inputs as covariates |
| Does A lead B? | `lagged_correlation` | cross-correlation, Granger causality |
| **What happens next?** | `forecast`, `backtest_compare` | foundation models, TabPFN, SARIMAX, gradient boosting, ETS, (seasonal) naive; optional covariates |
| How long until it fails? | `estimate_rul` (new) | regression and similarity to units that ran to failure; extra: Gaussian process, Weibull, wear curve |
| A signal has holes | `fill_gaps` (new, 2026-12-09) | Kalman smoother, Gaussian process, gradient boosting from related signals, MOMENT or TSPulse; checked against linear interpolation on hidden known stretches |
| A value is measured only rarely (lab) | `estimate_quality` (new, 2026-12-09) | soft sensor: ridge, PLS, Gaussian process, gradient boosting, TabPFN, best by cross-validation; compared with holding the last lab value |
| Which setting to try next? | `suggest_next_setpoint` (new, 2026-12-09) | Bayesian optimisation: Gaussian process or TabPFN, expected improvement, constraints |
| **Have we seen this before?** | `find_similar` | features, shape, dynamic time warping, FFT, MiniRocket or embeddings (Chronos-2, MOMENT, TSPulse) |
| Which of my labelled examples is it? | `classify_window` | k-nearest neighbours on features, FFT or embeddings; MiniRocket + ridge; TabPFN; can answer "unknown" |
| Helpers | `list_models`, `get_result` | – |

"New" means built on 2026-12-01 and tested without an LLM only (see
[fresh cases](#the-new-tools-on-fresh-cases-no-llm)). An agent has
used `estimate_rul` since (see below), but not `characterize_change`, nor the `rolling_std` and trend options.
`fill_gaps`, `estimate_quality` and `suggest_next_setpoint` (2026-12-09) are tested on synthetic data in
`tests/test_tools.py` only: no benchmark cases and no agent run yet, and the benchmark evals don't offer them.
`fill_gaps` and `estimate_quality` save their output as a dataset (`<dataset>_filled`, `<dataset>_soft`), so
the other tools can use it by reference.

**More models (2026-12-09), measured without an LLM; no agent has used them yet.** None of them changes a
default, and the benchmark evals offer the same tools as before.

| Check | Result |
|---|---|
| CWRU bearings, 40 fresh cases (seen before) | `fft` 40/40, `embedding` with MOMENT 40/40 or TSPulse 40/40, `tabpfn` 40/40, `features` 38/40, `minirocket` 36/40. FFT features with gradient boosting got 25/40, so `fft` uses nearest neighbours |
| Energy with the plan, 3-window backtest (MASE) | SARIMAX 0.65, gradient boosting 0.69, TabPFN 0.90, seasonal naive 1.92, ETS 2.55 |
| C-MAPSS FD003, 94 engines, within 20 cycles | regression (`recommended_rul`) 58/94, Gaussian process 48/94, quadratic wear curve 22/94, Weibull 18/94, wear curve forecast by ETS, Chronos-2 or TiRex-2 6–7/94 (the forecast rarely reaches the failure level) |
| Dosing simulator, pump speed, reference 0–0.9 h | CUSUM and EWMA catch the meter drift at 1.01–1.05 h (onset about 1.0 h). On the normal run CUSUM still flags a small shift (−0.33 against −8 for the drift): the reference is short |
| Dosing, flow against pump speed (`relation_check`) | Chronos-2 and TiRex-2 keep the normal run (at most 1 point flagged) and catch drift and wear. Free-running SARIMAX and gradient boosting are unreliable here, so use the foundation models |
| Gap filling on a smooth wave (hidden stretches of 15 points) | Gaussian process 0.21, Kalman 0.22, linear 0.25, TSPulse 0.33, MOMENT 0.73: the foundation models don't beat the line on such a signal; the tool reports it |
| Soft sensor, synthetic (cross-validated error) | Gaussian process 0.133, TabPFN 0.134, gradient boosting 0.24, ridge 0.38; holding the last lab value 1.56 |

New workers: TabPFN v2 (`tabpfn==2.0.9`, the last release with the v2 weights; later weights are
non-commercial; licence Apache 2.0 plus attribution, a product must show "Built with PriorLabs-TabPFN"),
MOMENT-1-large (MIT, Python 3.11 image) and TSPulse (Apache 2.0). TabPFN uses at most 1000 training rows on
CPU and is slow there (the optimiser took 449 s for 8 steps). `tests/test_tools.py` tests them when
`MAT_TEST_WORKERS` names their URLs.

**First agent run with `estimate_rul` (2026-12-03):** 40 random fresh C-MAPSS engines (`n_cases=40`, seed 0),
Inspect's agent, classical tools, one attempt: 22/40, mean error 24 cycles. On the same engines: hand-written
pandas method 16/40, mean fleet life 13/40, `estimate_rul` without an agent 22/40. The agent used it in all 40
cases and reported its number. Same engines with `kit.mistral-small-4-119b-a8b` (2026-12-07, log in `logs/rul_tools_mistral`): also 22/40,
the same 22 engines, mean error 24 cycles, 1–2 calls per case. The Python-only baseline hasn't been run on these cases yet.

**`estimate_rul` changed (2026-12-08):** `recommended_rul` is now the regression estimate alone, no longer the mean
of regression and similarity. Chosen on a development set of C-MAPSS *training* engines
([scripts/rul_dev.py](scripts/rul_dev.py), 3 draws of 300 cases): 57–60 % within 20 cycles instead of 52–53 %,
mean error 19–20 instead of 24–25, no upward bias. The results above are from before the change. Not yet
measured on benchmark cases: the 80 fresh FD001 engines are seen, so report it on a new dataset (e.g. FD003).

**Held-out check on C-MAPSS FD003 (2026-12-08):** all 94 FD003 test engines with ≥ 60 cycles
(`cmapss_fd003_rul`, built with `build_benchmarks.py --fresh cmapss_fd003`), nobody had looked at them before.
Inspect's agent, `kit.mistral-small-4-119b-a8b`, classical tools: 56/94, mean error 22 cycles, 1.4 calls per case
(log in `logs/fd003_tools_mistral`). Without an LLM on the same engines: mean fleet life 29/94, hand-written
pandas method 41/94, old `estimate_rul` (mean of both estimates) 48/94 (mean error 30), new `estimate_rul` 58/94
(mean error 21). Python-only agent: not run yet.

## What the agent does with the tools

Examples 1–4 are real runs (pi with `kit.deepseek-v4-flash`), shortened to the
decisive steps. A typical case takes 10–25 calls.

**1. A flow meter that lies (dosing simulator): correct**

> "Product from the filler is failing the concentration check (AT_F2). Why?"

| Step | Tool | Result |
|---|---|---|
| Is the complaint true? | `check_quality` | `AT_F2` (concentration) is below its minimum from 1.09 h; no sensor has spikes or flatlines |
| What changed? | `compare_windows` | pump speed `SC_B` 50 → 42 %, concentration 10.8 → 9.3 °Bx, measured flow `FT_B` unchanged |
| Does that fit together? | `relation_check` of `FT_B` against `SC_B` | no: 98 % of points break the usual relation, from 1.05 h |

Answer: `ft_b`. The pump slowed down, yet the meter shows the same flow, so the
meter reads too high.

**2. Unknown bearing recording (CWRU): correct**

One `classify_window` call with the four labelled recordings returns
`outer_race`, confidence 1.0.

**3. When was the anomaly? (SKAB pump rig): correct**

`detect_anomalies` points at the flow signal. `detect_change_points` on it finds
a drop at 13:25:28 and a recovery at 13:30:54. The true interval is
13:24:38–13:31:38 (overlap 0.78; at least 0.5 is needed).

**4. Two faults that look alike (Tennessee Eastman, IDV14): wrong**

The agent found the onset (8.0 h) and the right area: reactor cooling, with the
same mean but a much larger spread. It answered IDV11 (random variation)
instead of IDV14 (sticking valve), and noted itself that it couldn't separate
the two.

**What `characterize_change` adds here** (called by a script, not by an agent):

| Fault | Cooling-water valve signal `XMV10` |
|---|---|
| IDV4, temperature step | step |
| IDV11, random variation | variance increase |
| IDV14, sticking valve | oscillation, period 11 samples |

Whether the agent uses this correctly is the next thing to test.

**What still goes wrong: `water_step` (dosing simulator).** More water flows, the
control loop follows, and the right answer is `none`. The agent sees the brief
concentration dip and blames a component: `pump_a` twice (once together with
`ffc_1`), `ft_a` once. That's 0/3.

## What the benchmarks show

Each case is blind: the agent sees the data and the question, never the answer
key. Data and scoring rules are in
[Running the evaluation](#running-the-evaluation-inspect-ai).

| Benchmark | Data | Agent | Tools alone, fixed recipe (no LLM) |
|---|---|---|---|
| Dosing diagnosis | our simulator | 17/27 | – |
| Forecast and early warning | our simulators | 10/18 | – |
| CWRU: bearing condition | real test rig | **8/8** | 8/8 |
| TEP: which of 9 faults, or none | public simulation | 5/10 | not scored: the recipe doesn't name faults |
| SKAB: when is the anomaly | real test rig | 4/8 | at most 3/8 with the older tools, 6/8 with the new options ¹ |
| C-MAPSS: remaining life | public simulation | 3/8 | 3/8 (mean fleet life), 5/8 with `estimate_rul` ¹ |
| Steel: energy use tomorrow | real plant | 2/8 | 3/8 (same weekday last week), 0/8 (ETS) |

Agent: pi with `kit.deepseek-v4-flash`, one attempt per case, **without** the new
tools. The first three rows are the v3 run (2026-11-30), the others v4
(2026-12-01). Recipes: [evals/tool_baseline.py](evals/tool_baseline.py).

¹ **Optimistic:** developed on these same cases. The next table has the fair check.

### Agent vs tools alone on the fresh cases (2026-12-08)

Same 211 fresh cases for both. Agent: Inspect's agent, `kit.mistral-small-4-119b-a8b`, classical models only (no
workers were running), one attempt. Tools alone: [evals/tool_baseline.py](evals/tool_baseline.py), no LLM.
Logs in `logs/fresh_mistral_*` and `logs/tool_baseline_fresh_2026-12-08.txt`.

| Benchmark | Agent | Tools alone (best recipe) | Simple reference | Bottleneck |
|---|---|---|---|---|
| C-MAPSS FD001, remaining life | 49/80 | 48/80 `estimate_rul` | 28/80 mean fleet life | the tool: the agent reports its number |
| CWRU, bearing condition | 26/40 | 38/40 `classify_window` | – | the agent: all 14 misses used `find_similar` instead of `classify_window` |
| SKAB, anomaly timing | 10/21 | 13/21 signal-picking recipe | 10/21 z-score | the agent, partly |
| TEP, which fault | 3/10 | no recipe named a fault then; with the fault log added later: 7/10 (below) | – | a missing tool, and the agent |
| Steel, energy tomorrow | 4/60 | 15/60 seasonal naive (weekly) | 15/60 same weekday last week | the tool interface: `forecast` gives 96 values but no daily total, so the agent adds a few by hand |

**TEP fault log (2026-12-08).** Each TEP case now has a third dataset, `history`: labelled past runs of
every fault and of normal operation, from the other half of the Braatz data (default cases: the training
runs; fresh cases: the test runs from the fault onset at 8 h), so never the run being diagnosed.
`classify_window` accepts examples from another dataset (`"dataset": "history"` per example). Recipe (tools
alone): onset by T² against the normal run, then `classify_window` from the onset to the end, on the 20
signals that moved most against normal, with 4-hour examples of every segment. Result: **10/10** on the
default cases, **7/10** on the fresh ones (IDV4 → none, IDV13 → IDV1, the normal run → IDV11, because T²
flags it). All 52 signals: 8/10 and 6/10; 2-hour examples are too short (mostly "unknown"). Chronos-2
embeddings were too slow for one tool call (more than 10 minutes on CPU) and were not scored. The skill has a
row for this. The question changed (it mentions the log), so the agent's 3/10 is from the version without it.

C-MAPSS FD001 uses the new `estimate_rul`; these engines were seen while choosing it (on training engines), so
the held-out number is FD003 above.

**Full run, 2026-12-09.** All seven tasks in one run: Mistral Small 4 (KIT), Inspect's agent, foundation
models available (`models=foundation`), the skill in every task, one attempt per case, about 25 minutes
(`scripts/run_all_foundation.sh`, logs in `logs/2026-12-09_*`). Steel stopped once at 43/60 because the
model returned an empty message that vLLM then rejected; the rest ran with `inspect eval-retry`, and the
script now passes `--retry-on-error 2`.

| Task | Agent | Before (agent) | Tools alone | Simple rule |
|---|---|---|---|---|
| C-MAPSS FD003, remaining life (unseen) | 58/94, mean error 21.8 | 56/94 | 58/94 | 29/94 mean life |
| CWRU, bearing condition | 39/40 | 38/40 | 40/40 Chronos-2 embedding, 38/40 features | – |
| Steel, energy tomorrow | 16/60 (calendar passed in 53/60) | 16/60 (27/60) | 20/60 Chronos-2 with calendar | 15/60 same weekday last week |
| SKAB, anomaly timing | 12/21 | 10/21 | 13/21 | 10/21 z-score |
| TEP, which fault (now with fault log) | 5/10, `classify_window` in 10/10 | 3/10 without log | 7/10 | – |
| Dosing, root cause | 7/27 | 17/27 (older run, pi harness) | – | – |
| Forecast questions | 10/18 | 10/18 | – | – |

**No tools on FD003 (2026-12-09).** The same LLM with only a Python sandbox (`-T condition=python`, 20 engines,
`logs/2026-12-09_fd003_python`). On those 20 engines: LLM + Python 5/20, mean error 58 cycles, 5.1 calls and
36k tokens per engine; mean fleet life 5/20, error 54; tool alone 14/20, error 17; agent + tool 15/20, error 17,
1.6 calls and 27k tokens. Without the tool the LLM is no better than the mean life.

**pi instead of Inspect's agent (2026-12-09, stopped).** `HARNESS=pi scripts/run_all_foundation.sh`, same LLM.
FD003: 36/94, mean error 37 cycles; in 29 of 94 engines pi read the CSV files with its own shell and never
called a tool. With a rule in `harness/AGENTS.md` and the skill ("reach the data only through the tools"):
0 skipped, 43/94, error 26, about 12.5 calls per engine (Inspect's agent: 58/94, error 22, 1.6 calls). pi still
called `estimate_rul` in only 70 of 94 engines; in the rest it guessed tool names (`rul`, `predict_rul`), because it
has to look the tools up with `mat remote-tools` while Inspect's agent gets them as function definitions. Without
the rule CWRU was 26/40 and steel 15/60. Logs in `logs/2026-12-09-pi_*` and `logs/2026-12-09-pi-rule_fd003`.
We stay with Inspect's agent for the results: the focus is the tools, and it runs every baseline the same way.

Dosing is the weak spot: in 6 of 7 runs without a fault the agent still names a component, and it mixes up
`ft_b` and `pump_b`. Steel misses are mostly holidays and unusual days, which the tools alone miss too.

**After two fixes, with foundation models (2026-12-08, same cases, now seen):** (1) `forecast` returns
`over_horizon.sum_of_medians`, and the skill says to use it for totals; (2) the skill and the tool descriptions send
"which labelled condition is this?" to `classify_window`, not `find_similar`. Workers running (Chronos-2, TiRex-2,
Toto 2, TimesFM 2.5, Timestral), `models=foundation`. Logs in `logs/fresh_mistral_fm_fix_*`.

| Benchmark | Agent before | Agent after | Tools alone |
|---|---|---|---|
| CWRU | 26/40 | **38/40** (`classify_window` in every case) | 38/40 |
| Steel | 4/60 (mean error 77 %) | **16/60** (mean error 44 %, median 18 %) | 20/60 Chronos-2 with the calendar, 15/60 same weekday last week |

Steel changed two things at once (the total and the foundation models), so the run doesn't say how much each
contributed. The agent gave Chronos-2 the calendar (`future_covariates`) in only 27 of 60 cases, which may explain
the gap to 20/60.

### Classical vs foundation models, tools alone (2026-12-08)

[evals/fm_vs_classical.py](evals/fm_vs_classical.py): the same fixed recipe per case, only the model inside the tool
changes, no LLM. All five workers running. Logs in `logs/fm_vs_classical_*.txt`.

| Task | Classical | Foundation | Better |
|---|---|---|---|
| CWRU, 40 fresh cases, `classify_window` | features 38/40, shape 29/40 | Chronos-2 embeddings **40/40** | foundation |
| Steel, 60 fresh cases, `forecast` total | seasonal naive (weekly) 15/60, ETS 10/60 | TiRex-2 + calendar **21/60**, Chronos-2 + calendar 20, Chronos-2 19, TiRex-2 19, Timestral 18–19, Toto 2 15, TimesFM 2.5 14 | foundation, best with the calendar |
| TEP, 10 default cases (onset 8 h), detection and onset | T² and z-score vs the normal run: 10/10 detected, onset within 0.5 h z-score 8/9, T² 6/9 | `forecast_band` per signal: Chronos-2 onset 5/9, ETS 0/9 (both alarm 1–2 h early); both flag the normal run | classical with a normal reference |
| SKAB, 21 fresh cases, anomaly interval (picked signal) | z-score **13/21** | `forecast_band` Chronos-2 0/21, TiRex-2 1/21 (ETS 0/21) | classical |

`forecast_band` forecasts from the signal's own past: it flags the jump at an anomaly's start and then follows the new
level, so it misses sustained anomalies (SKAB) and can't see a fault active from the first sample (the fresh TEP
cases, hence the default ones here). Timestral ran with `MAT_ALLOW_RESTRICTED=1`; its licence for KIT is still open.

### The new tools on fresh cases (no LLM)

On 2026-12-02 the tools were frozen and scored on 211 held-out cases
(`build_benchmarks.py --fresh`). **They help, but less than the tuned cases
suggested.** No agent was involved.

| Benchmark | Tuned cases | Fresh cases | Simple reference on the fresh cases |
|---|---|---|---|
| SKAB, signal-picking recipe | 6/8 (75 %) | **13/21 (62 %)** | z-score 10/21; calling the whole recording anomalous 8/21 |
| C-MAPSS, `estimate_rul` | 5/8 (63 %) | **44/80 (55 %)** | mean fleet life 28/80; always answering "75" 25/80 |
| CWRU, `classify_window` | 8/8 | **38/40** | same four recordings, new crops, so not independent |
| Steel, same weekday last week | 3/8 | **15/60** | ETS 10/60 |
| TEP, `characterize_change` on `XMV10` | IDV4, 11, 14 separate | **same three patterns** | see below |

- **SKAB:** the gain over a plain z-score is 3 cases of 21, too few to be sure.
  The recipe still picks the drifting temperature in 5 cases.
- **C-MAPSS:** the gain over mean fleet life is clear. The mean error is 24
  cycles, against 34. It's weak for engines with more than 100 cycles left
  (8/20).
- **TEP:** IDV4, IDV11 and IDV14 show step, variance increase and oscillation
  again, in one independent run each and in all three 8-hour windows. But the
  pattern of `XMV10` alone doesn't name the fault: IDV1 also shows a step, and
  IDV7 and IDV13 a variance increase. In the normal run 3 of 52 signals count
  as changed.
- **These cases are now seen.** If a tool is tuned on them, they stop being a
  fair check.

**Read these numbers with care**

- **Small samples.** One or two cases more or less is noise.
- **v4 had no foundation models.** Its logs say `foundation`, but the worker
  containers had stopped before the run started. Steel and C-MAPSS are the
  affected tasks that use forecasts. The v3 forecast run did have them.
- **Don't use the v3 logs for TEP, SKAB, C-MAPSS and steel.** The KIT quota
  (2000 requests a day) ran out: 4 of 10 TEP cases and all cases of the other
  three have no real answer. Use v4.

**What we learned**

- **No proven advantage yet.** In the one direct comparison (15 dosing cases,
  Inspect's agent), all tools got 7/15 and basic viewing tools 9/15. In the
  forecasting eval, foundation and classical models tied at 9/14.
- **The harness matters.** With the same tools, pi got 11/15 and Inspect's
  built-in agent 7/15.
- **A well-matched tool settles the case.** CWRU is the clear example.
- **On two benchmarks the agent didn't beat a one-line rule.** Steel: 2/8
  against 3/8 for "same weekday last week". C-MAPSS: 3/8, the same as mean
  fleet life.
- **Finding a fault is easier than naming it.** On TEP, a T² check against a
  normal run detects all 9 faults and clears the normal run. The onset is
  within 0.35 h for 6 of 9.
- **Slow drift hides real faults.** On SKAB, drifting temperatures made the
  detectors flag almost the whole experiment. Picking the right signal first
  helps.
- **The tool interface cost calls.** Roughly one in six agent calls returned an
  error. The main reason was ours: `mat remote-tools`, where pi looks up the
  tools, didn't show their arguments. Unknown arguments were also dropped
  silently, so some results were for a different window than the agent asked
  for. Fixed on 2026-12-02. Replaying 1123 logged calls: rejected calls 190 → 93,
  silently misread calls 17 → 0. The remaining ones guess argument names and now
  get the correct usage back.
- **One tool call could take down the server.** `find_similar` on vibration data
  needed more than 1.5 GB, and several CWRU cases lost the server during such
  calls. Memory is now capped, and the server restarts by itself in pi's
  container.
- **The data isn't fully behind the tools in pi.** Commands touching the raw CSV
  appear in 18 of 27 dosing cases.

**Weak spots by case type** (v3): `double_fault` 0/3, `water_step` 0/3,
`analyser_bias` 1/3, `intermittent_pump` 1/3, maintenance-day energy 0/2, early
warning for pump wear 0/4, and for slow wear when an alert was due 0/2.

## What's open

In this order:

1. **Rerun the agent** with the new tools, the fixed interface (`pi:v6`) and
   running workers. Make the eval stop if a worker is missing.
2. **Answer the main question: does the toolbox help?** Compare
   Python only (the baseline), classical tools, foundation models, and both, with
   more cases and repeats.
   For this, pi must not be able to read the raw data in the tool conditions.
3. **Fix the weak spots** above.
4. **Later:** pilot data, plant rules (`check_constraints`), long-term memory,
   agent-as-a-tool, and Laya as a decision step. Details in [PLAN.md](PLAN.md).

Done on 2026-12-02: the fresh-case check and the tool interface.

**Not verified yet:** the standalone tool-server image, and opencode end to end
in a container.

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
| Short-term forecast of a sensor or KPI | `forecast` | any foundation model; check with `backtest_compare` | Four of the models had MASE 0.40–0.46 on the energy example, against 1.67 (seasonal naive) and 2.04 (ETS) |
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

## Docker

```bash
docker compose up -d tools                              # light image, classical models
docker compose --profile models up -d                   # + all five model workers
docker compose --profile models up -d chronos2 tirex2   # or only some
docker compose --profile harness run --rm opencode run "Bottles fail the Brix check since 1 h. Why? Data: dosing_sensor_drift"
docker compose --profile harness run --rm pi -p "..."
```

The LLM runs outside the containers. Pick it with
`. scripts/provider_env.sh <kit|saia|blablador> [model]` before `docker compose`;
that sets `LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`, which opencode and pi read.

Harness files:

- [harness/AGENTS.md](harness/AGENTS.md): system context. Read by both
  opencode and pi.
- [skills/time-series-tools/SKILL.md](skills/time-series-tools/SKILL.md): when to
  use which tool (Agent Skills format, works in pi, opencode and Claude Code).
- [harness/opencode/agent/ts-analyst.md](harness/opencode/agent/ts-analyst.md):
  an optional subagent that only sees the `mat_*` tools and returns a short
  finding, which keeps the main agent's context small.

## Running the evaluation (Inspect AI)

### Diagnosis eval

Root-cause diagnosis on blind incidents from the dosing line. It
follows the SUPSI setup (one tool server per incident, no run names, answer key
outside the sandbox), but uses our own generated data.

| Run | What happens at 1 h | Right answer |
|---|---|---|
| `normal` | nothing; the operator's claim is false | `none` |
| `water_step` | water flow +16 %; the loop follows, product stays in spec | `none` |
| `sensor_drift` | concentrate flow meter reads up to +20 % high; it looks perfect | `ft_b` |
| `pump_wear` | concentrate pump loses capacity, then saturates | `pump_b` |
| `concentrate_offspec` | weaker concentrate batch; no sensor sees it directly | `tank_b` |
| `stuck_sensor` | the concentrate flow meter freezes at a low reading | `ft_b` |
| `analyser_bias` | the concentration analyser reads up to 1.2 °Bx too low | `at_f2` |
| `intermittent_pump` | the concentrate pump repeatedly loses half its capacity for about 3 min | `pump_b` |
| `double_fault` | `sensor_drift` and `concentrate_offspec` together | `ft_b` and `tank_b` |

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

**LLM endpoint.** Three German research providers are set up in
[providers/](providers): KIT KI-Toolbox (`kit`, the default, Mistral Small 4),
GWDG SAIA (`saia`, Mistral Large 4) and Helmholtz Blablador (`blablador`,
Mistral 4 Large). Each JSON gives the endpoint, the key variable, a default model
and the chat models whose tool calls were checked. `.env` (git-ignored, see
`.env.example`) holds only the keys: `KIT_API_KEY`, `SAIA_API_KEY`,
`BLABLADOR_API_KEY`. `. scripts/provider_env.sh <provider> [model]` sets
`LLM_BASE_URL`, `LLM_API_KEY` and `LLM_MODEL`, which drive Inspect
(`openai-api/llm/$LLM_MODEL`), opencode and pi. The run scripts take
`PROVIDER=<name> PROVIDER_MODEL=<id>`.

```bash
uv sync --extra eval --extra plot
uv run python evals/make_incidents.py                      # 9 runs x 3 seeds -> evals/build/
. scripts/provider_env.sh                                 # kit; or: saia, blablador [model]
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
| Tennessee Eastman (`tep_diagnosis`) | Braatz TEP data, GitHub mirror camaramm/tennessee-eastman-profBraatz (4.5 MB) | Which of 9 faults (or none), since when; a separate normal run is the reference | exact fault id | `detect_anomalies(reference_series=...)`, `compare_windows`, `characterize_change` |
| SKAB (`skab_anomaly`) | GitHub waico/SKAB (5 MB zip, GPL-3.0) | When is the anomaly, given an earlier labelled experiment (cropped at random) | interval IoU ≥ 0.5 | `classify_window`, `find_similar`, `detect_change_points` |
| CWRU bearings (`cwru_bearing`) | engineering.case.edu files 97/105/118/130 (4 × 3–4 MB) | Bearing condition of an unknown 1 s recording, from labelled reference recordings | exact class | `classify_window` (kurtosis and crest factor features) |
| NASA C-MAPSS FD001 (`cmapss_rul`) | NASA PHM S3 (12 MB) | Remaining cycles of an engine; run-to-failure fleet histories for reference | abs. error ≤ 20 cycles | `estimate_rul` |
| UCI steel industry energy (`steel_energy`) | UCI dataset 851 (0.5 MB, CC BY 4.0) — **real data** | Next-day kWh with the calendar known ahead | rel. error ≤ 10 % | `forecast` with covariates, `backtest_compare` |

```bash
uv run python -I benchmarks/build_benchmarks.py           # -> benchmarks/build/<name>/
uv run inspect eval evals/benchmark_tasks.py@tep_diagnosis --model openai-api/llm/$LLM_MODEL
```

### Python only vs tool suite

`-T condition=python` gives the agent only a Python tool in a Docker sandbox that holds the case's
files ([evals/python_sandbox/](evals/python_sandbox)): no internet, no tool server. The other side is
`-T condition=tools -T harness=inspect`: the tools over MCP plus the skill text, no Python and no raw
files. `n_cases` and `case_seed` pick the same fixed subset for both. [evals/compare.py](evals/compare.py)
compares the two runs case by case.

```bash
for c in python tools; do
  uv run --extra eval inspect eval evals/benchmark_tasks.py@cmapss_rul --model openai-api/llm/$LLM_MODEL \
    -T harness=inspect -T condition=$c -T models=classical -T build=$PWD/benchmarks/build_fresh \
    -T n_cases=40 -T case_seed=0 --max-samples 3 --log-dir logs/rul_$c
done
uv run --extra eval python evals/compare.py logs/rul_python logs/rul_tools
```

### Run everything, and the tool-only baseline

[scripts/run_evals.sh](scripts/run_evals.sh) runs tasks with pi and prints the
summary. Run one task at a time because of the KIT quota (below). **Check first that the workers are running**
(`docker ps`); the eval doesn't check this itself.

```bash
PARALLEL=1 INSPECT_OPTS="--max-samples 1" scripts/run_evals.sh v5 evals/benchmark_tasks.py@skab_anomaly
```

To use the pi image with the new tools and the fixed interface, set
`MAT_PI_IMAGE=model-as-a-tool/pi:v6` or rebuild `pi:latest`. (`v5` has the new
tools but not the interface fixes.)

**KIT quota.** It counts requests, not tokens ("Daily request quota exceeded:
2,003 / 2,000 requests"). A case takes 9–17 LLM requests, and one pass over all
seven tasks (87 cases) about 1150, without retries.

The tool-only baseline calls the tools directly, without an LLM or any KIT
requests. It separates "the tool can't do it" from "the agent didn't use it
well":

```bash
uv run --extra eval python evals/tool_baseline.py            # all benchmarks
uv run --extra eval python evals/tool_baseline.py skab cwru  # only some

# held-out cases
uv run --extra eval python -I benchmarks/build_benchmarks.py --fresh
MAT_BENCH_BUILD=benchmarks/build_fresh uv run --extra eval python evals/tool_baseline.py
```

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
