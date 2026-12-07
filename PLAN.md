# Plan: model-as-a-tool (euroFMX WP4, T4.2/T4.3)

What we have, what's missing for each goal in [TODOS.md](TODOS.md), and what to
do next. The README has the overview and the latest benchmark results. The results
quoted here are from runs on 2026-11-30 with
`kit.deepseek-v4-flash` (KIT KI-Toolbox). They're small samples, so read them
as signals, not conclusions.

## Current state (short)

- **Tool server:** 19 tools behind MCP and a CLI (`mat` / `mat call`). Data
  stays on the server, and the agent refers to signals as `dataset/column`.
- **Foundation models:** each runs in its own CPU worker container. The weights
  are cached once in the Docker volume `mat-hf-cache`.
- **Harnesses:**
  - pi is the default. It runs in Docker, one container per eval case, and
    calls the tools with `mat call`.
  - opencode is supported over MCP.
  - Inspect's built-in agent is used for ablations.
- **Evals:** Inspect AI tasks with a tool budget and a forced final report:
  - [evals/dosing_task.py](evals/dosing_task.py): diagnosis
  - [evals/forecast_task.py](evals/forecast_task.py): forecasting and early
    warning
  - [evals/benchmark_tasks.py](evals/benchmark_tasks.py): five public benchmarks
  - [evals/tool_baseline.py](evals/tool_baseline.py): the tools alone, no LLM

---

## 1. Scenarios and data

> TODO: examples for different scenarios, based on real or simulated data, that need different tools.

### Covered

| Scenario | Data | Tools that matter | Where |
|---|---|---|---|
| Root-cause diagnosis in a control loop: normal, water step, sensor drift, pump wear, weak concentrate | dosing simulator | `compare_windows`, `relation_check`, `detect_change_points`, `detect_anomalies` | `evals/dosing_task.py` |
| Next-day energy with a known production plan: weekday, Saturday, maintenance stop | energy simulator | `forecast` (future covariates), `backtest_compare` | `evals/forecast_task.py` (`energy`) |
| Early warning: will the product leave spec within the next hour? | dosing, cut at time *t* | `forecast`, trend checks | `evals/forecast_task.py` (`early`) |
| Few-shot labelling, "it looked like this before" | dosing and energy | `classify_window`, `find_similar` | unit tests only |

### Gaps

- No real or public data; everything comes from two simulators we wrote.
- Scenarios cluster around one plant type. `check_quality`, `classify_window`
  and the GP never decide an eval case.

### Progress (2026-11-30)

- **Public benchmarks:** added. TEP, SKAB, CWRU, C-MAPSS FD001 and UCI steel
  are downloaded and built into 42 blind cases
  (`benchmarks/build_benchmarks.py`, `evals/benchmark_tasks.py`).
- **Simulator cases:** added.
  - Diagnosis: `stuck_sensor` (ft_b), `analyser_bias` (at_f2),
    `intermittent_pump` (pump_b) and `double_fault` (ft_b + tank_b; the scorer
    accepts several elements). The diagnosis eval now has 27 incidents.
  - Early warning: slow pump wear (alert at about 3.6 h when cut at 2.8 h; no
    alert when cut at 2.0 h).
- **Tool fixes found by the benchmarks:**
  - `detect_anomalies(reference_series=...)` compares against a separate normal
    run. The short in-run reference flagged even TEP's normal case.
  - `classify_window` keeps the original sampling rate for long windows.
    Resampling destroyed vibration detail: CWRU went from 5/8 to 8/8.
  - Kurtosis and crest factor features were added.
- **Still open:** a soft-sensor case (sparse lab values), and pilot data.

### Next steps (original list)

1. **Public benchmarks, each forcing a different tool:**

   | Dataset | Task | Tools it exercises |
   |---|---|---|
   | Tennessee Eastman (52 signals, 20+ faults; SUPSI has it prepared) | fault detection and diagnosis | multivariate anomaly detection, `relation_check` at scale |
   | SKAB, CWRU bearings | labelled faults | `classify_window` with operator examples, `find_similar` |
   | NASA C-MAPSS | degradation, remaining useful life | `estimate_rul` (new) |
   | UCI steel-industry energy | real energy series | forecasting tasks on real data |

2. **More simulator cases:**
   - a stuck sensor and a sensor dropout, so `check_quality` decides the answer;
   - sparse lab values (soft sensor), so the GP decides it;
   - two simultaneous faults, an intermittent fault, and early-stage wear.
3. **Pilot data** from WP6–8 through `register_dataset`, as soon as it's
   available. Ground truth comes from past incidents and experts.

---

## 2. Models: classical and foundation

> TODO: access to many classical models and a variety of foundation models; free APIs or local deployment.

### Covered

**Foundation models**, each in its own worker container
([docker/worker.Dockerfile](docker/worker.Dockerfile)):

| Worker | License | Covariates | Embeddings |
|---|---|---|---|
| Chronos-2 | Apache-2.0 | past + known-future | yes |
| TiRex-2 | Apache-2.0 | past + known-future | – |
| Toto 2.0-22m | Apache-2.0 | – | – |
| TimesFM 2.5 | Apache-2.0 | – | – |
| Timestral-28M | Mistral modified MIT (restricted) | past + known-future | – |

- `list_models` shows each license; `MAT_ALLOW_RESTRICTED=0` hides restricted
  models.
- TimesFM 3.0 and Moirai 2.0 are excluded because their licenses are
  non-commercial.

**Classical models:** ETS, naive, seasonal naive, ridge and GP regression,
Hotelling T², isolation forest, robust z-score, PELT change points,
cross-correlation, feature/shape kNN classification and similarity search.

**Free APIs:** none worth using. No team runs a free hosted API, and BigQuery
TimesFM is paid and sends data off-site. Local deployment is the better choice
for plant data.

**Measured** (energy example, 7-day backtest, MASE; lower is better):
- Foundation models 0.40–0.46, seasonal naive 1.67, ETS 2.04.
- Next-day energy on a planned maintenance stop: with the plan as covariate,
  TiRex-2 and Timestral err by +18–34 %; without the plan every model errs by
  more than +120 %.

### Gaps

- **No classical model with covariates**, so the plan comparison lacks a fair
  baseline.
- **No TabPFN**, which is strong for small tabular and few-shot data.
- **No remaining-useful-life or setpoint-optimisation tools.**
- **Only Chronos-2 provides embeddings.**
- **CPU only**, so large checkpoints (Toto 313M/1B, Timestral 209M) are
  impractical.
- **Workers aren't checked for drift** against upstream library releases;
  versions are pinned.

### Next steps

1. **SARIMAX backend:** a classical model with covariates, as the baseline for
   plan-driven forecasts.
2. **TabPFN worker:** the classifier for `classify_window`, plus a small-data
   regression tool.
3. **`estimate_rul`** (GP with a trend kernel, or Weibull) and
   **`suggest_next_setpoint`** (Bayesian optimisation with BoTorch).
4. **GPU workers on a KIT node:** the same images with `MAT_DEVICE=cuda`, and
   `MAT_WORKERS` pointing there. Then add the larger checkpoints.
5. **Embeddings for more workers** where the library supports them; compare
   embedding vs feature methods in `classify_window`.
6. **Multivariate targets:** forecast related signals jointly (Chronos-2,
   Timestral and Toto support it).
7. **TimesFM covariates** through its JAX path, if it turns out to be needed.

---

## 3. Evaluation: do tools and foundation models help?

> TODO: a good way of evaluating; show the advantage of foundation models or specific tools over giving the agent no tools.

### Covered

Two Inspect AI evals with ablation switches, a tool budget with a forced final
report, blind cases (one container or data folder per case, answer key outside),
and per-variant summaries (`evals/summarize.py`).

| Comparison | Result |
|---|---|
| Diagnosis: all tools vs primitives (built-in agent, budget 30) | 7/15 vs 9/15 |
| Diagnosis: pi harness vs built-in agent, same tools | **11/15 vs 7/15**; pi is the only setup that gets "nothing is wrong" right (3/3) |
| Forecasting: foundation vs classical models (pi) | 9/14 vs 9/14. Foundation wins on Saturdays (2/2 vs 1/2); classical wins on maintenance days (2/2 vs 0/2, because the agent reasoned from the plan itself) |
| Early warning, pump wear | 1/4 (foundation) vs 0/4 (classical): nobody forecasts the pump speed against its 100 % limit |

**Conclusion so far:** the eval does **not yet** show a tool or
foundation-model advantage. Four reasons:

1. Too few cases (14–15, one attempt each); ±2 cases is noise.
2. There's no Python-only baseline (SUPSI-style), the closest alternative to our
   tools. We only compared against `primitives`.
3. The cases are too easy for a strong LLM: DeepSeek V4 finds the drifting meter
   from raw values.
4. We measure only accuracy, not cost, tool calls or calibration.

### Next steps

1. **Four conditions**, so the value of each model type is measurable:

   | Condition | What the agent gets |
   |---|---|
   | `python` | raw values plus a Python sandbox; **baseline**, SUPSI-style (to build; reuse the pi Docker setup) |
   | `classical` | all tools, classical models only (exists: `models=classical`) |
   | `foundation_only` | foundation-model methods only: `forecast`, `backtest_compare`, `detect_anomalies(method="forecast_band")`, `find_similar` / `classify_window` with embeddings (to build) |
   | `both` | all tools plus the foundation-model workers (exists, but is called `models=foundation`; rename it) |

   - The three tool conditions share list / describe / view, and get no Python and
     no raw-data access. In pi this isn't enforced yet.
   - Report results per task type: `foundation_only` has no relation check or
     `estimate_rul`, so an overall score alone would mislead.
   - `primitives` (list / describe / view only, exists) stays as an optional cheap
     control: it shows what the shared viewing tools achieve alone.
   - Dropped on 2026-12-03: `no_tools` (data pasted into the prompt). It contradicts
     "references, not arrays", is unrealistic in a plant, and gets too long (a CWRU
     case has 60,000 values). If T4.3 needs a long-context baseline, run it
     separately on a few short cases.

2. **Statistical power:**
   - 5–10 seeds per variant and `--epochs 3`;
   - paired comparisons on the same cases;
   - confidence intervals in `summarize.py`.
3. **Harder cases where the right tool decides the outcome:**
   - real data (section 1);
   - series longer than the context window;
   - multivariate faults;
   - plans with several earlier examples.
4. **More LLMs:** all three KIT models (`kit.deepseek-v4-flash`,
   `kit.mistral-small-4-119b-a8b`, `kit.glm-5.3-flash`). Tools typically help
   weaker models most, as SUPSI's Qwen results suggest.
5. **Report more than accuracy:**
   - tokens and wall time per case;
   - number of tool calls;
   - error size (kWh error, minutes of warning lead time), not just pass/fail;
   - how well the agent's stated confidence matches its accuracy.
6. **Fix the reasoning gaps the traces showed,** as skill hints, and measure
   each separately:
   - "Check model output against the plan; if a planned stop has few earlier
     examples, adjust or explain."
   - "For early warning, forecast the controller output (e.g. pump speed)
     against its limit, not only the quality signal."
   - "Use `water_step`-like reasoning: a change upstream that the loop follows
     is not a fault." (`water_step` is still 0/3 in every setup.)
7. **Agent-as-a-tool:** an `analyze(question, data_refs)` tool that runs a
   small dedicated agent loop in the server. It's a third arm next to plain
   tools and the pi subagent.

**Suggested first step:** the `python` baseline, more seeds, and all three
KIT models on the existing two tasks. The `python` condition still has to be
built; the rest is mostly configuration. It answers the third TODO directly.

---

## 4. Other open items

- **T4.3 symbolic layer:** a `check_constraints(action)` tool over rules (later
  from the plant knowledge graph), optionally enforced by the harness rather
  than left to the LLM.
- **Long-term memory:** past incidents and plant history across sessions
  (T4.2 "Manufacturing Memory Fabric"), e.g. a store of diagnosed incidents
  searchable with `find_similar`.
- **Docker:** the pi image and the five worker images are built and used. The
  standalone tool-server image (`docker/tools.Dockerfile`) and the opencode
  image haven't been built yet, and opencode hasn't been run end to end in a
  container.
- **Plots for vision-capable models:** `plot_series` is excluded for text-only
  models (`-T images=true` re-enables it in the Inspect harness).
- **Consortium:** check the consortium agreement (section 9.8) on using coding
  agents, and agree the repository location (GitLab) with SUPSI.
- **Decision model as a `decide` step (Laya, later, experiment only):** see below.

### Idea: Laya as a decision step (noted 2026-12-02, not started)

[Laya](https://huggingface.co/convaiinnovations/laya) is an open-weight
(Apache 2.0) decision model, 322–421M parameters, that runs locally, also on
CPU. It takes a state (text or JSON) and a question with fixed options, and
returns a probability per option. [Jev](https://typesafe.ai/blog/introducing-system-one-models-and-jev)
is the proprietary counterpart: hosted API only, so plant data would leave the
site. Laya's server offers a Jev-compatible API.

- **Not for raw signals.** Neither model's documentation mentions time series,
  so they don't replace the workers or the embeddings in `classify_window`.
- **Possible place:** after the tools. Tool findings (e.g. from
  `characterize_change`: "XMV10 oscillation, period 11") plus a list of possible
  faults go in, and fault probabilities come out. Low confidence can trigger
  "ask the operator". It would run as its own container, like the model workers.
- **Expected effort:** the model card calls Laya a base to specialise, not a
  zero-shot engine (0.362 against a 0.461 majority baseline on its own
  benchmark). It also ships overconfident. So it needs fine-tuning and
  recalibration, with labelled incidents from the dosing simulator. All
  published numbers are the author's own.
- **Test:** on held-out simulated incidents with the same tool output, compare
  (a) logistic regression or gradient boosting on the numeric features,
  (b) fine-tuned Laya, (c) the LLM agent on a subset. Add Laya only if it
  clearly beats (a). Its likely advantage is fault lists or descriptions that
  change from plant to plant.
- **Done first (2026-12-02):** the SKAB recipe and the `characterize_change`
  rules were checked on fresh cases; results are in the README.
