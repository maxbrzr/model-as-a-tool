- examples for different scenarios, based on real / simulated data, that require different tools
- access to many classical model as tools but also variety of foundation model, find free apis? or local deployments
- a good way of evaluating, maybe show how using foundation models or specific tools has advantages over not giving agent any tool

## Story is ahead of the repo (from STORY.md, started 2026-12-03)

The story describes the target. These are the gaps, to work on in parallel. Nothing here is started
unless it says so.

### Tools and models (STORY section 3 and 4)

- [x] `fill_gaps`: Kalman smoother and gradient boosting from related signals (2026-12-09, tests on synthetic data)
- [x] `fill_gaps` with MOMENT / TSPulse and a Gaussian process (2026-12-09; on a smooth wave both foundation models are worse than the line)
- [x] `estimate_quality` (soft sensor): ridge, PLS, Gaussian process, gradient boosting (2026-12-09, tests on synthetic data)
- [x] `estimate_quality` with TabPFN (2026-12-09)
- [x] `suggest_next_setpoint`: Gaussian process + expected improvement, constraints, batches (2026-12-09, tests on synthetic data)
- [x] `suggest_next_setpoint` with TabPFN (2026-12-09; slow on CPU)
- [x] SARIMAX and gradient boosting in `forecast`: classical forecasts that can use a plan (2026-12-09)
- [x] TabPFN worker for `classify_window`, soft sensor, plan forecasts (2026-12-09)
- [x] MOMENT / TSPulse workers: reconstruction and embeddings (2026-12-09); no zero-shot forecasts
- [x] TabPFN: only v2 allows commercial use: pinned `tabpfn==2.0.9`; show "Built with PriorLabs-TabPFN" in a product
- [ ] Timestral: clarify if KIT may use it (no rights above $20 M monthly revenue, the employer counts too)
- [x] Relation check with a foundation model (Chronos-2 or TiRex-2 with covariates) (2026-12-09)
- [x] `estimate_rul`: Gaussian process, Weibull, forecast of the wear curve as `extra` (2026-12-09; none beats the regression on FD003)
- [x] Sensor drift: CUSUM / EWMA in `check_quality` and `detect_anomalies` (2026-12-09)
- [x] More methods: matrix profile, autoencoder, MiniRocket, FFT features, dynamic time warping, Granger causality (2026-12-09)
- [ ] Rebuild the tools image and give the new methods test cases; then offer them in the evals
- [ ] Check the methods' claims against the literature before they go on a slide (MiniRocket is our own numpy version)

### Guiding and constraining the agent (STORY section 4)

- [ ] Tool cards: needs, assumptions, when not to use; the server checks the needs
- [ ] `suggest_tools(question, data)`: names the task, suitable tools and models, with a reason
- [ ] Fixed rules in the harness, e.g. no diagnosis without a sensor check
- [ ] Skill: add the problem → task → tool mapping from STORY section 2 and 4

### Test (STORY section 5)

- [x] Build the Python-only agent (baseline), for the public benchmarks; dosing and forecasting still to do
- [ ] Build the foundation-only agent; rename `models=foundation` to `both`
- [x] Block raw-data access for the tool agents in pi (rule in AGENTS.md and the skill: 0 of 94 skipped the tools)
- [ ] pi: put the tool list in AGENTS.md, so it stops guessing tool names (FD003 43/94 vs 58/94 with Inspect)
- [ ] Same kind of skill for all tool agents, limited to their tools; run with and without it
- [ ] Measure the share of suitable tool choices
- [ ] Stop the eval if a model worker is missing, then rerun steel and C-MAPSS
- [ ] More LLMs, including weaker ones such as SUPSI's Qwen
- [ ] Data from a pilot (WP6–8): ask partners for a problem, the signals and cases with a known cause
- [ ] Against overfitting: split the cases of each dataset into "improve" and "report", and write the split down
- [ ] Against overfitting: choose 1–2 new datasets that nobody uses while improving tools, skill or descriptions; run them only for the final report
- [ ] Fresh C-MAPSS engines before reporting a changed `estimate_rul` (the 80 fresh ones are seen now)
- [ ] Test cases for similarity search (`find_similar` has none of its own)
- [ ] Cases for the new tasks (gaps, soft sensor, optimisation; tools built 2026-12-09) and cases that need several tasks; then offer the three tools in the evals
- [ ] Combine with SUPSI's plant graph

### First experiment for the talk: Python only vs tool suite

Question: does the agent estimate remaining life better with our tools than with its own Python?
Fixed before the run: 40 of the 80 fresh C-MAPSS cases (random, seed noted), same LLM, same harness
(Inspect), same budget of 30 tool calls, one attempt per case. Report cases right (within 20 cycles)
and mean error, pairwise per case, plus tokens. Report the result whichever way it goes.

- [x] Python-only condition in `evals/benchmark_tasks.py` (`-T condition=python`): Inspect's `python` tool in a Docker sandbox with only the case data, no internet, with pandas, numpy, scipy, scikit-learn
- [x] Own instructions for it (the current ones tell the agent to use the tool server)
- [x] Tool condition (`-T condition=tools -T harness=inspect`): Inspect harness over MCP, no Python, no raw data, skill text in the prompt, `models=classical`
- [x] Fixed random subset of the fresh cases (`-T n_cases=40 -T case_seed=0`)
- [x] `evals/compare.py`: pairwise comparison, mean error, confidence interval, tokens
- [x] Smoke test on 2 default cases (not counted, `estimate_rul` was tuned on these): both agents ran without errors. Python only 1/2, 18 calls per case; tools 2/2, 2 calls per case. Expect about 900 LLM requests for the 40 cases
- [x] Tool agent on the 40 fixed engines (decided 2026-12-03, before any result: run this part now, for the talk): 22/40, mean error 24, 138 LLM requests, log in `logs/rul_tools`
- [x] Same tool run with Mistral Small 4 (KIT, 2026-12-07): 22/40, the same 22 engines, mean error 24, log in `logs/rul_tools_mistral`
- [x] `estimate_rul` recommends the regression estimate (2026-12-08), chosen on training-engine dev cases (`scripts/rul_dev.py`): 57–60 % instead of 52–53 %. Not yet measured on benchmark cases
- [x] Report the changed `estimate_rul` on unseen data: C-MAPSS FD003, 94 engines (2026-12-08). Agent (Mistral) 56/94; tool alone 58/94, old tool 48/94, pandas 41/94, mean life 29/94. FD003 is now seen too
- [ ] Python only on the 94 FD003 engines (same harness and LLM)
- [ ] For healthy engines, answer with a lower bound ("at least ~cap cycles") instead of one number
- [ ] Python only on the same 40 engines, later (about 1.5 h, about 720 requests). Until then: no claim that tools beat Python
- [ ] Don't tune `estimate_rul` on the fresh cases before the Python run

### From the agent vs tools-alone run (2026-12-08, README)

- [x] `forecast`: return totals over the horizon (`over_horizon`), skill line for totals. Steel with foundation models: 4/60 → 16/60 (2026-12-08)
- [x] CWRU: skill and tool descriptions send labelled-condition questions to `classify_window`: 26/40 → 38/40 (2026-12-08)
- [ ] Steel: get the agent to pass the calendar as `future_covariates` (27/60 cases did); tools alone with it 20/60
- [ ] Steel: separate the effect of the total from the foundation models (classical run with the fix)
- [ ] SKAB: put the signal-picking recipe in the skill (agent 10/21, recipe 13/21)
- [x] TEP: fault log (`history`) in every case, `classify_window` takes examples from another dataset: tools alone 10/10 default, 7/10 fresh (agent 3/10 without the log) (2026-12-08)
- [x] TEP: agent run with the fault log: 5/10 (tools alone 7/10) (2026-12-09)
- [ ] Dosing: agent 7/27; it blames a component in 6 of 7 runs without a fault and mixes up `ft_b` and `pump_b`
- [ ] After changes: rerun on new cases, these fresh ones are seen now

### From classical vs foundation, tools alone (2026-12-08, README)

- [ ] Tell the agent when foundation models help: embeddings for `classify_window`, calendar covariates for `forecast`; not `forecast_band` for anomaly intervals
- [ ] `forecast_band`: compare against a normal reference (or say in its description that it only catches jumps)
- [x] Agent with foundation models on all seven tasks (2026-12-09, README)

### Docs

- [ ] README "the harness matters": pi also gets the skill, Inspect's built-in agent doesn't
- [ ] Check the planned models against the literature before they go on a slide
- [ ] Check section 9.8 of the consortium agreement (coding agents), see PLAN.md section 4
