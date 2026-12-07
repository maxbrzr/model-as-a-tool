- examples for different scenarios, based on real / simulated data, that require different tools
- access to many classical model as tools but also variety of foundation model, find free apis? or local deployments
- a good way of evaluating, maybe show how using foundation models or specific tools has advantages over not giving agent any tool

## Story is ahead of the repo (from STORY.md, started 2026-12-03)

The story describes the target. These are the gaps, to work on in parallel. Nothing here is started
unless it says so.

### Tools and models (STORY section 3 and 4)

- [ ] `fill_gaps`: Kalman filter or Gaussian process first, then MOMENT / TSPulse
- [ ] `estimate_quality` (soft sensor): Gaussian process, PLS, gradient boosting, TabPFN
- [ ] `suggest_next_setpoint`: Gaussian process + Bayesian optimisation (PLAN.md), TabPFN
- [ ] SARIMAX and gradient boosting in `forecast`: classical forecasts that can use a plan
- [ ] TabPFN worker for `classify_window`, soft sensor, plan forecasts
- [ ] MOMENT / TSPulse worker: check tasks and quality first (licences are fine: MIT, Apache 2.0)
- [ ] TabPFN: only v2 allows commercial use, 2.5 and 3.5 are non-commercial
- [ ] Timestral: clarify if KIT may use it (no rights above $20 M monthly revenue, the employer counts too)
- [ ] Relation check with a foundation model (Chronos-2 or TiRex-2 with covariates)
- [ ] `estimate_rul`: Gaussian process, Weibull, forecast of the wear curve
- [ ] Sensor drift: CUSUM / EWMA in `check_quality` or `detect_anomalies`
- [ ] More methods: matrix profile, autoencoder, MiniRocket, FFT features, dynamic time warping, Granger causality

### Guiding and constraining the agent (STORY section 4)

- [ ] Tool cards: needs, assumptions, when not to use; the server checks the needs
- [ ] `suggest_tools(question, data)`: names the task, suitable tools and models, with a reason
- [ ] Fixed rules in the harness, e.g. no diagnosis without a sensor check
- [ ] Skill: add the problem → task → tool mapping from STORY section 2 and 4

### Test (STORY section 5)

- [x] Build the Python-only agent (baseline), for the public benchmarks; dosing and forecasting still to do
- [ ] Build the foundation-only agent; rename `models=foundation` to `both`
- [ ] Block raw-data access and Python for the tool agents in pi
- [ ] Same kind of skill for all tool agents, limited to their tools; run with and without it
- [ ] Measure the share of suitable tool choices
- [ ] Stop the eval if a model worker is missing, then rerun steel and C-MAPSS
- [ ] More LLMs, including weaker ones such as SUPSI's Qwen
- [ ] Data from a pilot (WP6–8): ask partners for a problem, the signals and cases with a known cause
- [ ] Against overfitting: split the cases of each dataset into "improve" and "report", and write the split down
- [ ] Against overfitting: choose 1–2 new datasets that nobody uses while improving tools, skill or descriptions; run them only for the final report
- [ ] Fresh C-MAPSS engines before reporting a changed `estimate_rul` (the 80 fresh ones are seen now)
- [ ] Test cases for similarity search (`find_similar` has none of its own)
- [ ] Cases for the planned tasks (gaps, soft sensor, optimisation) and cases that need several tasks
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
- [ ] Python only on the same 40 engines, later (about 1.5 h, about 720 requests). Until then: no claim that tools beat Python
- [ ] Don't tune `estimate_rul` on the fresh cases before the Python run

### Docs

- [ ] README "the harness matters": pi also gets the skill, Inspect's built-in agent doesn't
- [ ] Check the planned models against the literature before they go on a slide
- [ ] Check section 9.8 of the consortium agreement (coding agents), see PLAN.md section 4
