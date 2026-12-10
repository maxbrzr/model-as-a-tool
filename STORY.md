# STORY: notes for the slides

Sections 1–6 are the talk, the appendices are for questions. "p. N" means a page in
`pdfs/Building and Evaluating Fault Diagnosis Agents.pdf` (SUPSI's talk).

**The story describes where we want to go, so it is ahead of the code.** ✅ = built, ○ = planned.
What the repo still needs is collected in [TODOS.md](TODOS.md).

**In one sentence:** we analysed which time-series problems come up in manufacturing, which tasks
they involve and which models fit each task, designed a tool suite from that, built it as an MCP
server, and will now test whether it helps an agent.

```
 Problems  ──►  Tasks  ──►  Models  ──►  Tool suite  ──►  MCP server  ──►  Test with agents
 section 2      section 2   section 3    section 4        section 4        section 5
 └──────────────── analysis ──────────────────────┘       └─ built ─┘      └─ next ─┘
```

---

## 1. Starting point and idea

SUPSI built an LLM agent that looks for the cause when bottles fail the sugar check on a syrup dosing
line. It can query a model of the plant, read signals and run its own Python (p. 11). They name
time-series models as tools as an open point (p. 15). **That is where we come in.**

**Why it matters, in one case (p. 9, p. 25):** the syrup flow meter reads too high, so the
controller slows the pump until the meter looks right again. The meter seems perfect, but the drink
is too weak. Neither of the two local LLMs found this in three attempts each. What was missing is
one check: *does the meter still fit the pump speed?* A simple model can do that.

**Our idea:** the LLM understands the question, picks the tools and explains the answer. Models do
the calculations on the sensor data. This gives the agent better tools and guides it to sound, tested
methods, instead of writing new analysis code each time.

## 2. Analysis, step 1: problems and tasks

The dosing line is a good example, but it is **one specific problem** that mainly needs three tasks:
sensor check, change detection and relation check. Tools built only for it would have no forecasting
and no remaining-life estimation, for example. So we asked **which other problems come up in
manufacturing, and which tasks they involve**. This fits SUPSI's outlook: they call it a toy example
and want to move on to harder cases, real plants and other tasks (p. 15, p. 21).

| Problem in the plant | Time-series tasks involved |
|---|---|
| **The product is out of spec. Why?** (SUPSI's dosing line) | sensor check, change detection, relation check |
| A sensor may be wrong | sensor check, relation check |
| Sensor data has gaps | filling gaps |
| A machine behaves strangely | anomaly detection, change detection |
| We see a fault pattern. Is it a known one? | classification, similarity search |
| When will this machine fail? | remaining-life estimation |
| Will quality leave its limits soon? | forecasting (early warning) |
| How much energy will we need tomorrow? | forecasting with a known plan |
| Quality is only measured rarely in the lab | soft sensor (estimate it from other signals) |
| Which machine setting should we try next? | optimisation |

### The tasks explained

| Task | What it means | Goes in → comes out | Example |
|---|---|---|---|
| **Sensor check** | Is the data itself usable? A broken sensor can look like a broken machine, so this comes first. | one signal → list of gaps, frozen values, spikes, values out of range | The syrup flow meter shows exactly the same low value for hours. → "Frozen since 1:00. Don't trust it." |
| **Filling gaps** ✅ | Estimate missing values from the values around them or from other signals. | signal with holes → complete signal, marked as estimated | A sensor was offline for ten minutes.* → "The temperature was probably around 60 °C." |
| **Anomaly detection** | Is the data different from normal? Needs data from normal operation to compare with. It doesn't say what the cause is. | normal data + current data → unusual periods, with a score | A chemical plant with 52 signals, compared with a normal run. → "Yes, unusual since about hour 8." |
| **Change detection** | When did a signal start to behave differently, and how: a jump, a slow drift, more noise? | one signal → times and kind of change | On a lab pump rig, a valve is closed for a few minutes. → "Flow drops at 13:25, recovers at 13:31." (true: 13:24:38 to 13:31:38) |
| **Relation check** | Signals in a plant depend on each other. Learn the normal relation, then check whether it still holds. This finds faults that no single signal shows. | one signal + the signals that drive it → "fits" or "doesn't fit since ..." | The pump slowed from 50 % to 42 %, but the flow meter shows the same flow. → "They stopped matching shortly after 1:00." The agent concludes that the meter reads too high. |
| **Classification** | Which known type is this? Needs labelled examples of each type. | new recording + labelled examples → a label, or "unknown" | A new vibration recording of a bearing, plus one labelled recording per condition. → "Outer ring damage." |
| **Similarity search** | Where did the data look like this before? Needs no labels, only one example period. | one period + history → the most similar periods | "It looked like this last Tuesday."* → "Also on 3 March and 12 May." The agent can then look up what happened there. |
| **Remaining-life estimation** | How long until a machine fails? Needs histories of similar machines that already failed. | this machine's data + failed machines → time left | A jet engine has run 203 cycles, and we have the histories of six that failed. → "About N cycles left." (true: 7) |
| **Forecasting** | How will a signal continue? A good forecast gives a range, not only one value. With a **known plan** (shifts, maintenance), it can use what is already fixed for the future. | history, optionally a plan → future values with a range | A maintenance stop is planned for tomorrow. → "About X kWh, likely between Y and Z." |
| **Soft sensor** ✅ | Estimate a value that is hard or slow to measure from signals that are measured all the time. | process signals + a few lab values → estimated lab value now | Sugar is only measured in the lab once per shift.* → "Right now it is probably 10.7 °Bx." |
| **Optimisation** ✅ | Suggest the next setting to try, when each trial is expensive. | settings tried so far + results → next setting | Which oven temperature gives the least scrap?* → "Try 182 °C next." |

○ = not built yet. \* = invented for illustration; the other examples come from our test cases ([Appendix A](#appendix-a-the-datasets)).
Answers show what the agent should be able to say; X, Y, Z and N are placeholders. The change and
relation examples use numbers from real agent runs.

**Four tasks that are easily mixed up**, shown on the dosing line when the flow meter reads too high:

| Task | What it asks here | What it finds |
|---|---|---|
| Sensor check | Does the flow meter show gaps, frozen values or spikes? | nothing, the meter looks fine |
| Anomaly detection | Is anything different from normal? | yes: the pump is slower and the drink is weaker |
| Change detection | Since when? | shortly after 1:00 |
| Relation check | Does the meter still fit the pump speed? | no, and **this is the decisive clue** |

This also shows why one problem needs several tasks: each answers only one part of "why?".
Checked on our own dosing data with the tools alone, no agent. The relation check warned that its
normal relation is weak (R² 0.16), because the pump hardly varies in normal operation.

## 3. Analysis, step 2: models for each task

✅ = built, ○ = planned, – = we see no clear role.

| Task | Classical models and methods | Foundation models |
|---|---|---|
| Sensor check | ✅ rules (gaps, frozen values, spikes, range) · ✅ control charts (CUSUM, EWMA) for slow sensor drift | ✅ reconstruct the signal and compare (MOMENT, TSPulse) |
| Filling gaps | ✅ Kalman filter, Gaussian process, gradient boosting from related signals | ✅ MOMENT, TSPulse |
| Anomaly detection | ✅ z-score, Hotelling T², isolation forest, control charts, matrix profile, autoencoder | ✅ forecast band (any forecasting model below), MOMENT, TSPulse |
| Change detection | ✅ PELT (when), pattern rules (how) | – |
| Relation check | ✅ ridge regression, Gaussian process, cross-correlation, Granger causality | ✅ Chronos-2 or TiRex-2: predict a signal from the ones that drive it, then compare |
| Classification | ✅ k-nearest neighbours on features or FFT features, MiniRocket | ✅ k-nearest neighbours on Chronos-2, MOMENT or TSPulse embeddings, TabPFN on features |
| Similarity search | ✅ comparison of features or shape (the matrix-profile distance), dynamic time warping | ✅ Chronos-2, MOMENT and TSPulse embeddings |
| Remaining-life estimation | ✅ ridge regression + similarity to failed machines, Gaussian process, Weibull | ✅ forecast the wear curve up to the failure limit (weak on C-MAPSS) |
| Forecasting | ✅ ETS, seasonal naive, naive, SARIMAX | ✅ Chronos-2, TiRex-2, Toto 2, TimesFM 2.5, Timestral |
| Forecasting with a known plan | ✅ SARIMAX, gradient boosting | ✅ Chronos-2, TiRex-2, Timestral, TabPFN |
| Soft sensor | ✅ Gaussian process, PLS, gradient boosting, ridge | ✅ TabPFN |
| Optimisation | ✅ Gaussian process + Bayesian optimisation | ✅ TabPFN instead of the Gaussian process |

**What the table shows:** no single model type covers everything, so the suite needs both. Foundation
models are the natural choice for forecasting, and newer ones also aim at gaps, anomalies and
classification. Classical models stay strong where the reason must be clear: relations, changes and
sensor checks. Almost every task has a candidate of both types, so **we can compare them task by
task**. Each model is explained in [Appendix C](#appendix-c-what-each-model-does).

## 4. Tool suite and MCP server

Each task becomes one or more tools. The agent picks the tool, and the models sit behind it.

| Task | Tool | What we tell the agent: use it when ... |
|---|---|---|
| Sensor check | `check_quality` | before trusting a signal, because a sensor fault can look like a process fault |
| Anomaly detection | `detect_anomalies` | you ask whether something is abnormal, and since when |
| Change detection | `detect_change_points` | you need the time of a change, or suspect slow drift or wear |
| | `compare_windows` | you want to know what changed between normal and now |
| | `characterize_change` | similar faults must be told apart by *how* the signals changed |
| Relation check | `relation_check` | each signal looks normal alone, but one may be lying |
| | `lagged_correlation` | you want to know which signal moves first |
| Classification | `classify_window` | the operator has labelled a few example periods |
| Similarity search | `find_similar` | the operator says "it looked like this last Tuesday" |
| Remaining-life estimation | `estimate_rul` | histories of similar machines that failed exist |
| Forecasting | `backtest_compare` | before trusting a forecast on a new signal, to see which model works best |
| | `forecast` | you ask what happens next or whether a limit will be crossed; add the plan if there is one |
| Filling gaps | `fill_gaps` ✅ | a signal has holes and another tool needs complete data |
| Soft sensor | `estimate_quality` ✅ | a value is only measured rarely, but you need it now |
| Optimisation | `suggest_next_setpoint` ✅ | each trial is expensive and you want the most promising next one |
| Helpers: look at data, load data, list models | 7 tools, e.g. `view_series`, `list_models` | |

### How does the agent know which tool fits?

The LLM chooses. We don't hard-code "this problem → this tool", but we guide the choice, from loose to strict:

| Step | What the agent gets | Example |
|---|---|---|
| **1. Tool descriptions** (part of the MCP server; pi looks them up with a command) | each tool says what it does, when to use it, and which arguments it needs | `relation_check`: "A broken relation points at a faulty sensor, actuator or a hidden cause even when each signal looks normal on its own" |
| **2. A skill** (a short guide the agent reads first) | a table "which tool for which question", like the one above, and a diagnosis order: check the claim → find when it started → check the signals upstream → rule out sensor faults → report with numbers | the question "Which signal is lying?" leads to `relation_check` |
| **3. Choosing the model inside a tool** | sensible defaults; `list_models` shows what is available and which models can use a plan; `backtest_compare` compares them on past data | there is a maintenance plan → pick a model that can use it |
| **4. Feedback from the tools** | results contain hints and warnings; a call with wrong arguments is rejected with the correct usage | "warning: weak fit on reference" → don't rely on this result alone |
| **5. Tool cards** ○ | for each tool and model: what it needs, what it assumes, when not to use it. The server checks the needs before it runs | `estimate_rul` without histories of failed machines → refused, with a better suggestion |
| **6. A tool that suggests tools** ○ | the agent describes its question and data, `suggest_tools` names the task and the suitable tools and models, with a reason | "product out of spec, 4 signals, 4 hours" → sensor check, change detection, relation check |
| **7. Fixed rules** ○ | the harness enforces what must not be skipped; the agent can't talk its way around it | no diagnosis without a sensor check; no forecast without a comparison on past data |

**On the lying flow meter:** the operator asks why the drink is too weak. The skill says to check the
claim first. In our example run the agent did that with `check_quality` (the sugar content really is
too low), then used `compare_windows` (the pump slowed, the meter didn't change). "A signal may be lying" leads to
`relation_check`, which shows that the two no longer fit.

**Steps 1 to 4 and 6 are guidance, steps 5 and 7 are constraints.** With guidance alone, the agent can still
pick a wrong tool. The constraints are how we want to *ensure* a sound approach. They connect to SUPSI's
open point "framed autonomy" (p. 15). In the test we measure how often the agent picks a suitable tool.

### The MCP server

```
 Operator  ──question──►  LLM agent  ──"check FT_B against pump speed"──►  Toolbox (MCP server)
                              ▲                                              ├─ classical models
 Operator  ◄──answer────      └──────────── short result ────────────────    └─ foundation models
```

We put the tools behind an **MCP server**, a standard way to offer tools to an agent. SUPSI use MCP
too, so the two approaches can be combined. The agent names a signal and gets a short result back, not
thousands of raw values. All models run locally, and each foundation model has its own container.

## 5. How we will test it

**The question:** does an agent solve more troubleshooting tasks with our tools than without? For almost
every task we built, we have at least one dataset where the right answer is known (similarity search has no
test case of its own yet). Like at SUPSI, the agent
never sees the answer, and we score it afterwards.

| Dataset | In plain words | Real or simulated | Task |
|---|---|---|---|
| Dosing line | mixing water and syrup | our simulation | relation check, sensor check, change detection |
| Dosing line, early warning | the same line, cut off at some point | our simulation | forecasting |
| Tennessee Eastman | a chemical plant | public simulation | anomaly and change detection |
| SKAB | a small water pump circuit in a lab | real test rig | anomaly and change detection |
| CWRU | a motor with damaged bearings in a lab | real test rig | classification |
| C-MAPSS | jet engines wearing out | public simulation (NASA) | remaining-life estimation |
| Steel plant | electricity use of a steel plant | **real plant** | forecasting |
| Machine energy | electricity use of one machine | our simulation | forecasting with a known plan |

**Many datasets are better than one**, because together they cover many kinds of problems and tasks. This
is a good start, but most of the data is simulated or from a lab. **The goal is data from a pilot:** real
signals, real faults and real operator questions, ideally with known causes.

Details are in [Appendix A](#appendix-a-the-datasets), and the models we expect to work best in
[Appendix B](#appendix-b-which-model-for-which-dataset). We give the same tasks to four agents:

| Agent | What it can do | What it tells us |
|---|---|---|
| 1. Python only | read the data and write its own analysis, similar to SUPSI's setup | **the baseline** |
| 2. Classical tools | our tools with classical models | do ready-made classical tools beat self-written analysis? |
| 3. Foundation models | our tools with foundation models | how far do foundation models get alone? |
| 4. Both | all our tools | is the combination better than either one? |

Agents 2 to 4 can also list and view signals, but can't write their own Python. We don't paste raw data
into a prompt: nobody would do that in a plant, and one bearing case alone has 60,000 values. We
expect agent 3 to do well on forecasting. For relations and remaining life it needs the planned ○ tools. So the
interesting result is **which kind of tool helps with which kind of task**, not only who wins overall.

**Planned extensions of the test** ○

| What | Why |
|---|---|
| with and without the guidance (skill, tool cards, rules) | does guiding the agent help, apart from the tools? |
| share of suitable tool choices, not only right answers | shows whether the agent reasons well or just gets lucky |
| strong and weak LLMs | we expect weaker LLMs to gain most from tools |
| data for the planned tasks: holes cut into existing signals (gaps), rarely measured values in Tennessee Eastman (soft sensor), our dosing simulator (optimisation) | every task in section 2 should be tested |
| combined cases that need several tasks in a row | closest to real troubleshooting |

## 6. Where we are and what comes next

| Step | Status |
|---|---|
| Problems, tasks and models analysed | done, keeps growing |
| First version of the tool suite as an MCP server (22 tools) | done for everything marked ✅ |
| Planned models, tools and constraints (○) | in parallel, see [TODOS.md](TODOS.md) |
| Datasets prepared | done |
| First trial runs with an agent | done, small |
| First agent result with the tool suite (remaining life, 40 engines) | done |
| Improved remaining-life tool, checked on 94 unseen engines (FD003) with Mistral Small 4 | done |
| Python-only baseline on the same engines, then all four agents | **next** |
| Weaker and different LLMs, e.g. SUPSI's Qwen | next |
| Combination with SUPSI's plant model | later |
| Real data from the pilots | later |

**What to say about the status:** "A large part of the tool suite is built: 9 of the 12 tasks in section 3
have at least one working tool. We keep extending and improving it in a loop: run agents on the
datasets, see where they fail, improve the tools, run again."

**The loop has already happened once** (good to show): we ran the agent, then replayed and inspected its
calls. About one in six calls failed, mainly because the agent couldn't see the arguments. After the
fix, rejected calls in the replayed logs fell from 190 to 93 of 1123, and silently misread ones from 17 to 0.
Since then two tools were added, `estimate_rul` and `characterize_change`. An agent has used the first one (see below), not yet the second.

**We must not overfit to our own tests.** If we improve the tools on the same tasks we report, we only get good
at those tasks. So we need both a big suite and held-out data:

| Safeguard | What it shows | Status |
|---|---|---|
| Many datasets | a change helps across tasks, not only on one | in place, keeps growing |
| Held-out cases | it works on new cases of the same kind | done for `estimate_rul`; once seen, cases are used up and we need fresh ones |
| Held-out datasets | it works on a plant we never looked at | ○ planned, pilot data is the best final test |

This also applies to the skill text and the tool descriptions, not only to the models.

**First agent result (2026-12-03):** remaining life on 40 fresh engines, drawn at random beforehand, right if at
most 20 cycles off. Agent with our classical tools **22/40** (mean error 24 cycles), hand-written pandas method 16/40 (34), mean
fleet life 13/40 (33), all on the same engines. The agent called `estimate_rul` in all 40 cases and passed
its number on; about 12 s, 2 tool calls and 26,000 tokens per engine. Weak spot: 3/9 for engines with more than
100 cycles left. **The Python-only baseline is still open**, so this is **not** "tools beat a Python agent". Tools
alone on all 80 fresh engines: 44/80, against 36/80 and 28/80.

**Combining with SUPSI:** their plant model knows *which* signals belong together, and our tools check
*whether* they still do. **About results, say:** "The agent picks the right tool and beats simple
rules on one task. Whether tools beat an agent with its own Python is what we test next."

---

## Slides

The deck is `slides/time_series_tools.pptx`, built by `slides/make_slides.py` on the KIT template (rerunning it overwrites manual edits).

1. Title slide (KIT template)
2. SUPSI's agent, the flow meter case and the open point we take on (section 1)
3. Problems and tasks (section 2)
4. The tasks explained (section 2)
5. Time-series foundation models and their licences
6. Classical and foundation models per task (section 3)
7. The tools and when to use them (section 4)
8. Why predefined tools, and how we steer the agent (section 4)
9. MCP server, the four agents, how we score (sections 4 and 5)
10. Datasets, and pilot data as the goal (section 5)
11. First agent result (section 6)
12. What running agents teaches us (section 6)
13. Where we are, what comes next, combining with SUPSI (section 6)

## Keep in mind when speaking

- **Don't say the tools are better.** In our one small comparison with a basic viewing setup they weren't (7 of 15 against 9 of 15).
- **Don't say we solved SUPSI's flow meter case.** On our own version the agent also found it without the model tools, and we used a different LLM. In SUPSI's test, Claude Opus found it too, in its single attempt.
- **Say "guide" for today and "ensure" for the plan.** Nothing forces the agent to use the right tool yet; tool cards and fixed rules are planned.
- **Say "planned" for everything marked ○.** The story may be ahead of the code, as long as the audience can tell which is which.
- **Not every agent setup gets the skill.** pi does, and it opened the skill in all 27 cases of the last dosing run. Inspect's built-in agent only gets a task prompt and the tool descriptions. So the difference between them (11 of 15 against 7 of 15) may come partly from the skill, not only from the harness.
- **SUPSI do use tools**, just no time-series models.
- **Say "real and simulated data".** Only the steel data comes from a real plant.

All results are in the [README](README.md).

## For you to answer

- [ ] How did you find the problems and models: literature, pilots, experience? This question will come.
- [ ] The ○ models come from `notes/` (looks AI-generated), PLAN.md and Claude's general knowledge. Check them, with licences, before presenting them as your own review. This goes first for MOMENT and TSPulse.
- [ ] How long is the talk, and does the audience already know SUPSI's work?
- [ ] Is section 9.8 of the consortium agreement (coding agents) cleared? It is open in [PLAN.md](PLAN.md), section 4.

---

## Appendix A: the datasets

| Dataset | What it is and what is measured | What goes wrong | What the agent is asked | Right answer |
|---|---|---|---|---|
| **Dosing line** (our simulation, modelled on SUPSI's) | Water and syrup are mixed 5 to 1, and a controller adjusts the syrup pump. Water flow, syrup flow, pump speed, sugar content. | drifting or frozen flow meter, worn pump, weak syrup, or nothing | "Product from the filler is failing the concentration check. Why?" Early warning: "Will it be too weak within the next hour?" | the faulty part or "none"; early warning: yes/no and the time |
| **Tennessee Eastman** (public simulation) | A chemical plant: gases react, and the liquid product is separated and cleaned. 52 signals. Standard benchmark, also on SUPSI's list (p. 21). | warmer cooling water, a lost feed, a sticking valve, and others | "Is a fault active, which one, and since when?" With 9 faults plus "none" to choose from, and a normal run to compare | the right entry from the list |
| **SKAB** (Skoltech Anomaly Benchmark, real test rig) | An electric pump moves water around a closed circuit in a lab. 8 signals per second, such as vibration, current, pressure, flow. | caused on purpose, e.g. a closed valve or an unbalanced rotor | "When does the anomaly occur?" With an earlier experiment where it is marked, and a normal run | start and end, with enough overlap |
| **CWRU** (Case Western Reserve University, real test rig) | A motor whose shaft turns in a ball bearing. Vibration, 12,000 values per second. | bearings damaged on purpose: inner ring, outer ring or ball | "Which condition does this recording show?" With one labelled recording of each | normal, inner ring, outer ring or ball |
| **C-MAPSS** (NASA, public simulation) | Jet engines that start healthy and wear out until they fail. 21 sensor values per cycle (roughly one flight). | the high-pressure compressor slowly wears out | "How many more cycles until this engine fails?" With the histories of six failed engines | at most 20 cycles off |
| **Steel plant** (real plant, South Korea) | Energy use every 15 minutes, four weeks of history. Weekdays are known ahead, there is no production plan. | nothing, it is a forecasting task | "How much energy will the plant use tomorrow?" | at most 10 % off |
| **Machine energy** (our simulation) | Power of one machine every hour, plus the production plan for the next two days. | nothing, but tomorrow may be a Saturday or a maintenance stop | "How much energy will the machine use tomorrow?" | at most 10 % off |

## Appendix B: which model for which dataset

Our expectation before the full comparison, not a result. **Bold** = the type we expect to decide the
task, with the tool in brackets.

| Dataset | Classical | Foundation model | Why |
|---|---|---|---|
| Dosing line: which part? | **ridge regression**, or Gaussian process (`relation_check`); PELT (`detect_change_points`); rules for frozen sensors (`check_quality`) | Chronos-2 forecast band (`detect_anomalies`) | the clue is how two signals relate |
| Dosing line: too weak within the hour? | ETS (`forecast`) | **TiRex-2**, then Toto 2 (`forecast`) | an alarm needs reliable uncertainty bands |
| Tennessee Eastman | **Hotelling T²** (`detect_anomalies`) to find the fault; **pattern rules** (`characterize_change`) to tell faults apart | forecast band, one signal at a time | 52 signals have to be checked together |
| SKAB | **PELT** (`detect_change_points`); **z-score** on level or spread (`detect_anomalies`) | Chronos-2 forecast band (`detect_anomalies`) | find start and end of a change |
| CWRU | **k-nearest neighbours on vibration features** (`classify_window`) | k-nearest neighbours on Chronos-2 embeddings (same tool) | only one labelled example per condition |
| C-MAPSS | **ridge regression + similarity to failed engines** (`estimate_rul`) | none | learns from engines that already failed |
| Steel plant | same weekday last week (seasonal naive), ETS (`forecast`) | **Chronos-2, TiRex-2 or Timestral** (`forecast`) | weekly pattern, and the calendar is known ahead |
| Machine energy | seasonal naive, ETS (`forecast`) | **TiRex-2 or Timestral**, then Chronos-2 (`forecast`) | these can use the production plan; our classical forecasters can't |

The foundation model picks come from our own tests on synthetic energy data (README) and may differ on
other data, so `backtest_compare` should check them each time. If the agent doesn't choose, the tool
takes Chronos-2. **In short:** classical models for *what is wrong*, foundation models for *what comes
next*. The test in section 5 shows whether this is true.

## Appendix C: what each model does

| Model | Idea | Example | Limit |
|---|---|---|---|
| **Ridge regression** (relations) | learns from normal operation how to calculate one signal from others, as a weighted sum; small weights keep it stable | "At this pump speed, the meter normally shows this flow." The pump slows, the meter doesn't react: flag | straight-line relations only; says something doesn't fit, not which signal is wrong |
| **Gaussian process** (relations) | the same, but for curved relations, and it says how sure it is | a pump whose flow levels off at high speed | slow on large data, so we use a sample of a few hundred points |
| **Cross-correlation** (relations) | shifts one signal in time against another and finds the best match | the valve moves, the temperature follows 5 minutes later* | shows timing, not cause |
| **Z-score** (anomalies) | how far is a value from its normal average, in normal fluctuations? Default alarm at 4 | normal is 60 ± 1 °C; 66 °C has a z-score of 6* | each signal alone; harmless drift triggers it too |
| **Hotelling T²** (anomalies) | one score for many signals, knowing which normally move together | pump speed up and flow down: each is in range, the combination is not | says that something is wrong, not which fault |
| **Isolation forest** (anomalies) | splits the data at random; unusual points end up alone quickly | a combination of settings that hardly ever occurred | harder to explain than T² |
| **PELT** (changes) | cuts a signal into even sections; each cut costs something, so it only cuts where the change is clear | SKAB: flow drops at 13:25, recovers at 13:31 | a slow drift has no clear cut |
| **Pattern rules** (changes) | fixed rules that sort a change into step, drift, more noise, oscillation or sticking | Tennessee Eastman: three cooling water faults give a step, more noise and an oscillation in the same valve signal | one signal's pattern doesn't name the fault |
| **Sensor rules** (sensor check) | fixed rules for gaps, frozen values, spikes and range | the syrup meter shows exactly 0.17 from 1:00 on | a slowly drifting sensor looks fine |
| **k-nearest neighbours** (classification) | describes short pieces of a recording by a few numbers; each piece gets the label of the most similar known pieces, and the majority wins | a damaged bearing makes short hits, so the vibration gets "spikier" | only as good as the examples and numbers; can answer "unknown" |
| **Embeddings** (classification, similarity) | a foundation model (Chronos-2) turns the recording into numbers itself | same bearing case, without choosing the numbers by hand | hard to explain |
| **Remaining-life estimate** | average of two methods: ridge regression on failed engines, and laying the engine's wear curve next to theirs | one engine at 203 cycles, six failed ones | for a healthy-looking engine only the second method counts |
| **Seasonal naive** (forecasting) | tomorrow will be like the same day last week | next Tuesday = last Tuesday | knows no plans or trends; the rule to beat |
| **ETS** (forecasting) | continues level, trend and one repeating pattern; recent values count more | a slowly falling tank level continues downwards* | can't use a production plan |
| **Time-series foundation models** (forecasting) | like an LLM, but for number sequences: pretrained on very many series, they continue ours without training on our plant, and give a range | "most likely 160 kW, probably 150 to 170"* | hard to explain; know no physics; rare events can go wrong |
| **Forecast band** (anomalies) | any forecaster predicts the normal range, and values outside it are suspicious | a level that suddenly leaves the predicted range* | can miss slow faults, because the forecast follows along |

\* invented for illustration, not from our data.

**Planned models (○):**

| Model | Idea | For which task |
|---|---|---|
| **Control charts (CUSUM, EWMA)** | add up small deviations over time, so a slow drift becomes visible | sensor check, anomalies |
| **Matrix profile** | compares every section of a signal with all others; the odd one out is an anomaly, close pairs are repeats | anomalies, similarity |
| **Autoencoder** | a small neural network learns to rebuild normal data; what it rebuilds badly is unusual | anomalies |
| **Granger causality** | does the past of signal A help to predict signal B? A hint at cause, not proof | relations |
| **FFT features** | split a vibration into its frequencies; bearing damage shows at certain frequencies | classification |
| **MiniRocket** | computes many simple pattern features, then a simple classifier decides | classification |
| **Gradient boosting** | many small decision trees, each correcting the previous ones | classification, soft sensor, forecasting |
| **Dynamic time warping** | compares two curves even if one runs faster or slower | similarity |
| **Kalman filter** | combines a simple model of the process with noisy measurements | filling gaps |
| **Weibull** | statistics of lifetimes: how likely is a failure at this age? | remaining life |
| **SARIMAX** | classical forecast that can also use a known plan | forecasting |
| **PLS** | squeezes many related signals into a few factors, then predicts from them | soft sensor |
| **Bayesian optimisation** | a model predicts the result of settings and its own uncertainty, then picks the most promising next trial | optimisation |
| **MOMENT, TSPulse** | time-series foundation models made for several tasks, not only forecasting | gaps, anomalies, classification, similarity |
| **TabPFN** | foundation model for small tables, works without training on our data | classification, soft sensor, optimisation |

**The five foundation models:**

| Model | Made by | Can use a known plan | Special |
|---|---|---|---|
| Chronos-2 | Amazon | yes | our default; also gives embeddings |
| TiRex-2 | NX-AI | yes | best use of the plan and most reliable ranges in our small test |
| Toto 2 | Datadog | no | small and fast, reliable ranges |
| TimesFM 2.5 | Google | not in our setup | general forecaster |
| Timestral | Mistral | yes | small; commercial use is restricted |
