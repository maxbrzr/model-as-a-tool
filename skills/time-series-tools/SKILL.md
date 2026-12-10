---
name: time-series-tools
description: Analyse manufacturing time series (sensor, process, energy data) with forecasting models, anomaly and change-point detectors, and relation checks. Use whenever a question needs numbers from plant data - what changed, when, which signal is at fault, what happens next.
---

# Time-series model tools

The tools run on a server next to the data. You pass references
(`dataset/column`) and time windows; you get compact JSON back. Prefer them over
writing your own analysis: they compare against a normal reference window,
report uncertainty, and store results with provenance (`result_id`).

## How to call them

- **MCP harnesses** (opencode, Claude Code, Inspect): the tools are named as
  below, e.g. `detect_anomalies`.
- **Shell harnesses** (pi): `mat call <tool> '<json args>'`, e.g.

  ```bash
  mat call list_datasets
  mat call describe_series '{"series": "line2/SC_B"}'
  mat call detect_anomalies '{"series": ["line2/SC_B", "line2/FT_B"], "method": "hotelling_t2", "reference_end": "0.9"}'
  ```

  **Use `mat call` for all data access; don't read the data files with `cat`,
  `head` or your own Python.** Bash is only for what no tool covers.

  **Look up the arguments before the first call; don't guess them.**
  `mat remote-tools` lists every tool with its arguments,
  `mat remote-tools compare_windows` explains one tool. Unknown arguments are
  rejected with the correct usage.

Times are ISO timestamps or plain numbers (e.g. hours), matching the dataset.
Windows default sensibly: reference = first 25% of data, test = the rest.

## Which tool for which question

| Question | Tool |
|---|---|
| What data is there? | `list_datasets`, `describe_series` |
| The user brings a file or link | `register_dataset` (never paste the data) |
| Can I trust this signal? | `check_quality` (gaps, flatlines, spikes, range; with `reference_end` also slow drift) |
| Is something abnormal, and since when? | `detect_anomalies` against a normal reference (a normal run via `reference_series`, or the normal part of the data): `zscore` per signal, `hotelling_t2` / `isolation_forest` across signals. `forecast_band` only catches sudden jumps against the signal's own past: it misses anomalies that last and faults present from the start |
| When did the regime change? Slow drift or wear? | `detect_change_points` (`kind`: `mean`, `mean_var`, `slope`); a slow sensor drift that no single value shows: `detect_anomalies(method="cusum")` (gives `drift_onsets`) |
| What changed between normal and now? | `compare_windows` |
| *How* did each signal change (step, drift, noisier, oscillating, sticking)? Tell similar faults apart | `characterize_change` (start at the onset, normal run as reference) |
| Which signal is lying / which part is at fault? | `relation_check` (target vs the inputs that drive it; `model`: `linear` or `gp`) |
| Does A lead B? | `lagged_correlation` (`granger=True`: does A's past help predict B?) |
| How long until it fails? (run-to-failure histories of similar units exist) | `estimate_rul` |
| A signal has holes and another tool or a report needs it complete | `check_quality` first (a frozen sensor is not a gap), then `fill_gaps` (`using`: signals that move with it); continue with the saved `"<dataset>_filled/<column>"`; compare `check_on_known_values.mae` with the line's |
| A value is only measured rarely (lab), but needed now | `estimate_quality` (target = the rare series, inputs = process signals); trust it only if `better_than_holding_last_value`; the estimate is saved as `"<dataset>_soft/<column>_estimate"` |
| Trials are expensive: which settings to try next? | `suggest_next_setpoint` on a table with one row per trial (limits as `constraints`) |
| A signal gets noisier rather than shifting (vibration) | `detect_anomalies(feature="rolling_std")` |
| When does the anomaly start and end? (an earlier labelled experiment exists) | `compare_windows` (earlier normal vs earlier anomaly) to pick the signal that changed most (`effect_vs_trend`; a large `std_ratio` means use `feature="rolling_std"`), then `detect_anomalies(method="zscore")` on that signal only, with the earlier normal part as reference; answer with the longest event |
| Was it a real change or just drifting anyway? | `compare_windows` → `effect_vs_trend` |
| What happens next? Will it cross a limit? | `list_models`, `backtest_compare` first, then `forecast` |
| How much in total over the next period (energy tomorrow, output this shift)? | `forecast`, then `over_horizon.sum_of_medians`; don't add up the summary points |
| Does a known plan matter (shifts, setpoints, maintenance, weekday/holiday calendar)? | If such a series exists, always pass it: `forecast(..., future_covariates=["ds/plan"])` with a model that has `covariates: true` (tirex2, chronos2, timestral). Foundation models beat ETS and seasonal naive on daily-total forecasts |
| "It looked like this last Tuesday" | `find_similar` (query window = the user's example) |
| The user labels a few example periods, or there are labelled recordings of each condition and the question is which one this is | `classify_window` (not `find_similar`; scan a period; "unknown" = unlike every example). For vibration use `method="fft"` (frequency bands; no worker needed), or `method="embedding"` with a model that has `embeddings: true` (`chronos2`, `moment`, `tspulse`; see `list_models`) |
| Which fault is it? (a log of past runs with known faults exists) | Find the onset (`detect_anomalies`, `hotelling_t2` against the normal run), then `classify_window` with `windows=[{onset, end}]` on the ~20 signals that moved most against normal (`compare_windows`); examples: 4-hour pieces of every labelled segment, each with `"dataset": "<log>"`, at least one label `none`. Don't guess the fault from top contributors alone |
| Show me | `plot_series` (add `result_overlay` to draw a forecast) |

## Diagnosis pattern

1. Check the claim: is the quality signal actually out of spec? (`describe_series`, `compare_windows`)
2. Find when it started (`detect_anomalies`, `detect_change_points`).
3. Walk upstream: compare and relation-check the signals that feed it.
   In a control loop, a controller output (pump speed, valve position) that
   moves while its measurement stays on target means the *measurement* or the
   *actuator* disagrees with the process: use `relation_check` to tell which.
4. Rule out sensor faults with `check_quality`.
5. Report with numbers from the tool outputs.
