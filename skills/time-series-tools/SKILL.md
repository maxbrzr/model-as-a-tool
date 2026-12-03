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
| Can I trust this signal? | `check_quality` (gaps, flatlines, spikes, range) |
| Is something abnormal, and since when? | `detect_anomalies` (`zscore` per signal, `hotelling_t2` / `isolation_forest` across signals, `forecast_band` with a foundation model) |
| When did the regime change? Slow drift or wear? | `detect_change_points` (`kind`: `mean`, `mean_var`, `slope`) |
| What changed between normal and now? | `compare_windows` |
| *How* did each signal change (step, drift, noisier, oscillating, sticking)? Tell similar faults apart | `characterize_change` (start at the onset, normal run as reference) |
| Which signal is lying / which part is at fault? | `relation_check` (target vs the inputs that drive it; `model`: `linear` or `gp`) |
| Does A lead B? | `lagged_correlation` |
| How long until it fails? (run-to-failure histories of similar units exist) | `estimate_rul` |
| A signal gets noisier rather than shifting (vibration) | `detect_anomalies(feature="rolling_std")` |
| Was it a real change or just drifting anyway? | `compare_windows` → `effect_vs_trend` |
| What happens next? Will it cross a limit? | `list_models`, `backtest_compare` first, then `forecast` |
| Does a known plan matter (shifts, setpoints, maintenance)? | `forecast(..., future_covariates=["ds/plan"])` with a model that has `covariates: true` (tirex2, timestral, chronos2) |
| "It looked like this last Tuesday" | `find_similar` (query window = the user's example) |
| The user labels a few example periods | `classify_window` (scan a period; "unknown" = unlike every example) |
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
