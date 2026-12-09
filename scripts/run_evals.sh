#!/usr/bin/env bash
# Run eval tasks with the pi harness and the foundation-model workers, then summarize.
#
#   scripts/run_evals.sh <log-prefix> [task ...]
#   scripts/run_evals.sh v3                                   # all tasks
#   scripts/run_evals.sh v3 evals/benchmark_tasks.py@tep_diagnosis
#
# Needs: .env (the provider's API key), the pi image, and the model workers
# running on the docker network mat-eval (see README "Forecasting eval").
# Extra inspect options can be passed via INSPECT_OPTS, e.g. INSPECT_OPTS="-T models=classical".
set -euo pipefail
cd "$(dirname "$0")/.."

prefix="${1:?usage: scripts/run_evals.sh <log-prefix> [task ...]}"
shift
tasks=("$@")
if [ ${#tasks[@]} -eq 0 ]; then
  tasks=(evals/dosing_task.py evals/forecast_task.py
         evals/benchmark_tasks.py@tep_diagnosis evals/benchmark_tasks.py@cwru_bearing
         evals/benchmark_tasks.py@skab_anomaly evals/benchmark_tasks.py@cmapss_rul
         evals/benchmark_tasks.py@steel_energy)
fi

# LLM: PROVIDER=kit|saia|blablador [PROVIDER_MODEL=<id>] (providers/*.json); default KIT Mistral Small 4
. scripts/provider_env.sh "${PROVIDER:-kit}" "${PROVIDER_MODEL:-}"
export MAT_EVAL_NETWORK="${MAT_EVAL_NETWORK:-mat-eval}"
export MAT_EVAL_WORKERS="${MAT_EVAL_WORKERS:-chronos2=http://mat-chronos2:8100,tirex2=http://mat-tirex2:8100,toto2=http://mat-toto2:8100,timesfm25=http://mat-timesfm25:8100,timestral=http://mat-timestral:8100}"
PARALLEL="${PARALLEL:-2}"

dirs=()
run_one() {
  local t="$1" name dir
  name="$(basename "${t%%@*}" .py)"
  [[ "$t" == *@* ]] && name="${t##*@}"
  dir="logs/${prefix}_${name}"
  # shellcheck disable=SC2086
  uv run --extra eval inspect eval "$t" --model "openai-api/llm/$LLM_MODEL" --max-samples 3 \
    --fail-on-error 0.3 --display none --log-dir "$dir" ${INSPECT_OPTS:-} > "logs/run_${prefix}_${name}.txt" 2>&1 \
    || echo "FAILED: $t (see logs/run_${prefix}_${name}.txt)"
}

for t in "${tasks[@]}"; do
  name="$(basename "${t%%@*}" .py)"; [[ "$t" == *@* ]] && name="${t##*@}"
  dirs+=("logs/${prefix}_${name}")
  run_one "$t" &
  while [ "$(jobs -rp | wc -l)" -ge "$PARALLEL" ]; do sleep 5; done
done
wait
uv run --extra eval python evals/summarize.py "${dirs[@]}"
