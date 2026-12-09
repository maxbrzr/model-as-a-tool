#!/usr/bin/env bash
# One consistent agent run on all seven tasks: same LLM, foundation models on.
# HARNESS=inspect (default: Inspect's react agent) or HARNESS=pi (pi in Docker, one container per case).
# About 1,500 KIT requests (daily quota 2,000), 1-2 hours.
#
#   scripts/run_all_foundation.sh [tag]        # default tag: today's date; logs in logs/<tag>_<task>
#
# Needs .env (the provider's API key) and the five worker containers on localhost:8101-8105
# (docker start mat-chronos2 mat-tirex2 mat-toto2 mat-timesfm25 mat-timestral). Stops if one is missing.
set -euo pipefail
cd "$(dirname "$0")/.."
TAG=${1:-$(date +%F)}

# LLM: PROVIDER=kit|saia|blablador [PROVIDER_MODEL=<id>] (providers/*.json); default KIT Mistral Small 4
. scripts/provider_env.sh "${PROVIDER:-kit}" "${PROVIDER_MODEL:-}"
MODEL=openai-api/llm/$LLM_MODEL
export MAT_WORKERS=chronos2=http://localhost:8101,tirex2=http://localhost:8102,toto2=http://localhost:8103,timesfm25=http://localhost:8104,timestral=http://localhost:8105
export MAT_ALLOW_RESTRICTED=1  # Timestral; its licence for KIT is still open

for port in 8101 8102 8103 8104 8105; do
  curl -sf -m 5 "http://localhost:$port/info" >/dev/null || { echo "worker on port $port is not running: stop" >&2; exit 1; }
done

HARNESS=${HARNESS:-inspect}
if [ "$HARNESS" = pi ]; then  # pi containers reach the workers over the docker network
  export MAT_EVAL_NETWORK=mat-eval
  export MAT_EVAL_WORKERS=chronos2=http://mat-chronos2:8100,tirex2=http://mat-tirex2:8100,toto2=http://mat-toto2:8100,timesfm25=http://mat-timesfm25:8100,timestral=http://mat-timestral:8100
fi
echo "harness: $HARNESS"

FRESH=$PWD/benchmarks/build_fresh
COMMON=(-T harness="$HARNESS" --model "$MODEL" --max-samples 3 --retry-on-error 2 --display plain)
run() {  # name, task, extra args...
  local name=$1 task=$2; shift 2
  echo "== $name $(date +%T)"
  uv run --extra eval inspect eval "$task" "${COMMON[@]}" "$@" --log-dir "logs/${TAG}_$name" \
    > "logs/run_${TAG}_$name.txt" 2>&1 || echo "   FAILED, see logs/run_${TAG}_$name.txt"
  grep -E "accuracy  " "logs/run_${TAG}_$name.txt" | tail -1 || true
}

run fd003   evals/benchmark_tasks.py@cmapss_fd003_rul -T condition=tools -T models=foundation
run cwru    evals/benchmark_tasks.py@cwru_bearing     -T condition=tools -T models=foundation -T build="$FRESH"
run steel   evals/benchmark_tasks.py@steel_energy     -T condition=tools -T models=foundation -T build="$FRESH"
run skab    evals/benchmark_tasks.py@skab_anomaly     -T condition=tools -T models=foundation -T build="$FRESH"
run tep     evals/benchmark_tasks.py@tep_diagnosis    -T condition=tools -T models=foundation -T build="$FRESH"
run dosing  evals/dosing_task.py                      -T condition=tools
run forecast evals/forecast_task.py                   -T models=foundation
echo "done $(date +%T)"
