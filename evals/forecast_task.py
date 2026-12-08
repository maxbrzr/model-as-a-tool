"""Inspect AI task: questions where the forecast decides the answer.

  energy  "how much energy tomorrow?" (with a production plan known ahead; some tomorrows
          are maintenance stops or Saturdays). Correct within +-10 % of the true kWh.
  early   "will AT_F2 leave spec within the next hour, and when?" on a dosing run cut at t.
          Correct if yes/no matches and, for yes, the time is within +-0.25 h.

Ablation via `models`:
  foundation  the tool server can use the foundation-model workers (MAT_WORKERS /
              MAT_EVAL_WORKERS) next to the classical models
  classical   classical models only (ETS, naive, seasonal naive, GP, ...)

    uv run python evals/make_forecast_cases.py
    # workers: docker compose --profile models up -d  (or see README); then e.g. for pi:
    MAT_EVAL_NETWORK=mat-eval MAT_EVAL_WORKERS=chronos2=http://mat-chronos2:8100,... \\
      uv run inspect eval evals/forecast_task.py --model openai-api/llm/$LLM_MODEL -T models=foundation
"""

from __future__ import annotations

import json
import os
import re
import sys
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, mean, scorer, stderr
from inspect_ai.solver import TaskState

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dosing_task import ALL_TOOLS, _n_tool_calls, incident_agent, skill_text  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "evals" / "build_forecast"
TOLERANCE_KWH = 0.10
TOLERANCE_H = 0.25

INSTRUCTIONS = """\
You are a forecasting assistant for a production plant. The data is the dataset `plant`
on your tool server; its metadata describes the signals. Use the tools for every number
(list_models shows which forecasting models are available and whether they use covariates;
backtest_compare tells you which model to trust on this series). Do not guess from memory.

End your answer with exactly the line(s) the question needs:
  for an energy question:   TOMORROW_KWH: <number>
  for an early-warning question:
                            ALERT: yes | no
                            TIME: <time in hours> | none
"""

FINAL_REPORT = ("Your tool budget is used up. Do not call any more tools. Give your final answer now, "
                "ending with the required line(s) (TOMORROW_KWH, or ALERT and TIME).")

_KWH = re.compile(r"TOMORROW_KWH:\s*\**\s*([-+]?[\d,]*\.?\d+)", re.I)
_ALERT = re.compile(r"ALERT:\s*\**\s*(yes|no)\b", re.I)
_TIME = re.compile(r"TIME:\s*\**\s*([-+]?\d*\.?\d+|none)", re.I)


def parse(text: str) -> dict:
    out = {}
    if m := _KWH.findall(text or ""):
        out["kwh"] = float(m[-1].replace(",", ""))
    if m := _ALERT.findall(text or ""):
        out["alert"] = m[-1].lower() == "yes"
    if m := _TIME.findall(text or ""):
        out["time"] = None if m[-1].lower() == "none" else float(m[-1])
    return out


def has_answer(text: str) -> bool:
    p = parse(text)
    return "kwh" in p or "alert" in p


def _dataset(build: Path, kinds: list[str]) -> MemoryDataset:
    key_file = build / "answer_key.json"
    if not key_file.exists():
        raise FileNotFoundError(f"{key_file} missing: run `uv run python evals/make_forecast_cases.py` first")
    rows = [r for r in json.loads(key_file.read_text()) if r["kind"] in kinds]
    return MemoryDataset([
        Sample(id=r["id"], input=r["question"], target=json.dumps({k: r.get(k) for k in
                                                                   ("truth_kwh", "truth_alert", "truth_time")}),
               metadata={"data_dir": str(build / "cases" / r["id"]), "kind": r["kind"], "variant": r["variant"],
                         "seed": r["seed"], "sha256": r["sha256"]})
        for r in rows], name="forecast_cases")


@scorer(metrics={"correct": [accuracy(), stderr()], "abs_pct_error": [mean()], "tool_calls": [mean()],
                 "forced": [mean()]})
def forecast_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        truth = json.loads(target.text)
        p = parse(state.output.completion if state.output else "")
        kind = state.metadata["kind"]
        err = None
        if kind == "energy":
            ok = "kwh" in p and abs(p["kwh"] - truth["truth_kwh"]) <= TOLERANCE_KWH * truth["truth_kwh"]
            if "kwh" in p:
                err = 100 * abs(p["kwh"] - truth["truth_kwh"]) / truth["truth_kwh"]
            answer = str(p.get("kwh"))
        else:
            ok = "alert" in p and p["alert"] == truth["truth_alert"]
            if ok and truth["truth_alert"]:
                ok = p.get("time") is not None and abs(p["time"] - truth["truth_time"]) <= TOLERANCE_H
            answer = f"alert={p.get('alert')} time={p.get('time')}"
        return Score(value={"correct": CORRECT if ok else INCORRECT,
                            "abs_pct_error": err if err is not None else 0.0,
                            "tool_calls": _n_tool_calls(state.messages),
                            "forced": 1.0 if state.metadata.get("forced_report") else 0.0},
                     answer=answer, explanation=f"truth {truth}, parsed {p}")

    return score


@task
def forecast_questions(harness: str = "pi", models: str = "foundation", kinds: str = "energy,early",
                       tool_budget: int = 25, max_messages: int = 200, build: str | None = None,
                       skill: bool = True) -> Task:
    if models not in ("foundation", "classical"):
        raise ValueError("models must be 'foundation' or 'classical'")
    tools = [t for t in ALL_TOOLS if t != "plot_series"] + ["find_similar", "classify_window"]
    if harness == "pi":
        from pi_agent import pi_agent

        workers = None if models == "foundation" else ""
        solver = pi_agent(INSTRUCTIONS, FINAL_REPORT, has_answer, tool_budget, workers=workers)
    elif harness == "inspect":
        env = {} if models == "foundation" else {"MAT_WORKERS": ""}
        if models == "foundation" and not os.environ.get("MAT_WORKERS"):
            raise RuntimeError("models=foundation needs MAT_WORKERS pointing at running workers")
        instr = INSTRUCTIONS + "\n" + skill_text(tools) + "\n" if skill else INSTRUCTIONS
        solver = incident_agent("tools", False, tool_budget, instructions=instr, has_answer=has_answer,
                                final_report=FINAL_REPORT, env_overrides=env, tools=tools)
    else:
        raise ValueError("harness must be 'pi' or 'inspect'")
    return Task(dataset=_dataset(Path(build) if build else BUILD, kinds.split(",")), solver=solver,
                scorer=forecast_scorer(), message_limit=max_messages,
                metadata={"harness": harness, "models": models, "tool_budget": tool_budget,
                          "skill": skill if harness == "inspect" else None})
