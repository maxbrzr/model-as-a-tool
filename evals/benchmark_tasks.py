"""Inspect AI tasks on public benchmarks (built by benchmarks/build_benchmarks.py).

  tep_diagnosis   Tennessee Eastman: which fault (or none), since when       -> choice
  skab_anomaly    SKAB pump rig: anomaly interval, given a labelled run      -> interval IoU >= 0.5
  cwru_bearing    CWRU vibration: bearing condition from labelled examples   -> choice
  cmapss_rul      NASA C-MAPSS: remaining useful life                        -> |error| <= 20 cycles
  cmapss_fd003_rul  C-MAPSS FD003, held out for reporting                    -> |error| <= 20 cycles
  steel_energy    UCI steel plant (real): next-day kWh                       -> |error| <= 10 %

Same harnesses and switches as the other evals (harness=pi|inspect, models=foundation|classical,
tool_budget). Each case's question states the exact answer lines.

condition (harness=inspect only), for "Python only vs tool suite":
  tools    the tools over MCP, plus the skill text; no Python, no raw files
  python   only a Python tool in a Docker sandbox that holds the case's CSV files; no internet, no tools
n_cases / case_seed pick a fixed random subset of the cases. Compare two logs with evals/compare.py.

    uv run python -I benchmarks/build_benchmarks.py
    uv run inspect eval evals/benchmark_tasks.py@tep_diagnosis --model openai-api/llm/$LLM_MODEL
"""

from __future__ import annotations

import json
import os
import random
import re
import sys
from pathlib import Path

import pandas as pd
from inspect_ai import Task, task
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, mean, scorer, stderr
from inspect_ai.solver import TaskState
from inspect_ai.tool import python

sys.path.insert(0, str(Path(__file__).resolve().parent))
from dosing_task import ALL_TOOLS, _n_tool_calls, incident_agent, skill_text  # noqa: E402
from pi_agent import pi_agent  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
BUILD = ROOT / "benchmarks" / "build"

INSTRUCTIONS = """\
You are an analysis assistant for industrial time-series data. The data for this case is on
your tool server (list_datasets shows the datasets; their metadata describes the signals).
Use the tools for every number and every conclusion; do not guess. Several datasets can be
compared: e.g. a separate normal run as reference (detect_anomalies with reference_series),
labelled example periods (classify_window, find_similar), or run-to-failure histories.
End your answer with exactly the line(s) the question asks for.
"""

PYTHON_INSTRUCTIONS = """\
You are an analysis assistant for industrial time-series data. The data for this case is in the
current directory: one <dataset>.csv per dataset, and <dataset>.meta.json describing its signals.
You have one tool, python: it runs a script (print what you want to see; nothing is kept between
calls except files you write). numpy, pandas, scipy, scikit-learn and statsmodels are installed.
Use it for every number and every conclusion; do not guess. Several datasets can be compared:
e.g. a separate normal run as reference, labelled example periods, or run-to-failure histories.
End your answer with exactly the line(s) the question asks for.
"""

PYTHON_SANDBOX = ("docker", str(Path(__file__).resolve().parent / "python_sandbox" / "compose.yaml"))


FINAL = ("Your tool budget is used up. Do not call any more tools. Give your final answer now, ending "
         "with exactly the line(s) the question asks for.")

FIELDS = ["FAULT", "ONSET", "ANOMALY_START", "ANOMALY_END", "BEARING_STATE", "RUL", "TOMORROW_KWH"]


def parse(text: str) -> dict[str, str]:
    out = {}
    for f in FIELDS:
        m = re.findall(rf"{f}:\s*\**\s*([^\n*]+)", text or "", re.I)
        if m:
            out[f] = m[-1].strip().strip("`").strip()
    return out


def has_answer(text: str) -> bool:
    p = parse(text)
    return any(k in p for k in ("FAULT", "ANOMALY_START", "BEARING_STATE", "RUL", "TOMORROW_KWH"))


def _num(s: str | None) -> float | None:
    if s is None:
        return None
    m = re.search(r"[-+]?\d[\d,]*\.?\d*", s)
    return float(m[0].replace(",", "")) if m else None


def judge(row: dict, p: dict) -> tuple[bool, str, float | None]:
    """-> (correct, parsed answer, error measure)"""
    kind = row["scoring"]
    if kind == "choice":
        ans = (p.get(row["answer_field"]) or "").split()[0].strip(".,;").lower() if p.get(row["answer_field"]) else ""
        return ans == str(row["truth"]).lower(), ans, None
    if kind == "interval":
        try:
            a0, a1 = pd.Timestamp(p["ANOMALY_START"]), pd.Timestamp(p["ANOMALY_END"])
        except (KeyError, ValueError):
            return False, str(p), None
        t0, t1 = pd.Timestamp(row["truth"][0]), pd.Timestamp(row["truth"][1])
        inter = max(pd.Timedelta(0), min(a1, t1) - max(a0, t0))
        union = max(a1, t1) - min(a0, t0)
        iou = inter / union if union > pd.Timedelta(0) else 0.0
        return iou >= 0.5, f"{a0}..{a1}", float(iou)
    v = _num(p.get("RUL" if kind == "number_abs" else "TOMORROW_KWH"))
    if v is None:
        return False, "", None
    if kind == "number_abs":
        err = abs(v - row["truth"])
        return err <= row["tolerance"], str(v), float(err)
    err = abs(v - row["truth"]) / abs(row["truth"])
    return err <= row["tolerance"], str(v), float(100 * err)


def _dataset(name: str, build: Path, n_cases: int | None = None, case_seed: int = 0,
             with_files: bool = False) -> MemoryDataset:
    key_file = build / name / "answer_key.json"
    if not key_file.exists():
        raise FileNotFoundError(f"{key_file} missing: run `uv run python -I benchmarks/build_benchmarks.py {name}`")
    rows = json.loads(key_file.read_text())
    if n_cases is not None:
        rows = sorted(random.Random(case_seed).sample(rows, n_cases), key=lambda r: r["id"])

    def files(cid: str) -> dict[str, str] | None:
        return {f.name: str(f) for f in sorted((build / name / "cases" / cid).iterdir())} if with_files else None

    return MemoryDataset([Sample(id=r["id"], input=r["question"], target=json.dumps(r), files=files(r["id"]),
                                 metadata={"data_dir": str(build / name / "cases" / r["id"]),
                                           "variant": r["variant"], "benchmark": r["benchmark"],
                                           "run": r["variant"]})
                          for r in rows], name=name)


@scorer(metrics={"correct": [accuracy(), stderr()], "error": [mean()], "tool_calls": [mean()],
                 "forced": [mean()]})
def benchmark_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        row = json.loads(target.text)
        p = parse(state.output.completion if state.output else "")
        ok, answer, err = judge(row, p)
        return Score(value={"correct": CORRECT if ok else INCORRECT, "error": err if err is not None else 0.0,
                            "tool_calls": _n_tool_calls(state.messages),
                            "forced": 1.0 if state.metadata.get("forced_report") else 0.0},
                     answer=answer, explanation=f"truth {row['truth']}; parsed {p}")

    return score


def _task(name: str, harness: str, models: str, tool_budget: int, build: str | None,
          condition: str = "tools", n_cases: int | None = None, case_seed: int = 0,
          sandbox: str | None = None) -> Task:
    if condition not in ("tools", "python"):
        raise ValueError("condition must be 'tools' or 'python'")
    if condition == "python" and harness != "inspect":
        raise ValueError("condition=python needs harness=inspect")
    tools = [t for t in ALL_TOOLS if t != "plot_series"] + ["find_similar", "classify_window", "estimate_rul"]
    if condition == "python":
        solver = incident_agent("tools", False, tool_budget, instructions=PYTHON_INSTRUCTIONS,
                                has_answer=has_answer, final_report=FINAL, own_tools=[python(timeout=120)])
    elif harness == "pi":
        solver = pi_agent(INSTRUCTIONS, FINAL, has_answer, tool_budget,
                          workers=None if models == "foundation" else "")
    elif harness == "inspect":
        if models == "foundation" and not os.environ.get("MAT_WORKERS"):
            raise RuntimeError("models=foundation needs MAT_WORKERS pointing at running workers")
        solver = incident_agent("tools", False, tool_budget,
                                instructions=INSTRUCTIONS + "\n" + skill_text(tools) + "\n", has_answer=has_answer,
                                final_report=FINAL, tools=tools,
                                env_overrides={} if models == "foundation" else {"MAT_WORKERS": ""})
    else:
        raise ValueError("harness must be 'pi' or 'inspect'")
    is_py = condition == "python"
    return Task(dataset=_dataset(name, Path(build).resolve() if build else BUILD, n_cases, case_seed, is_py),
                solver=solver, scorer=benchmark_scorer(), message_limit=200,
                sandbox=(sandbox or PYTHON_SANDBOX) if is_py else None,
                metadata={"harness": harness, "models": None if is_py else models, "tool_budget": tool_budget,
                          "benchmark": name, "condition": condition, "n_cases": n_cases, "case_seed": case_seed})


@task
def tep_diagnosis(harness: str = "pi", models: str = "foundation", tool_budget: int = 30, build: str | None = None,
                  condition: str = "tools", n_cases: int | None = None, case_seed: int = 0, sandbox: str | None = None):
    return _task("tep", harness, models, tool_budget, build, condition, n_cases, case_seed, sandbox)


@task
def skab_anomaly(harness: str = "pi", models: str = "foundation", tool_budget: int = 30, build: str | None = None,
                  condition: str = "tools", n_cases: int | None = None, case_seed: int = 0, sandbox: str | None = None):
    return _task("skab", harness, models, tool_budget, build, condition, n_cases, case_seed, sandbox)


@task
def cwru_bearing(harness: str = "pi", models: str = "foundation", tool_budget: int = 25, build: str | None = None,
                  condition: str = "tools", n_cases: int | None = None, case_seed: int = 0, sandbox: str | None = None):
    return _task("cwru", harness, models, tool_budget, build, condition, n_cases, case_seed, sandbox)


@task
def cmapss_rul(harness: str = "pi", models: str = "foundation", tool_budget: int = 30, build: str | None = None,
                  condition: str = "tools", n_cases: int | None = None, case_seed: int = 0, sandbox: str | None = None):
    return _task("cmapss", harness, models, tool_budget, build, condition, n_cases, case_seed, sandbox)


@task
def cmapss_fd003_rul(harness: str = "pi", models: str = "foundation", tool_budget: int = 30, build: str | None = None,
                     condition: str = "tools", n_cases: int | None = None, case_seed: int = 0, sandbox: str | None = None):
    """Held-out C-MAPSS FD003 cases, for reporting only. Build: build_benchmarks.py --fresh cmapss_fd003."""
    return _task("cmapss_fd003", harness, models, tool_budget, build or str(BUILD.parent / "build_fresh"), condition,
                 n_cases, case_seed, sandbox)


@task
def steel_energy(harness: str = "pi", models: str = "foundation", tool_budget: int = 25, build: str | None = None,
                  condition: str = "tools", n_cases: int | None = None, case_seed: int = 0, sandbox: str | None = None):
    return _task("steel", harness, models, tool_budget, build, condition, n_cases, case_seed, sandbox)
