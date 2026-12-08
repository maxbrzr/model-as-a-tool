"""Inspect AI task: root-cause diagnosis on blind dosing-line incidents.

Each sample is one incident. The agent gets the operator's complaint (same
text for every incident, true or not) and the tools of its condition, served
by a fresh MCP tool server that can only see that incident's data.

Conditions (ablation):
  tools       all model tools (anomaly, change points, relation checks, forecasts, ...)
  primitives  only list_datasets / describe_series / view_series: the agent must reason
              over raw (bucketed) values itself
  no_relation all tools except relation_check (does the targeted tool make the difference?)

    uv run python evals/make_incidents.py
    uv run inspect eval evals/dosing_task.py --model ollama/qwen3:8b -T condition=tools
    uv run inspect eval evals/dosing_task.py --model openai-api/vllm/Qwen3-32B -T condition=primitives
    uv run inspect view
"""

from __future__ import annotations

import json
import os
import re
import sys
import tempfile
from pathlib import Path

from inspect_ai import Task, task
from inspect_ai.agent import as_solver, react
from inspect_ai.dataset import MemoryDataset, Sample
from inspect_ai.model import ChatMessageAssistant, ChatMessageUser, get_model
from inspect_ai.scorer import CORRECT, INCORRECT, Score, Target, accuracy, mean, scorer, stderr
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import mcp_server_stdio, mcp_tools

ROOT = Path(__file__).resolve().parents[1]


def skill_text(tools: list[str]) -> str:
    """The skill from "Which tool for which question" on, without the rows for tools the agent lacks."""
    md = (ROOT / "skills" / "time-series-tools" / "SKILL.md").read_text()
    body = md[md.index("## Which tool for which question"):]
    known = set(ALL_TOOLS) | {"register_dataset", "find_similar", "classify_window", "estimate_rul"}
    hidden = known - set(tools)
    return "\n".join(line for line in body.splitlines() if not any(f"`{h}" in line for h in hidden))
sys.path.insert(0, str(Path(__file__).resolve().parent))  # for pi_agent
BUILD = ROOT / "evals" / "build"

QUESTION = "Product from the filler is failing the concentration check (AT_F2). Why?"

ELEMENTS = ["none", "tank_a", "pump_a", "ft_a", "tank_b", "pump_b", "ft_b", "ffc_1", "mixer_1", "at_f2"]

INSTRUCTIONS = f"""\
You are a process diagnosis assistant for a dosing line. The plant data is the
dataset `plant` on your tool server; its metadata describes the signals and the
equipment. Use only the tools and the data. Do not assume the operator's report
is correct: check it. Back every claim with a tool result.

When you are done, submit an answer that ends with exactly these lines:

VERDICT: <one sentence>
ROOT CAUSE ELEMENT: <one of: {", ".join(ELEMENTS)}; if several faults act at once, list them separated by commas>
CONFIDENCE: low | medium | high
EVIDENCE: <tool results with numbers>
RECOMMENDED CHECK: <what to inspect>
"""

ALL_TOOLS = ["list_datasets", "list_models", "describe_series", "view_series", "plot_series",
             "check_quality", "forecast", "backtest_compare", "detect_anomalies", "detect_change_points",
             "compare_windows", "characterize_change", "lagged_correlation", "relation_check", "get_result"]

CONDITIONS = {
    "tools": ALL_TOOLS,  # explicit list: register_dataset stays out of the blind eval
    "primitives": ["list_datasets", "describe_series", "view_series"],
    "no_relation": ["list_datasets", "list_models", "describe_series", "view_series", "check_quality",
                    "forecast", "backtest_compare", "detect_anomalies", "detect_change_points",
                    "compare_windows", "lagged_correlation", "get_result"],
}


def _dataset(build: Path) -> MemoryDataset:
    key_file = build / "answer_key.json"
    if not key_file.exists():
        raise FileNotFoundError(f"{key_file} missing: run `uv run python evals/make_incidents.py` first")
    samples = [
        Sample(id=row["id"], input=QUESTION, target=row["root_cause"],
               metadata={"data_dir": str(build / "incidents" / row["id"]), "run": row["run"],
                         "seed": row["seed"], "sha256": row["sha256"]})
        for row in json.loads(key_file.read_text())
    ]
    return MemoryDataset(samples, name="dosing_incidents")


def _n_tool_calls(messages) -> int:
    return sum(len(m.tool_calls or []) for m in messages if isinstance(m, ChatMessageAssistant))


FINAL_REPORT = ("Your tool budget is used up. Do not call any more tools. Write your final report now, "
                "based on what you found so far, ending with the required lines (VERDICT, ROOT CAUSE ELEMENT, "
                "CONFIDENCE, EVIDENCE, RECOMMENDED CHECK).")


@solver
def incident_agent(condition: str = "tools", images: bool = False, tool_budget: int = 30,
                   instructions: str | None = None, has_answer=None, final_report: str | None = None,
                   env_overrides: dict | None = None, tools: list[str] | None = None,
                   own_tools: list | None = None) -> Solver:
    """A react agent whose MCP tool server is scoped to this sample's incident folder.
    own_tools: Inspect tools to use instead of the tool server (e.g. the Python-only baseline)."""
    if condition not in CONDITIONS:
        raise ValueError(f"condition must be one of {list(CONDITIONS)}")

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        results = tempfile.mkdtemp(prefix=f"mat-{state.sample_id}-")
        server = mcp_server_stdio(
            name="mat",
            command=sys.executable,
            args=["-m", "model_as_a_tool.mcp_server"],
            env={**os.environ, **(env_overrides or {}), "MAT_DATA_DIR": state.metadata["data_dir"],
                 "MAT_RESULTS_DIR": results},
        )
        allowed = tools or CONDITIONS[condition]
        if not images:  # text-only models reject image tool results
            allowed = [t for t in (ALL_TOOLS if allowed == "all" else allowed) if t != "plot_series"]
        async def within_budget(agent_state) -> bool:
            return _n_tool_calls(agent_state.messages) < tool_budget

        agent = react(
            name="diagnoser",
            prompt=(instructions or INSTRUCTIONS) + f"\nYou have a budget of {tool_budget} tool calls (submit included). "
                                  "Plan accordingly; when it is used up you must report without tools.\n",
            tools=own_tools if own_tools is not None else [mcp_tools(server, tools=allowed)],
            on_continue=within_budget,
        )
        state = await as_solver(agent)(state, generate)

        # Forced report (as in the SUPSI runner): every attempt ends with an answer to score.
        answered = has_answer or (lambda t: parse_element(t) is not None)
        if not answered(state.output.completion if state.output else ""):
            state.messages.append(ChatMessageUser(content=final_report or FINAL_REPORT))
            output = await get_model().generate(state.messages, tools=[])
            state.messages.append(output.message)
            state.output = output
            state.metadata["forced_report"] = True
        return state

    return solve


_ELEMENT_LINE = re.compile(r"ROOT CAUSE ELEMENT:\s*(.+)", re.IGNORECASE)
_TOKEN = re.compile(r"[A-Za-z][A-Za-z0-9_\-]*")


def parse_element(text: str) -> str | None:
    """Last ROOT CAUSE ELEMENT line -> canonical, comma-joined, sorted element ids (or None)."""
    m = _ELEMENT_LINE.findall(text or "")
    if not m:
        return None
    line = m[-1].replace("id:", " ").replace("*", " ")
    els = sorted({t.lower().replace("-", "_") for t in _TOKEN.findall(line)} & set(ELEMENTS))
    if not els:
        return None
    if len(els) > 1 and "none" in els:
        els.remove("none")
    return ",".join(els)


@scorer(metrics={"correct": [accuracy(), stderr()], "tool_calls": [mean()], "answered": [mean()],
                 "forced": [mean()]})
def root_cause_scorer():
    async def score(state: TaskState, target: Target) -> Score:
        text = state.output.completion if state.output else ""
        el = parse_element(text)
        n_tools = _n_tool_calls(state.messages)
        ok = el == ",".join(sorted(target.text.split(",")))
        return Score(
            value={"correct": CORRECT if ok else INCORRECT, "tool_calls": n_tools,
                   "answered": 1.0 if el else 0.0,
                   "forced": 1.0 if state.metadata.get("forced_report") else 0.0},
            answer=el or "",
            explanation=f"expected {target.text}, got {el!r} after {n_tools} tool calls",
        )

    return score


@task
def dosing_diagnosis(harness: str = "pi", condition: str = "tools", tool_budget: int = 30,
                     max_messages: int = 200, build: str | None = None, images: bool = False,
                     skill: bool = True) -> Task:
    """harness: 'pi' (pi in Docker, one container per incident, tools via `mat call`) or
    'inspect' (Inspect's built-in react agent with MCP tools; supports the ablation conditions).
    tool_budget: tool calls before a forced final report. max_messages: safety net only.
    images=True also offers plot_series (only for vision-capable models, inspect harness).
    skill: give Inspect's agent the skill text (as the benchmark tasks do; pi reads the skill itself)."""
    if harness == "pi":
        if condition != "tools":
            raise ValueError("the pi harness runs the 'tools' condition only; use harness=inspect for ablations")
        from pi_agent import pi_agent

        agent_solver = pi_agent(INSTRUCTIONS, FINAL_REPORT, lambda t: parse_element(t) is not None, tool_budget)
    elif harness == "inspect":
        instr = INSTRUCTIONS + "\n" + skill_text(ALL_TOOLS if images else [t for t in ALL_TOOLS if t != "plot_series"]) \
            + "\n" if skill and condition == "tools" else None
        agent_solver = incident_agent(condition, images, tool_budget, instructions=instr)
    else:
        raise ValueError("harness must be 'pi' or 'inspect'")
    return Task(
        dataset=_dataset(Path(build) if build else BUILD),
        solver=agent_solver,
        scorer=root_cause_scorer(),
        message_limit=max_messages,
        metadata={"harness": harness, "condition": condition, "images": images, "tool_budget": tool_budget,
                  "skill": skill if harness == "inspect" else None},
    )
