"""Run the pi harness as an Inspect solver: one Docker container per incident.

The container (docker/pi.Dockerfile) holds pi, the `mat` tool server and only the
incident's data (mounted read-only). pi reaches the tools through `mat call`, as in
production. This solver:

  1. starts pi in JSON event mode and records every message,
  2. stops the container once `tool_budget` tool calls have completed,
  3. if no `ROOT CAUSE ELEMENT` line was produced, resumes the same pi session with
     tools disabled and asks for the final report (as the SUPSI runner does),
  4. converts pi's messages to Inspect messages, so scoring and `inspect view` work
     exactly as for the built-in agent.

The LLM endpoint comes from LLM_BASE_URL / LLM_API_KEY / LLM_MODEL (e.g. .env). The
key is passed to Docker by variable name, never on the command line.
"""

from __future__ import annotations

import asyncio
import json
import os
import shutil
import tempfile
import uuid
from typing import Any

from inspect_ai.model import (
    ChatMessageAssistant,
    ChatMessageTool,
    ChatMessageUser,
    ModelOutput,
)
from inspect_ai.solver import Generate, Solver, TaskState, solver
from inspect_ai.tool import ToolCall

PI_IMAGE = os.environ.get("MAT_PI_IMAGE", "model-as-a-tool/pi:latest")
ENV_NAMES = ("LLM_API_KEY", "LLM_BASE_URL", "LLM_MODEL")


def _text(content: Any) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(p.get("text", "") for p in content or [] if p.get("type") == "text")


def to_inspect(messages: list[dict]) -> list:
    """pi AgentMessages -> Inspect chat messages (user messages are skipped: the task supplies them)."""
    out = []
    for m in messages:
        role = m.get("role")
        if role == "assistant":
            calls = [ToolCall(id=p["id"], function=p["name"], arguments=p.get("arguments") or {})
                     for p in m.get("content", []) if p.get("type") == "toolCall"]
            out.append(ChatMessageAssistant(content=_text(m.get("content")), tool_calls=calls or None,
                                            model=m.get("model")))
        elif role == "toolResult":
            out.append(ChatMessageTool(content=_text(m.get("content")), tool_call_id=m.get("toolCallId"),
                                       function=m.get("toolName")))
    return out


FIRST_RESPONSE_TIMEOUT = float(os.environ.get("MAT_PI_FIRST_RESPONSE_S", "180"))


async def _run_pi(name: str, data_dir: str, session_dir: str, args: list[str], tool_budget: int | None,
                  timeout: float, workers: str | None = None) -> tuple[list[dict], str]:
    """Run one pi invocation; return the completed messages and stderr tail."""
    network = os.environ.get("MAT_EVAL_NETWORK")  # docker network shared with model workers
    if workers is None:
        workers = os.environ.get("MAT_EVAL_WORKERS")  # e.g. chronos2=http://mat-chronos2:8100,...
    cmd = ["docker", "run", "--rm", "--name", name,
           *[x for n in ENV_NAMES for x in ("-e", n)],
           *(["--network", network] if network else []),
           *(["-e", f"MAT_WORKERS={workers}"] if workers else []),
           *(["-e", "MAT_ALLOW_RESTRICTED"] if os.environ.get("MAT_ALLOW_RESTRICTED") else []),
           "-e", "MAT_LOCAL_SERVER=1",
           "-v", f"{data_dir}:/data:ro", "-v", f"{session_dir}:/sessions",
           "--memory", "4g", "--cpus", "2", "--pids-limit", "512",
           PI_IMAGE, "--mode", "json", "--session-dir", "/sessions", *args]
    proc = await asyncio.create_subprocess_exec(*cmd, stdout=asyncio.subprocess.PIPE,
                                                stderr=asyncio.subprocess.PIPE, env=os.environ.copy(),
                                                limit=64 * 1024 * 1024)  # pi emits very long JSON lines
    messages: list[dict] = []
    n_results = 0

    loop = asyncio.get_running_loop()
    started = loop.time()

    async def pump():
        nonlocal n_results
        assert proc.stdout
        while True:
            # give up early if the model has not produced a single message in time
            wait = None if any(m.get("role") == "assistant" for m in messages) else \
                max(1.0, FIRST_RESPONSE_TIMEOUT - (loop.time() - started))
            try:
                line = await asyncio.wait_for(proc.stdout.readline(), timeout=wait)
            except asyncio.TimeoutError:
                await _kill(name)
                return
            if not line:
                return
            try:
                ev = json.loads(line)
            except json.JSONDecodeError:
                continue
            if ev.get("type") == "message_end":
                messages.append(ev["message"])
                if ev["message"].get("role") == "toolResult":
                    n_results += 1
                    if tool_budget is not None and n_results >= tool_budget:
                        # budget used up: let pi flush the session file, then stop the container
                        await asyncio.sleep(1.0)
                        await _kill(name)
                        return

    try:
        await asyncio.wait_for(pump(), timeout=timeout)
    except asyncio.TimeoutError:
        await _kill(name)
    _, err = await proc.communicate()
    return messages, (err or b"").decode(errors="replace")[-2000:]


async def _kill(name: str) -> None:
    p = await asyncio.create_subprocess_exec("docker", "kill", name, stdout=asyncio.subprocess.DEVNULL,
                                             stderr=asyncio.subprocess.DEVNULL)
    await p.wait()


@solver
def pi_agent(instructions: str, final_report_prompt: str, has_answer, tool_budget: int = 30,
             timeout: float = 900, workers: str | None = None) -> Solver:
    """workers: MAT_WORKERS value for the in-container tool server ('' = none; None = MAT_EVAL_WORKERS)."""
    missing = [n for n in ENV_NAMES if not os.environ.get(n)]
    if missing:
        raise RuntimeError(f"pi harness needs {missing} in the environment (see .env.example)")

    async def solve(state: TaskState, generate: Generate) -> TaskState:
        session_dir = tempfile.mkdtemp(prefix=f"pi-{state.sample_id}-")
        os.chmod(session_dir, 0o777)  # container runs as a non-root user
        name = f"mat-pi-{state.sample_id}-{uuid.uuid4().hex[:6]}"
        system = instructions + (f"\nYou have a budget of {tool_budget} tool calls; when it is used up "
                                 "you must report without tools.\n")
        try:
            msgs, err = await _run_pi(name, state.metadata["data_dir"], session_dir,
                                      ["--tools", "bash,read", "--append-system-prompt", system,
                                       state.input_text], tool_budget, timeout, workers)
            if not any(m.get("role") == "assistant" for m in msgs):
                # The LLM never answered (e.g. API quota/rate limit; pi keeps retrying silently).
                # Raise so Inspect records a sample error (retry with `inspect eval-retry`)
                # instead of scoring an empty answer as wrong.
                raise RuntimeError(f"pi got no model response (check the LLM endpoint / quota). {err[-500:]}")
            state.messages.extend(to_inspect(msgs))
            last = next((m for m in reversed(state.messages) if isinstance(m, ChatMessageAssistant)), None)
            if last is None or not has_answer(last.text):
                state.messages.append(ChatMessageUser(content=final_report_prompt))
                more, err2 = await _run_pi(name + "-final", state.metadata["data_dir"], session_dir,
                                           ["--continue", "--no-tools", final_report_prompt], None, 300, "")
                state.messages.extend(m for m in to_inspect(more) if isinstance(m, ChatMessageAssistant))
                state.metadata["forced_report"] = True
                err = err + err2
            last = next((m for m in reversed(state.messages) if isinstance(m, ChatMessageAssistant)), None)
            state.output = ModelOutput.from_content(os.environ["LLM_MODEL"], last.text if last else "")
            if last is None:
                state.metadata["pi_stderr"] = err
        finally:
            shutil.rmtree(session_dir, ignore_errors=True)
        return state

    return solve
