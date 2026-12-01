"""Summarize dosing eval logs per run type.

    uv run --extra eval python evals/summarize.py logs/budget30_tools logs/budget30_pi ...
"""

from __future__ import annotations

import collections
import glob
import sys

from inspect_ai.log import read_eval_log


def summarize(log_dir: str) -> None:
    files = sorted(glob.glob(f"{log_dir}/*.eval"))
    if not files:
        print(f"{log_dir}: no logs")
        return
    log = read_eval_log(files[-1])
    md = log.eval.metadata or {}
    print(f"\n== {log_dir}  [{md.get('harness', 'inspect')}/{md.get('condition') or md.get('models')}, "
          f"budget {md.get('tool_budget')}, {log.eval.model}]  status={log.status}")
    if any("forecast_scorer" in (s.scores or {}) for s in log.samples or []):
        return _forecast(log)
    if any("benchmark_scorer" in (s.scores or {}) for s in log.samples or []):
        return _benchmark(log)
    by_run = collections.defaultdict(list)
    for s in log.samples or []:
        sc = (s.scores or {}).get("root_cause_scorer")
        if sc is None:
            by_run[s.metadata["run"]].append(("ERROR", False, 0, False))
            continue
        by_run[s.metadata["run"]].append((sc.answer or "-", sc.value["correct"] == "C",
                                          sc.value["tool_calls"], sc.value.get("forced", 0) == 1))
    tot = n = 0
    for run, rows in sorted(by_run.items()):
        ok = sum(r[1] for r in rows)
        tot, n = tot + ok, n + len(rows)
        answers = ", ".join(f"{a}{'*' if f else ''}" for a, _, _, f in rows)
        calls = sum(r[2] for r in rows) / len(rows)
        print(f"  {run:20s} {ok}/{len(rows)}  answers: {answers:40s} avg tool calls {calls:.0f}")
    print(f"  {'TOTAL':20s} {tot}/{n}   (* = forced report)")


def _forecast(log) -> None:
    by = collections.defaultdict(list)
    for s in log.samples or []:
        sc = (s.scores or {}).get("forecast_scorer")
        if sc is None:
            by[(s.metadata["kind"], s.metadata["variant"])].append(("ERROR", False, None, False))
            continue
        err = sc.value.get("abs_pct_error") if s.metadata["kind"] == "energy" else None
        by[(s.metadata["kind"], s.metadata["variant"])].append(
            (sc.answer, sc.value["correct"] == "C", err, sc.value.get("forced", 0) == 1))
    tot = n = 0
    for (kind, variant), rows in sorted(by.items()):
        ok = sum(r[1] for r in rows)
        tot, n = tot + ok, n + len(rows)
        extra = ""
        errs = [r[2] for r in rows if r[2] is not None]
        if errs:
            extra = f"  |err| {', '.join(f'{e:.0f}%' for e in errs)}"
        answers = "; ".join(f"{a}{'*' if f else ''}" for a, _, _, f in rows)
        print(f"  {kind:7s} {variant:22s} {ok}/{len(rows)}{extra}   [{answers[:70]}]")
    print(f"  {'TOTAL':30s} {tot}/{n}   (* = forced report)")


def _benchmark(log) -> None:
    by = collections.defaultdict(list)
    for s in log.samples or []:
        sc = (s.scores or {}).get("benchmark_scorer")
        by[s.metadata["variant"]].append(("ERROR", False, None, False) if sc is None else
                                         (sc.answer, sc.value["correct"] == "C", sc.value.get("error"),
                                          sc.value.get("forced", 0) == 1))
    tot = n = 0
    for variant, rows in sorted(by.items()):
        ok = sum(r[1] for r in rows)
        tot, n = tot + ok, n + len(rows)
        errs = [f"{r[2]:.3g}" for r in rows if r[2]]
        answers = "; ".join(f"{str(a)[:30]}{'*' if f else ''}" for a, _, _, f in rows)
        print(f"  {variant:16s} {ok}/{len(rows)}  {('err ' + ', '.join(errs)) if errs else '':18s} [{answers[:60]}]")
    print(f"  {'TOTAL':16s} {tot}/{n}   (* = forced report)")


if __name__ == "__main__":
    for d in sys.argv[1:] or ["logs"]:
        summarize(d)
