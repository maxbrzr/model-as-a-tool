"""Plumbing test for the Inspect eval with a scripted mock model (no LLM needed)."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

pytest.importorskip("inspect_ai")

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "evals"))


def test_parse_element():
    from dosing_task import parse_element

    assert parse_element("VERDICT: x\nROOT CAUSE ELEMENT: FT_B\nCONFIDENCE: high") == "ft_b"
    assert parse_element("ROOT CAUSE ELEMENT: **id:pump-b**") == "pump_b"
    assert parse_element("no answer") is None
    assert parse_element("ROOT CAUSE ELEMENT: tank_b and FT-B") == "ft_b,tank_b"
    assert parse_element("ROOT CAUSE ELEMENT: none") == "none"


def test_eval_end_to_end_with_mock_model(tmp_path):
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import ModelOutput, get_model

    spec = importlib.util.spec_from_file_location("make_incidents", ROOT / "evals" / "make_incidents.py")
    mi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mi)
    build = mi.build(tmp_path / "build", seeds=[0])

    from dosing_task import dosing_diagnosis

    answer = "VERDICT: meter drift\nROOT CAUSE ELEMENT: ft_b\nCONFIDENCE: medium\nEVIDENCE: -\nRECOMMENDED CHECK: -"
    script = []
    for _ in range(9):  # one scripted conversation per incident
        script += [
            ModelOutput.for_tool_call("mockllm/model", "relation_check",
                                      {"target": "plant/FT_B", "inputs": ["plant/SC_B"], "reference_end": "0.9"}),
            ModelOutput.for_tool_call("mockllm/model", "submit", {"answer": answer}),
        ]
    model = get_model("mockllm/model", custom_outputs=script)
    [log] = inspect_eval(dosing_diagnosis(harness="inspect", condition="tools", build=str(build)), model=model,
                         max_samples=1, log_dir=str(tmp_path / "logs"), display="none")
    assert log.status == "success", log.error
    by_id = {s.id: s for s in log.samples}
    for s in by_id.values():
        tool_msgs = [m for m in s.messages if m.role == "tool"]
        assert tool_msgs and "fit_on_reference" in tool_msgs[0].text  # real tool server answered
        sc = s.scores["root_cause_scorer"]
        assert sc.answer == "ft_b"
        assert (sc.value["correct"] == "C") == (s.target == "ft_b")


def test_budget_forces_final_report(tmp_path):
    from inspect_ai import eval as inspect_eval
    from inspect_ai.model import ModelOutput, get_model

    spec = importlib.util.spec_from_file_location("make_incidents", ROOT / "evals" / "make_incidents.py")
    mi = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mi)
    build = mi.build(tmp_path / "build", seeds=[0])
    from dosing_task import dosing_diagnosis

    call = ModelOutput.for_tool_call("mockllm/model", "list_datasets", {})
    report = ModelOutput.from_content("mockllm/model", "VERDICT: unsure\nROOT CAUSE ELEMENT: none\nCONFIDENCE: low")
    script = ([call] * 2 + [report]) * 9  # 2 tool calls hit the budget, then the forced report
    [log] = inspect_eval(dosing_diagnosis(harness="inspect", build=str(build), tool_budget=2), model=get_model(
        "mockllm/model", custom_outputs=script), max_samples=1, log_dir=str(tmp_path / "logs"), display="none")
    assert log.status == "success", log.error
    for s in log.samples:
        sc = s.scores["root_cause_scorer"]
        assert sc.value["forced"] == 1.0 and sc.answer == "none" and sc.value["tool_calls"] == 2
        assert "budget is used up" in s.messages[-2].text


def test_benchmark_judging():
    from benchmark_tasks import judge, parse

    p = parse("blah\nFAULT: **IDV4** (cooling)\nONSET: 8.1\n")
    assert judge({"scoring": "choice", "answer_field": "FAULT", "truth": "IDV4"}, p)[0]
    p = parse("ANOMALY_START: 2020-03-09 10:20:00\nANOMALY_END: 2020-03-09 10:26:00")
    row = {"scoring": "interval", "truth": ["2020-03-09T10:21:00", "2020-03-09T10:26:30"]}
    ok, _, iou = judge(row, p)
    assert ok and 0.7 < iou < 0.8
    assert judge({"scoring": "number_abs", "tolerance": 20, "truth": 85.0}, parse("RUL: ~100 cycles"))[0]
    assert not judge({"scoring": "number_rel", "tolerance": 0.1, "truth": 3000.0}, parse("TOMORROW_KWH: 3,400"))[0]
    assert judge({"scoring": "choice", "answer_field": "BEARING_STATE", "truth": "ball"}, parse("x"))[0] is False
