import json
from datetime import UTC, datetime
from typing import get_args

import pytest

from app.app_utils.router_llm import AeroRoutingDecision, RouterResult
from evals.result_eval import ResultCheck
from evals.router_eval import (
    CASES_PATH,
    TOOL_INPUTS,
    EvalCase,
    build_prompt,
    format_comparison,
    load_cases,
    run_eval,
    save_results,
    summarize,
    tool_inputs,
)

PRESSURE_CASE = EvalCase(
    id="pressure",
    query="Plot Cp vs x/c for runs 14 and 12 at 8 degrees",
    tool="plot_pressure_distribution",
    inputs={"run_ids": [14, 12], "target_alphas": [8.0]},
)


def router_result(**decision: object) -> RouterResult:
    return RouterResult(
        decision=AeroRoutingDecision(**decision),
        raw_text="{}",
        latency_s=1.0,
        prompt_tokens=400,
        completion_tokens=30,
    )


def test_tool_inputs_cover_every_tool():
    tools = get_args(AeroRoutingDecision.model_fields["tool_name"].annotation)
    assert set(TOOL_INPUTS) == set(tools)


def test_bundled_cases_are_valid_and_cover_every_tool():
    cases = load_cases(CASES_PATH)
    assert {case.tool for case in cases} == set(TOOL_INPUTS)


@pytest.mark.parametrize(
    "decision, expected",
    [
        (
            {
                "tool_name": "plot_pressure_distribution",
                "run_id": 12,
                "target_alpha": 8.0,
            },
            {"run_ids": [12], "target_alphas": [8.0]},
        ),
        (
            {"tool_name": "plot_time_trend", "run_ids": [470, 12]},
            {"run_id": 470},
        ),
        (
            {"tool_name": "plot_center_of_pressure"},
            {"run_id": None, "data_file": "merged_data_L303.csv"},
        ),
        ({"tool_name": "unknown", "run_id": 5}, {}),
    ],
)
def test_tool_inputs_fill_fields_like_the_router_node(decision, expected):
    assert tool_inputs(AeroRoutingDecision(**decision)) == expected


@pytest.mark.parametrize(
    "decision, tool_correct, correct",
    [
        (
            {
                "tool_name": "plot_pressure_distribution",
                "run_ids": [12, 14],
                "target_alpha": 8.0,
            },
            True,
            True,
        ),
        (
            {
                "tool_name": "plot_pressure_distribution",
                "run_ids": [12],
                "target_alpha": 8.0,
            },
            True,
            False,
        ),
        (
            {"tool_name": "plot_runs_comparison", "run_ids": [12, 14]},
            False,
            False,
        ),
    ],
)
def test_run_eval_scores_tool_and_inputs(decision, tool_correct, correct):
    (result,) = run_eval([PRESSURE_CASE], lambda prompt: router_result(**decision))

    assert result.tool_correct is tool_correct
    assert result.correct is correct
    assert result.expected_inputs == {"run_ids": [12, 14], "target_alphas": [8.0]}


def test_run_eval_sends_the_ui_prompt_and_records_errors():
    prompts = []

    def failing_classify(prompt: str) -> RouterResult:
        prompts.append(prompt)
        raise TimeoutError("server did not answer")

    (result,) = run_eval([PRESSURE_CASE], failing_classify)

    assert prompts == [build_prompt(PRESSURE_CASE.query)]
    assert prompts[0].startswith("You have the following datasets loaded: ")
    assert result.error == "TimeoutError: server did not answer"
    assert not result.correct


def test_summarize_counts_results():
    results = run_eval(
        [PRESSURE_CASE, PRESSURE_CASE],
        lambda prompt: router_result(tool_name="unknown"),
    )

    summary = summarize(results)

    assert summary["cases"] == 2
    assert summary["correct"] == 0
    assert summary["tool_correct"] == 0
    assert summary["median_latency_s"] == 1.0
    assert summary["mean_completion_tokens"] == 30


@pytest.mark.parametrize(
    "case, message",
    [
        (
            {"id": "a", "query": "q", "tool": "plot_time_trend", "inputs": {}},
            "inputs must have keys",
        ),
        (
            {"id": "a", "query": "q", "tool": "make_coffee", "inputs": {}},
            "unknown tool",
        ),
        ({"id": "a", "query": "q", "tool": "unknown"}, "Invalid case"),
    ],
)
def test_load_cases_rejects_invalid_cases(tmp_path, case, message):
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([case]))

    with pytest.raises(ValueError, match=message):
        load_cases(path)


def test_load_cases_rejects_duplicate_ids(tmp_path):
    case = {"id": "a", "query": "q", "tool": "unknown", "inputs": {}}
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([case, case]))

    with pytest.raises(ValueError, match="Duplicate case ids: a"):
        load_cases(path)


def test_saved_results_can_be_compared(tmp_path):
    results = run_eval(
        [PRESSURE_CASE], lambda prompt: router_result(tool_name="unknown")
    )
    metadata = {
        "timestamp": datetime(2026, 10, 26, 12, 0, tzinfo=UTC).isoformat(),
        "model": "qwen3.5:4b",
        "backend": "openai_compat",
        "extra_body": {"reasoning_effort": "none"},
    }

    path = save_results(metadata, summarize(results), results, tmp_path)
    table = format_comparison([json.loads(path.read_text())])

    assert path.name == "20261026T120000Z_qwen3.5-4b.json"
    assert "qwen3.5:4b" in table
    assert "0/1 (0%)" in table


def correct_routing(prompt: str) -> RouterResult:
    return router_result(
        tool_name="plot_pressure_distribution", run_ids=[12, 14], target_alpha=8.0
    )


def test_run_eval_records_end_to_end_results():
    ungraded = EvalCase(
        id="export", query="Export run 470", tool="unknown", inputs={}, graded=False
    )
    checked = []

    def check(case: EvalCase) -> ResultCheck:
        checked.append(case.id)
        return ResultCheck(correct=False, answer="unknown")

    results = run_eval([PRESSURE_CASE, ungraded], correct_routing, check)
    summary = summarize(results)

    assert checked == ["pressure"]
    assert results[0].correct and results[0].result_correct is False
    assert results[0].answer == "unknown"
    assert results[1].result_correct is None
    assert (summary["result_correct"], summary["result_graded"]) == (0, 1)


def test_run_eval_records_end_to_end_errors():
    def crashing_check(case: EvalCase) -> ResultCheck:
        raise RuntimeError("agent.py exited with code 1: boom")

    (result,) = run_eval([PRESSURE_CASE], correct_routing, crashing_check)

    assert result.correct
    assert result.result_correct is False
    assert result.result_error == "RuntimeError: agent.py exited with code 1: boom"


@pytest.mark.parametrize(
    "extra, message",
    [
        ({"reference": []}, "must not be empty"),
        ({"reference": [{"value": 1.0}]}, "needs a value and a non-negative"),
        ({"reference": [{"value": 1.0, "tolerance": -1}]}, "non-negative"),
        (
            {"reference": [{"value": 1.0, "tolerance": 0}], "graded": False},
            "needs graded to be true",
        ),
    ],
)
def test_load_cases_rejects_invalid_references(tmp_path, extra, message):
    case = {"id": "a", "query": "q", "tool": "unknown", "inputs": {}, **extra}
    path = tmp_path / "cases.json"
    path.write_text(json.dumps([case]))

    with pytest.raises(ValueError, match=message):
        load_cases(path)


def test_comparison_shows_no_result_for_routing_only_runs():
    old_run = {
        "metadata": {
            "model": "qwen3.5:4b",
            "backend": "openai_compat",
            "extra_body": {},
        },
        "summary": {
            "cases": 21,
            "correct": 20,
            "tool_correct": 20,
            "errors": 0,
            "median_latency_s": 7.5,
        },
    }

    table = format_comparison([old_run])

    assert "20/21 (95%)" in table
    assert "Result" in table.splitlines()[0]
