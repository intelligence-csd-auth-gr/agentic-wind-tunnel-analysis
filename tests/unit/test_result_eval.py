import pytest

from evals.result_eval import (
    EXPECTED_TOOL_CALLS,
    Answer,
    expected_answer,
    extract_answer,
    grade_answer,
    mentions_values,
    plotted_data,
)
from evals.router_eval import CASES_PATH, TOOL_INPUTS, load_cases

TRACE = {"x": [0.0, 0.5, 1.0], "y": [-1.2, -0.4, 0.1], "type": "scatter"}
OTHER_TRACE = {"x": [0.0, 0.5, 1.0], "y": [-0.9, -0.3, 0.2], "type": "scatter"}


def test_expected_tool_calls_cover_every_tool():
    assert set(EXPECTED_TOOL_CALLS) | {"unknown"} == set(TOOL_INPUTS)


def test_every_graded_tool_case_has_a_working_expected_answer():
    for case in load_cases(CASES_PATH):
        if case.graded and case.reference is None and case.tool != "unknown":
            expected_answer(case.tool, case.inputs)


def test_extract_answer_skips_a_multiline_prompt_echo():
    prompt = "Plot run 465\nCRITICAL: save the plot as plot.json."
    stdout = (
        f"Loading...\nStarting agent with query: {prompt}\n"
        "Plot saved as plot.json\nAgent finished successfully.\n"
    )

    assert extract_answer(stdout, prompt) == "Plot saved as plot.json"
    assert extract_answer("crashed before starting", prompt) == (
        "crashed before starting"
    )


@pytest.mark.parametrize(
    "text, expected",
    [
        ("Cl max is 1.65 at an AOA of 24.9 deg", True),
        ("Cl max is 1.6 at an AOA of 24.9 deg", False),
        ("unknown", False),
    ],
)
def test_mentions_values(text, expected):
    assert mentions_values(text, [(1.65, 0.01), (24.9, 0.5)]) is expected


def test_plotted_data_ignores_trace_order_and_styling():
    plot = {"data": [TRACE, OTHER_TRACE]}
    restyled = {"data": [{**OTHER_TRACE, "name": "Run 2"}, {**TRACE, "mode": "lines"}]}

    assert plotted_data(plot) == plotted_data(restyled)
    assert plotted_data(plot) != plotted_data({"data": [TRACE]})


@pytest.mark.parametrize("text, expected", [("unknown", True), ("Run 465: ...", False)])
def test_grade_answer_unknown_case(text, expected):
    assert grade_answer(Answer(text), "unknown", {}, None) is expected


def test_grade_answer_text_tool_needs_the_same_numbers():
    inputs = {"run_id": 465}
    right = expected_answer("extract_run_data", inputs)
    wrong = expected_answer("extract_run_data", {"run_id": 470})

    assert grade_answer(right, "extract_run_data", inputs, None)
    assert not grade_answer(wrong, "extract_run_data", inputs, None)
    assert not grade_answer(Answer("unknown"), "extract_run_data", inputs, None)


def test_grade_answer_plot_tool_needs_the_same_plotted_data():
    inputs = {"run_ids": [438, 465], "target_alphas": [20.0]}
    reordered = expected_answer(
        "plot_pressure_distribution", {"run_ids": [465, 438], "target_alphas": [20.0]}
    )
    one_run = expected_answer(
        "plot_pressure_distribution", {"run_ids": [465], "target_alphas": [20.0]}
    )

    assert grade_answer(reordered, "plot_pressure_distribution", inputs, None)
    assert not grade_answer(one_run, "plot_pressure_distribution", inputs, None)
    assert not grade_answer(
        Answer("unknown"), "plot_pressure_distribution", inputs, None
    )
