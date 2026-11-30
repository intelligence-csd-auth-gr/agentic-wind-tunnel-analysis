import pandas as pd
import pytest

from evals.references import (
    REFERENCE_FUNCTIONS,
    best_run_by_max_cl,
    check_references,
    clean_vs_dirty_drag,
    format_checks,
    max_cl_of_run,
)
from evals.result_eval import DATA_PATH
from evals.router_eval import CASES_PATH, DEFAULT_DATA_FILE, EvalCase, load_cases

SAMPLES = pd.DataFrame(
    {
        "RunNo": [465, 465, 465, 467, 474, 475],
        "Cl": [1.2, 1.6, 1.4, 2.0, 0.9, 1.0],
        "AOA (deg)": [20.0, 24.0, 22.0, 25.0, 14.0, 15.0],
        "Cdp": [0.1, 0.2, 0.3, 0.4, 0.08, 0.12],
        "Degree": [" 20 degree mean angle"] * 4 + [" 14 degree mean angle"] * 2,
        "Type": ["Clean", "Clean", "Clean", "Clean", "Clean", "Dirty"],
    }
)
# Two values no reference function returns for SAMPLES
WRONG_REFERENCE = [{"value": -1.0, "tolerance": 0.0}] * 2


def test_reference_functions_compute_their_definitions():
    assert max_cl_of_run(SAMPLES) == [1.6, 24.0]
    assert best_run_by_max_cl(SAMPLES) == [467, 2.0]
    assert clean_vs_dirty_drag(SAMPLES) == [0.08, 0.12]


def test_bundled_references_match_the_data():
    df = pd.read_csv(DATA_PATH / DEFAULT_DATA_FILE)
    checks = check_references(load_cases(CASES_PATH), df)

    assert {check.case_id for check in checks} == set(REFERENCE_FUNCTIONS)
    assert all(check.ok for check in checks), format_checks(checks)


def reference_case(
    case_id: str, reference: list[dict[str, float]] = WRONG_REFERENCE
) -> EvalCase:
    return EvalCase(
        id=case_id, query="", tool="unknown", inputs={}, reference=reference
    )


def test_check_references_flags_a_value_outside_its_tolerance():
    cases = [reference_case(case_id) for case_id in REFERENCE_FUNCTIONS]

    checks = check_references(cases, SAMPLES)

    assert not any(check.ok for check in checks)
    assert "FAIL" in format_checks(checks)


@pytest.mark.parametrize(
    ("case_id", "reference", "message"),
    [
        ("new_tool_other", [{"value": 1.0, "tolerance": 0.0}], "no function for"),
        ("new_tool_max_cl", [{"value": 1.6, "tolerance": 0.0}], "computes 2"),
    ],
)
def test_check_references_rejects_mismatched_cases(case_id, reference, message):
    cases = [
        reference_case(other) for other in REFERENCE_FUNCTIONS if other != case_id
    ] + [reference_case(case_id, reference)]

    with pytest.raises(ValueError, match=message):
        check_references(cases, SAMPLES)
