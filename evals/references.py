"""Ground truth for the cases no tool can answer yet.

Each case in router_cases.json with a "reference" lists values the agent's final
answer must mention. This module computes those values straight from the measured
data with plain pandas, independently of the agent's tools, so they can be checked
again whenever the dataset or a case changes.

Each function documents the definition it uses (e.g. "maximum Cl" is the highest
single sample), since another reasonable definition gives different numbers.

Example:
    uv run python -m evals.references
"""

from collections.abc import Callable
from dataclasses import dataclass

import pandas as pd

from evals.result_eval import DATA_PATH
from evals.router_eval import CASES_PATH, DEFAULT_DATA_FILE, EvalCase, load_cases

MAX_CL_RUN = 465
DRAG_COMPARISON_ANGLE = "14 degree mean angle"
CLEAN_TYPE = "Clean"
DIRTY_TYPE = "Dirty"


@dataclass
class ReferenceCheck:
    """One stored reference value next to the value computed from the data.

    Attributes:
        case_id: Case the value belongs to.
        stored: Value written in the cases file.
        tolerance: How far an answer may be from the stored value.
        computed: Value computed from the data.
    """

    case_id: str
    stored: float
    tolerance: float
    computed: float

    @property
    def ok(self) -> bool:
        """Whether the computed value is within tolerance of the stored one."""
        return abs(self.computed - self.stored) <= self.tolerance


def max_cl_of_run(df: pd.DataFrame) -> list[float]:
    """Highest Cl sample of run 465 and the angle of attack of that sample.

    Uses single samples, not a phase average, so on these oscillating runs it is a
    peak during the pitch cycle rather than a steady-state CL_max.
    """
    run = df[df["RunNo"] == MAX_CL_RUN]
    peak = run["Cl"].idxmax()
    return [float(run.loc[peak, "Cl"]), float(run.loc[peak, "AOA (deg)"])]


def best_run_by_max_cl(df: pd.DataFrame) -> list[float]:
    """Run whose highest Cl sample is the highest of all runs, and that Cl."""
    max_cl_by_run = df.groupby("RunNo")["Cl"].max()
    return [float(max_cl_by_run.idxmax()), float(max_cl_by_run.max())]


def clean_vs_dirty_drag(df: pd.DataFrame) -> list[float]:
    """Mean Cdp of the clean and of the dirty runs at the 14 degree mean angle.

    Averages every sample of every run of each type, so longer runs weigh more.
    """
    # Degree labels in the CSV start with a space
    at_angle = df[df["Degree"].str.strip() == DRAG_COMPARISON_ANGLE]
    mean_cdp = at_angle.groupby("Type")["Cdp"].mean()
    return [float(mean_cdp[CLEAN_TYPE]), float(mean_cdp[DIRTY_TYPE])]


# Values in the same order as each case's reference list
REFERENCE_FUNCTIONS: dict[str, Callable[[pd.DataFrame], list[float]]] = {
    "new_tool_max_cl": max_cl_of_run,
    "new_tool_best_run": best_run_by_max_cl,
    "new_tool_clean_vs_dirty_drag": clean_vs_dirty_drag,
}


def check_references(cases: list[EvalCase], df: pd.DataFrame) -> list[ReferenceCheck]:
    """Computes every case's reference values and pairs them with the stored ones.

    Args:
        cases: The evaluation cases; cases without a reference are skipped.
        df: The measured data.

    Returns:
        One check per reference value, in case and reference order.

    Raises:
        ValueError: If a case with a reference has no function in
            REFERENCE_FUNCTIONS or the other way round, or a function returns a
            different number of values than the case lists.
    """
    with_reference = {case.id: case for case in cases if case.reference is not None}
    if set(with_reference) != set(REFERENCE_FUNCTIONS):
        raise ValueError(
            "Cases with a reference and REFERENCE_FUNCTIONS differ: "
            f"no function for {sorted(set(with_reference) - set(REFERENCE_FUNCTIONS))}, "
            f"no case for {sorted(set(REFERENCE_FUNCTIONS) - set(with_reference))}."
        )

    checks = []
    for case_id, case in with_reference.items():
        computed = REFERENCE_FUNCTIONS[case_id](df)
        if len(computed) != len(case.reference):
            raise ValueError(
                f"Case '{case_id}': the case lists {len(case.reference)} values, "
                f"its function computes {len(computed)}."
            )
        checks.extend(
            ReferenceCheck(case_id, entry["value"], entry["tolerance"], value)
            for entry, value in zip(case.reference, computed, strict=True)
        )
    return checks


def format_checks(checks: list[ReferenceCheck]) -> str:
    """Formats the checks as a table with one row per reference value."""
    header = ("Case", "Stored", "Tolerance", "Computed", "")
    rows = [header] + [
        (
            check.case_id,
            f"{check.stored:g}",
            f"{check.tolerance:g}",
            f"{check.computed:.6g}",
            "ok" if check.ok else "FAIL",
        )
        for check in checks
    ]
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True))
        for row in rows
    )


def main() -> None:
    """Checks the reference values in the cases file against the data."""
    df = pd.read_csv(DATA_PATH / DEFAULT_DATA_FILE)
    checks = check_references(load_cases(CASES_PATH), df)
    print(format_checks(checks))
    failed = sum(not check.ok for check in checks)
    if failed:
        raise SystemExit(
            f"\n{failed} reference value(s) no longer match the data. "
            f"Update them in {CASES_PATH.name} with the computed values."
        )


if __name__ == "__main__":
    main()
