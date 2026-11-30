"""Router evaluation: scores routing decisions on a fixed set of test prompts.

Every case is sent to the router configured by the LLM_* environment variables,
wrapped in the same prefix and suffix the Streamlit UI adds. The results are saved
together with the model, request options and hashes of the cases and system
prompt, so runs of different models can be compared later.

With --end-to-end, each case also runs through the whole agent and its final
answer is checked (see result_eval).

Example:
    LLM_BACKEND=openai_compat LLM_MODEL=qwen3.5:4b \\
        uv run python -m evals.router_eval --end-to-end
    uv run python -m evals.router_eval --compare
"""

import argparse
import hashlib
import json
import re
import statistics
from collections.abc import Callable
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from app.app_utils.router_llm import (
    AeroRoutingDecision,
    LLMConfig,
    RouterResult,
    classify_intent,
)
from app.constants import (
    GEMINI_BACKEND,
    QUERY_PREFIX,
    QUERY_SUFFIX,
    ROUTER_SYSTEM_PROMPT,
    SEED,
    TEMPERATURE,
    XC_LOCATIONS_FILE,
)
from evals.result_eval import ResultCheck, check_result

EVALS_DIR = Path(__file__).resolve().parent
CASES_PATH = EVALS_DIR / "router_cases.json"
RESULTS_DIR = EVALS_DIR / "results"
RESULTS_TIMESTAMP_FORMAT = "%Y%m%dT%H%M%SZ"

# The dataset the UI loads by default; also the fallback file of the center of
# pressure and efficiency nodes in agent.py
DEFAULT_DATA_FILE = "merged_data_L303.csv"
EVAL_DATA_FILES = (DEFAULT_DATA_FILE, XC_LOCATIONS_FILE)

# Inputs each tool node actually uses, after router_node has filled run_id/run_ids
# and target_alpha/target_alphas from each other. Keep in sync with agent.py.
TOOL_INPUTS: dict[str, tuple[str, ...]] = {
    "extract_run_data": ("run_id",),
    "get_run_metadata": ("run_id",),
    "plot_time_trend": ("run_id",),
    "compare_integrated_vs_reported": ("run_id",),
    "plot_runs_comparison": ("run_ids",),
    "plot_pressure_distribution": ("run_ids", "target_alphas"),
    "plot_pressure_time_window": ("run_ids", "time_start", "time_end"),
    "plot_center_of_pressure": ("run_id", "data_file"),
    "plot_aerodynamic_efficiency": ("run_id", "data_file"),
    "unknown": (),
}
REFERENCE_KEYS = {"value", "tolerance"}


@dataclass
class EvalCase:
    """A test prompt, the routing it should produce and how to check its answer.

    Attributes:
        id: Short unique name of the case.
        query: The question as a user would type it in the UI.
        tool: Expected tool name.
        inputs: Expected tool inputs, one key per entry of TOOL_INPUTS[tool].
        reference: Values the final answer must mention, each a dict with "value"
            and "tolerance". Without it, the answer is compared with the expected
            tool's own answer.
        graded: False if the final answer can't be checked automatically yet.
    """

    id: str
    query: str
    tool: str
    inputs: dict[str, Any]
    reference: list[dict[str, float]] | None = None
    graded: bool = True


@dataclass
class CaseResult:
    """The outcome of one case.

    Attributes:
        id: Name of the case.
        expected_tool: Tool the case expects.
        expected_inputs: Tool inputs the case expects, normalized.
        predicted_tool: Tool the router chose, or None if the call failed.
        predicted_inputs: Tool inputs the router produced, or None if the call failed.
        tool_correct: Whether the router chose the expected tool.
        correct: Whether both the tool and all its inputs are right.
        latency_s: Router call duration.
        prompt_tokens: Prompt token count reported by the server.
        completion_tokens: Completion token count reported by the server.
        raw_text: The model's raw answer.
        error: Why the call failed, if it did.
        result_correct: Whether the agent's final answer was right, or None if it
            wasn't checked.
        answer: Start of the agent's final answer.
        result_error: Why the end-to-end run failed, if it did.
    """

    id: str
    expected_tool: str
    expected_inputs: dict[str, Any]
    predicted_tool: str | None = None
    predicted_inputs: dict[str, Any] | None = None
    tool_correct: bool = False
    correct: bool = False
    latency_s: float | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    raw_text: str | None = None
    error: str | None = None
    result_correct: bool | None = None
    answer: str | None = None
    result_error: str | None = None


def load_cases(path: Path) -> list[EvalCase]:
    """Loads and validates the evaluation cases.

    Args:
        path: JSON file with a list of cases.

    Returns:
        The cases, in file order.

    Raises:
        ValueError: If a case has missing or extra fields, an unknown tool, inputs
            that don't match the tool, an invalid reference, or a duplicate id.
    """
    cases = []
    for item in json.loads(path.read_text()):
        try:
            case = EvalCase(**item)
        except TypeError as e:
            raise ValueError(f"Invalid case {item}: {e}") from e
        if case.tool not in TOOL_INPUTS:
            raise ValueError(f"Case '{case.id}': unknown tool '{case.tool}'.")
        if set(case.inputs) != set(TOOL_INPUTS[case.tool]):
            raise ValueError(
                f"Case '{case.id}': inputs must have keys "
                f"{sorted(TOOL_INPUTS[case.tool])}, got {sorted(case.inputs)}."
            )
        if case.reference is not None:
            validate_reference(case)
        cases.append(case)

    ids = [case.id for case in cases]
    duplicates = sorted({case_id for case_id in ids if ids.count(case_id) > 1})
    if duplicates:
        raise ValueError(f"Duplicate case ids: {', '.join(duplicates)}.")
    return cases


def validate_reference(case: EvalCase) -> None:
    """Checks that a case's reference values are well formed.

    Raises:
        ValueError: If the reference is empty, an entry isn't exactly a value and
            a non-negative tolerance, or the case is also marked as not graded.
    """
    if not case.graded:
        raise ValueError(f"Case '{case.id}': a reference needs graded to be true.")
    if not case.reference:
        raise ValueError(f"Case '{case.id}': reference must not be empty.")
    for entry in case.reference:
        if set(entry) != REFERENCE_KEYS or entry["tolerance"] < 0:
            raise ValueError(
                f"Case '{case.id}': each reference entry needs a value and a "
                f"non-negative tolerance, got {entry}."
            )


def build_prompt(query: str) -> str:
    """Wraps a query the way the Streamlit UI does before it reaches the router."""
    return QUERY_PREFIX.format(files=", ".join(EVAL_DATA_FILES)) + query + QUERY_SUFFIX


def normalize_inputs(inputs: dict[str, Any]) -> dict[str, Any]:
    """Sorts list inputs, since run and angle order doesn't change the result."""
    return {
        name: sorted(value) if isinstance(value, list) else value
        for name, value in inputs.items()
    }


def tool_inputs(decision: AeroRoutingDecision) -> dict[str, Any]:
    """Returns the inputs the chosen tool node will receive for a decision.

    Mirrors how router_node fills missing fields, so equivalent answers score the
    same: run_id=12 and run_ids=[12] both give a pressure plot of run 12.

    Args:
        decision: The router's decision.

    Returns:
        The normalized inputs listed in TOOL_INPUTS for the chosen tool.
    """
    run_id = decision.run_id
    if run_id is None and decision.run_ids:
        run_id = decision.run_ids[0]
    run_ids = decision.run_ids or (
        [decision.run_id] if decision.run_id is not None else None
    )
    target_alphas = decision.target_alphas or (
        [decision.target_alpha] if decision.target_alpha is not None else None
    )
    available = {
        "run_id": run_id,
        "run_ids": run_ids,
        "target_alphas": target_alphas,
        "time_start": decision.time_start,
        "time_end": decision.time_end,
        "data_file": decision.data_files[0]
        if decision.data_files
        else DEFAULT_DATA_FILE,
    }
    return normalize_inputs(
        {name: available[name] for name in TOOL_INPUTS[decision.tool_name]}
    )


def score_case(case: EvalCase, result: RouterResult) -> CaseResult:
    """Compares one router result with what the case expects."""
    expected_inputs = normalize_inputs(case.inputs)
    predicted_inputs = tool_inputs(result.decision)
    tool_correct = result.decision.tool_name == case.tool
    return CaseResult(
        id=case.id,
        expected_tool=case.tool,
        expected_inputs=expected_inputs,
        predicted_tool=result.decision.tool_name,
        predicted_inputs=predicted_inputs,
        tool_correct=tool_correct,
        correct=tool_correct and predicted_inputs == expected_inputs,
        latency_s=result.latency_s,
        prompt_tokens=result.prompt_tokens,
        completion_tokens=result.completion_tokens,
        raw_text=result.raw_text,
    )


def run_eval(
    cases: list[EvalCase],
    classify: Callable[[str], RouterResult],
    check: Callable[[EvalCase], ResultCheck] | None = None,
) -> list[CaseResult]:
    """Runs every case through the router and scores it.

    Args:
        cases: The cases to run.
        classify: Sends a prompt to the router and returns its result.
        check: Runs a case end to end and grades the final answer. If None, only
            the routing is scored.

    Returns:
        One result per case, in the same order.
    """
    results = []
    for number, case in enumerate(cases, start=1):
        # One failed call (timeout, invalid JSON, agent crash) counts as a wrong
        # answer instead of stopping the whole run
        try:
            result = score_case(case, classify(build_prompt(case.query)))
        except Exception as e:
            result = CaseResult(
                id=case.id,
                expected_tool=case.tool,
                expected_inputs=normalize_inputs(case.inputs),
                error=f"{type(e).__name__}: {e}",
            )
        if check is not None and case.graded:
            try:
                outcome = check(case)
                result.result_correct, result.answer = outcome.correct, outcome.answer
            except Exception as e:
                result.result_correct = False
                result.result_error = f"{type(e).__name__}: {e}"

        status = f"route {'ok' if result.correct else 'FAIL':4}"
        if check is not None:
            status += f"  result {format_check(result.result_correct):4}"
        print(f"[{number}/{len(cases)}] {status}  {case.id}", flush=True)
        results.append(result)
    return results


def check_case_result(case: EvalCase) -> ResultCheck:
    """Runs one case through the whole agent and grades its final answer."""
    return check_result(
        build_prompt(case.query),
        EVAL_DATA_FILES,
        case.tool,
        case.inputs,
        case.reference,
    )


def format_check(correct: bool | None) -> str:
    """Formats a check outcome as ok, FAIL, or - when it wasn't checked."""
    if correct is None:
        return "-"
    return "ok" if correct else "FAIL"


def summarize(results: list[CaseResult]) -> dict[str, Any]:
    """Computes accuracy, latency and token statistics over all cases."""
    latencies = [r.latency_s for r in results if r.latency_s is not None]
    completion_tokens = [
        r.completion_tokens for r in results if r.completion_tokens is not None
    ]
    return {
        "cases": len(results),
        "correct": sum(r.correct for r in results),
        "tool_correct": sum(r.tool_correct for r in results),
        "errors": sum(r.error is not None for r in results),
        "result_correct": sum(r.result_correct is True for r in results),
        "result_graded": sum(r.result_correct is not None for r in results),
        "median_latency_s": statistics.median(latencies) if latencies else None,
        "max_latency_s": max(latencies, default=None),
        "mean_completion_tokens": statistics.mean(completion_tokens)
        if completion_tokens
        else None,
    }


def sha256_of(text: str) -> str:
    """Returns the hex SHA-256 of a string."""
    return hashlib.sha256(text.encode()).hexdigest()


def run_metadata(config: LLMConfig, cases_path: Path, started: datetime) -> dict:
    """Collects every parameter that affects the results.

    The API key is left out on purpose so results files are safe to share.
    """
    return {
        "timestamp": started.isoformat(timespec="seconds"),
        "backend": config.backend,
        "model": config.model,
        "base_url": None if config.backend == GEMINI_BACKEND else config.base_url,
        "extra_body": config.extra_body,
        "timeout_s": config.timeout,
        "temperature": TEMPERATURE,
        "seed": SEED,
        "cases_file": cases_path.name,
        "cases_sha256": sha256_of(cases_path.read_text()),
        "system_prompt_sha256": sha256_of(ROUTER_SYSTEM_PROMPT),
    }


def save_results(
    metadata: dict, summary: dict, results: list[CaseResult], results_dir: Path
) -> Path:
    """Writes one run to a JSON file named after its start time and model.

    Returns:
        The path of the written file.
    """
    started = datetime.fromisoformat(metadata["timestamp"])
    model_slug = re.sub(r"[^A-Za-z0-9.-]+", "-", metadata["model"])
    path = (
        results_dir / f"{started.strftime(RESULTS_TIMESTAMP_FORMAT)}_{model_slug}.json"
    )
    results_dir.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": metadata,
        "summary": summary,
        "results": [asdict(r) for r in results],
    }
    path.write_text(json.dumps(payload, indent=2))
    return path


def format_failures(results: list[CaseResult]) -> str:
    """Lists every failed case with what was expected and what came back."""
    lines = []
    for r in results:
        problems = []
        if not r.correct:
            expected = f"{r.expected_tool} {r.expected_inputs}"
            got = r.error or f"{r.predicted_tool} {r.predicted_inputs}"
            problems.append(f"    expected: {expected}\n    got:      {got}")
        if r.result_correct is False:
            problems.append(f"    answer:   {r.result_error or repr(r.answer)}")
        if problems:
            lines.append(f"- {r.id}\n" + "\n".join(problems))
    return "\n".join(lines) or "No failures."


def format_score(count: int, total: int) -> str:
    """Formats a count as 'count/total (percent)'."""
    return f"{count}/{total} ({count / total:.0%})" if total else "-"


def format_comparison(runs: list[dict]) -> str:
    """Formats saved runs as a table, best accuracy first."""
    header = (
        "Model",
        "Backend",
        "Correct",
        "Right tool",
        "Result",
        "Median s",
        "Errors",
        "Options",
    )
    rows = [header]
    for run in sorted(runs, key=lambda r: r["summary"]["correct"], reverse=True):
        meta, summary = run["metadata"], run["summary"]
        latency = summary["median_latency_s"]
        rows.append(
            (
                meta["model"],
                meta["backend"],
                format_score(summary["correct"], summary["cases"]),
                format_score(summary["tool_correct"], summary["cases"]),
                # Routing-only runs, including ones saved before end-to-end checks
                # existed, have no graded results
                format_score(
                    summary.get("result_correct", 0), summary.get("result_graded", 0)
                ),
                f"{latency:.1f}" if latency is not None else "-",
                str(summary["errors"]),
                json.dumps(meta["extra_body"]) if meta["extra_body"] else "",
            )
        )
    widths = [max(len(row[i]) for row in rows) for i in range(len(header))]
    return "\n".join(
        "  ".join(cell.ljust(width) for cell, width in zip(row, widths, strict=True))
        for row in rows
    )


def main() -> None:
    """Runs the evaluation, or compares saved runs with --compare."""
    parser = argparse.ArgumentParser(description="Evaluate the router LLM.")
    parser.add_argument(
        "--compare",
        nargs="*",
        type=Path,
        metavar="RESULTS_FILE",
        help=f"Compare saved runs instead of running (default: all in {RESULTS_DIR}).",
    )
    parser.add_argument(
        "--end-to-end",
        action="store_true",
        help="Also run each case through the whole agent and check its answer.",
    )
    args = parser.parse_args()

    if args.compare is not None:
        paths = args.compare or sorted(RESULTS_DIR.glob("*.json"))
        if not paths:
            raise SystemExit(f"No results to compare in {RESULTS_DIR}.")
        print(format_comparison([json.loads(p.read_text()) for p in paths]))
        return

    config = LLMConfig.from_env()
    cases = load_cases(CASES_PATH)
    metadata = run_metadata(config, CASES_PATH, datetime.now(UTC))
    metadata["end_to_end"] = args.end_to_end
    print(f"Evaluating {config.backend} / {config.model} on {len(cases)} cases")

    check = check_case_result if args.end_to_end else None
    results = run_eval(cases, lambda prompt: classify_intent(prompt, config), check)
    summary = summarize(results)
    # A run where no call succeeded measures the server, not the model, and would
    # show up as a 0% model in --compare
    if summary["errors"] == summary["cases"]:
        raise SystemExit(
            f"Every case failed ({results[0].error}). "
            "Is the model server running? Nothing was saved."
        )
    path = save_results(metadata, summary, results, RESULTS_DIR)

    print(f"\nFailures:\n{format_failures(results)}\n")
    print(f"Correct:    {format_score(summary['correct'], summary['cases'])}")
    print(f"Right tool: {format_score(summary['tool_correct'], summary['cases'])}")
    if summary["result_graded"]:
        result_score = format_score(summary["result_correct"], summary["result_graded"])
        not_graded = summary["cases"] - summary["result_graded"]
        print(f"Result:     {result_score}, {not_graded} not graded")
    if summary["median_latency_s"] is not None:
        print(f"Median latency: {summary['median_latency_s']:.1f} s")
    print(f"Saved to {path}")


if __name__ == "__main__":
    main()
