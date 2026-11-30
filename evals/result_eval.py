"""End-to-end result checks for the router evaluation.

Runs the real agent command, the same one the Streamlit UI runs, and checks the
answer the user would get back:

- A case with reference values passes if the answer mentions every one of them.
- An ``unknown`` case passes if the agent answers "unknown".
- Any other case passes if the agent gives the same answer as calling the expected
  tool directly with the expected inputs: the same numbers for a text answer, the
  same plotted data for a plot.

Each agent call runs in its own temporary folder, so plot files never overwrite
the ones the Streamlit UI shows.
"""

import contextlib
import json
import os
import re
import subprocess
import sys
import tempfile
from collections import Counter
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from app.app_utils.advanced_aero_tools import (
    compare_integrated_vs_reported,
    plot_aerodynamic_efficiency,
    plot_center_of_pressure,
    plot_pressure_distribution,
    plot_pressure_time_window,
)
from app.app_utils.data_tools import extract_run_data, get_run_metadata
from app.app_utils.plot_tools import plot_runs_comparison, plot_time_trend
from app.constants import AGENT_SCRIPT, DATA_DIR, PLOT_JSON

REPO_DIR = Path(__file__).resolve().parents[1]
AGENT_PATH = REPO_DIR / "app" / AGENT_SCRIPT
DATA_PATH = REPO_DIR / DATA_DIR
AGENT_TIMEOUT_S = 600

# Lines agent.py prints around its answer; the Streamlit UI looks for the same ones
ANSWER_START_MARKER = "Starting agent with query:"
ANSWER_END_MARKER = "Agent finished successfully."
UNKNOWN_TOOL = "unknown"
# What agent.py answers when the router picks the unknown tool
UNKNOWN_ANSWER = "unknown"
TOOL_ERROR_PREFIX = "Error"

NUMBER_PATTERN = re.compile(r"-?\d+(?:\.\d+)?(?:[eE][-+]?\d+)?")
# Both sides of a direct-tool comparison come from the same code, so numbers
# must match exactly up to float formatting
EXACT_TOLERANCE = 1e-9
# Trace fields holding the plotted data; colours, names and layout are ignored
PLOT_DATA_KEYS = ("x", "y", "z")
ANSWER_PREVIEW_CHARS = 200


@dataclass
class Answer:
    """What the agent or a tool gave back.

    Attributes:
        text: The text answer.
        plot: The Plotly figure saved as plot.json, if one was produced.
    """

    text: str
    plot: dict[str, Any] | None = None


@dataclass
class ResultCheck:
    """The outcome of checking one end-to-end answer.

    Attributes:
        correct: Whether the answer was right.
        answer: Start of the agent's text answer, for the failure report.
    """

    correct: bool
    answer: str


def _plot_filtered_csv(
    plot: Callable[[pd.DataFrame], str], run_id: int | None, data_file: str
) -> str:
    """Filters a dataset to one run, or keeps all runs, and plots it."""
    df = pd.read_csv(DATA_PATH / data_file)
    if run_id is not None:
        df["RunNo"] = pd.to_numeric(df["RunNo"], errors="coerce")
        df = df[df["RunNo"] == run_id].copy()
    return plot(df)


# How each tool node in agent.py calls its tool. Keep in sync with agent.py.
EXPECTED_TOOL_CALLS: dict[str, Callable[[dict[str, Any]], str]] = {
    "extract_run_data": lambda i: extract_run_data(i["run_id"]),
    "get_run_metadata": lambda i: get_run_metadata(i["run_id"]),
    "plot_time_trend": lambda i: plot_time_trend(i["run_id"], ""),
    "compare_integrated_vs_reported": lambda i: compare_integrated_vs_reported(
        i["run_id"], ""
    ),
    "plot_runs_comparison": lambda i: plot_runs_comparison(i["run_ids"], ""),
    "plot_pressure_distribution": lambda i: plot_pressure_distribution(
        i["run_ids"], i["target_alphas"], ""
    ),
    "plot_pressure_time_window": lambda i: plot_pressure_time_window(
        i["run_ids"], i["time_start"], i["time_end"]
    ),
    "plot_center_of_pressure": lambda i: _plot_filtered_csv(
        plot_center_of_pressure, i["run_id"], i["data_file"]
    ),
    "plot_aerodynamic_efficiency": lambda i: _plot_filtered_csv(
        plot_aerodynamic_efficiency, i["run_id"], i["data_file"]
    ),
}


def extract_answer(stdout: str, prompt: str) -> str:
    """Returns the agent's answer from its output.

    agent.py echoes the whole prompt after the start marker. The prompt spans
    several lines, so the echo is cut as a whole rather than line by line.

    Args:
        stdout: Everything agent.py printed.
        prompt: The prompt it was given.

    Returns:
        The text between the echoed prompt and the end marker, or the whole output
        if the echo is missing.
    """
    _, echoed, after_echo = stdout.partition(f"{ANSWER_START_MARKER} {prompt}")
    answer, _, _ = (after_echo if echoed else stdout).partition(ANSWER_END_MARKER)
    return answer.strip()


def _read_answer(workdir: Path, text: str) -> Answer:
    plot_path = workdir / PLOT_JSON
    plot = json.loads(plot_path.read_text()) if plot_path.exists() else None
    return Answer(text=text, plot=plot)


def ask_agent(prompt: str, data_files: tuple[str, ...]) -> Answer:
    """Runs agent.py on a prompt the way the Streamlit UI does.

    The model comes from the LLM_* environment variables of this process.

    Args:
        prompt: The full prompt, including the UI's prefix and suffix.
        data_files: Dataset names passed with --data-files.

    Returns:
        The agent's text answer and plot.

    Raises:
        RuntimeError: If agent.py exits with an error.
        subprocess.TimeoutExpired: If the agent takes longer than AGENT_TIMEOUT_S.
    """
    with tempfile.TemporaryDirectory() as tmp:
        workdir = Path(tmp)
        (workdir / DATA_DIR).symlink_to(DATA_PATH)
        command = [
            sys.executable,
            "-u",
            str(AGENT_PATH),
            "--data-files",
            *data_files,
            "--query",
            prompt,
        ]
        completed = subprocess.run(
            command,
            cwd=workdir,
            env=os.environ.copy(),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            timeout=AGENT_TIMEOUT_S,
        )
        if completed.returncode != 0:
            last_line = completed.stdout.strip().splitlines()[-1:] or [""]
            raise RuntimeError(
                f"agent.py exited with code {completed.returncode}: {last_line[0]}"
            )
        return _read_answer(workdir, extract_answer(completed.stdout, prompt))


def expected_answer(tool: str, inputs: dict[str, Any]) -> Answer:
    """Calls a tool directly with the expected inputs, as its agent node would.

    Raises:
        ValueError: If the tool returns an error, which means the case is broken.
    """
    with tempfile.TemporaryDirectory() as tmp, contextlib.chdir(tmp):
        text = EXPECTED_TOOL_CALLS[tool](inputs)
        answer = _read_answer(Path(tmp), text)
    if answer.plot is None and text.startswith(TOOL_ERROR_PREFIX):
        raise ValueError(f"Expected tool {tool}{inputs} failed: {text}")
    return answer


def numbers_in(text: str) -> list[float]:
    """Returns every number written in a text."""
    return [float(match) for match in NUMBER_PATTERN.findall(text)]


def mentions_values(text: str, values: list[tuple[float, float]]) -> bool:
    """Checks that a text mentions every (value, tolerance) pair."""
    found = numbers_in(text)
    return all(
        any(abs(number - value) <= tolerance for number in found)
        for value, tolerance in values
    )


def plotted_data(plot: dict[str, Any]) -> Counter[str]:
    """Returns the data of every trace, ignoring trace order and styling."""
    return Counter(
        json.dumps({key: trace.get(key) for key in PLOT_DATA_KEYS}, sort_keys=True)
        for trace in plot.get("data", [])
    )


def grade_answer(
    answer: Answer,
    tool: str,
    inputs: dict[str, Any],
    reference: list[dict[str, float]] | None,
) -> bool:
    """Decides whether an agent's answer is right for a case.

    Args:
        answer: What the agent gave back.
        tool: The case's expected tool.
        inputs: The case's expected tool inputs.
        reference: Values the answer must mention, if the case has them.

    Returns:
        Whether the answer is right.
    """
    if reference is not None:
        return mentions_values(
            answer.text, [(r["value"], r["tolerance"]) for r in reference]
        )
    if tool == UNKNOWN_TOOL:
        return answer.text.strip().lower() == UNKNOWN_ANSWER

    expected = expected_answer(tool, inputs)
    if expected.plot is not None:
        return answer.plot is not None and plotted_data(answer.plot) == plotted_data(
            expected.plot
        )
    expected_numbers = [(n, EXACT_TOLERANCE) for n in numbers_in(expected.text)]
    return mentions_values(answer.text, expected_numbers)


def check_result(
    prompt: str,
    data_files: tuple[str, ...],
    tool: str,
    inputs: dict[str, Any],
    reference: list[dict[str, float]] | None,
) -> ResultCheck:
    """Runs the agent end to end on one case and grades its answer."""
    answer = ask_agent(prompt, data_files)
    return ResultCheck(
        correct=grade_answer(answer, tool, inputs, reference),
        answer=answer.text[:ANSWER_PREVIEW_CHARS],
    )
