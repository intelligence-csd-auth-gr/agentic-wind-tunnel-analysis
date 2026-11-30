import os
from typing import Any

import pandas as pd
from google.adk.agents.context import Context
from google.adk.apps import App
from google.adk.events import Event
from google.adk.workflow import START, Edge, Workflow, node
from google.genai import types
from pydantic import BaseModel

from app.app_utils.advanced_aero_tools import (
    compare_integrated_vs_reported,
    plot_aerodynamic_efficiency,
    plot_center_of_pressure,
    plot_pressure_distribution,
    plot_pressure_time_window,
)

# Import aerodynamic tools
from app.app_utils.data_tools import extract_run_data, get_run_metadata
from app.app_utils.plot_tools import plot_runs_comparison, plot_time_trend
from app.app_utils.router_llm import classify_intent


def resolve_data_file(filename: str) -> str:
    """Resolves the path to a given filename in a robust manner."""
    current_dir = os.path.dirname(os.path.abspath(__file__))
    possible_paths = [
        os.path.abspath(os.path.join(current_dir, "data", filename)),
        os.path.abspath(os.path.join(current_dir, "..", "data", filename)),
        os.path.abspath(os.path.join(current_dir, "..", "..", "data", filename)),
        os.path.abspath(os.path.join(current_dir, "..", "..", "..", "data", filename)),
        os.path.abspath(os.path.join(os.getcwd(), "data", filename)),
        os.path.abspath(os.path.join(os.getcwd(), "..", "data", filename)),
    ]
    for path in possible_paths:
        if os.path.exists(path):
            return path
    # Fallback
    return os.path.join("data", filename)



# Define Workflow state schema
class AeroState(BaseModel):
    run_id: int | None = None
    run_ids: list[int] | None = None
    target_alpha: float | None = None
    target_alphas: list[float] | None = None
    time_start: float | None = None
    time_end: float | None = None
    output_filename: str | None = None
    result: str | None = None
    data_files: list[str] | None = None


def extract_text(node_input: Any) -> str:
    """Helper to extract text content from various types of inputs."""
    if not node_input:
        return ""
    if isinstance(node_input, str):
        return node_input
    if hasattr(node_input, "parts") and node_input.parts:
        parts_text = []
        for part in node_input.parts:
            if hasattr(part, "text") and part.text:
                parts_text.append(part.text)
        return "".join(parts_text)
    if isinstance(node_input, dict):
        parts = node_input.get("parts", [])
        if parts:
            parts_text = []
            for part in parts:
                if isinstance(part, dict) and "text" in part:
                    parts_text.append(part["text"])
                elif hasattr(part, "text") and part.text:
                    parts_text.append(part.text)
            return "".join(parts_text)
    return str(node_input)


# --- Workflow Graph Nodes ---

@node
async def router_node(ctx: Context, node_input: Any = None):
    """Router node that acts as the intent classifier and extracts parameters."""
    prompt = extract_text(node_input)
    if not prompt:
        res = "Please provide a query for the Ohio Aerodynamic Agent."
        ctx.output = res
        yield Event(content=types.Content(role="model", parts=[types.Part.from_text(text=res)]))
        return

    try:
        decision = classify_intent(prompt).decision
    except Exception as e:
        res = f"Error during intent classification: {e}"
        ctx.output = res
        yield Event(content=types.Content(role="model", parts=[types.Part.from_text(text=res)]))
        return

    # Update state variables (using dict-like bracket notation on State object)
    ctx.state["run_id"] = decision.run_id
    ctx.state["run_ids"] = decision.run_ids
    ctx.state["target_alpha"] = decision.target_alpha
    ctx.state["target_alphas"] = decision.target_alphas
    ctx.state["time_start"] = decision.time_start
    ctx.state["time_end"] = decision.time_end
    ctx.state["output_filename"] = decision.output_filename
    ctx.state["data_files"] = decision.data_files

    # Align run_id and run_ids if necessary
    if decision.tool_name in ("plot_runs_comparison", "plot_pressure_distribution", "plot_pressure_time_window"):
        if not ctx.state.get("run_ids") and ctx.state.get("run_id") is not None:
            ctx.state["run_ids"] = [ctx.state.get("run_id")]
        if not ctx.state.get("target_alphas") and ctx.state.get("target_alpha") is not None:
            ctx.state["target_alphas"] = [ctx.state.get("target_alpha")]
        elif ctx.state.get("target_alphas") and ctx.state.get("target_alpha") is None:
            ctx.state["target_alpha"] = ctx.state.get("target_alphas")[0]
    if decision.tool_name in ("extract_run_data", "get_run_metadata", "plot_time_trend", "compare_integrated_vs_reported", "plot_center_of_pressure", "plot_aerodynamic_efficiency"):
        if ctx.state.get("run_id") is None and ctx.state.get("run_ids"):
            ctx.state["run_id"] = ctx.state.get("run_ids")[0]

    # Generate default output filenames if not specified
    if not ctx.state.get("output_filename"):
        if decision.tool_name == "plot_time_trend" and ctx.state.get("run_id") is not None:
            ctx.state["output_filename"] = f"time_trend_run_{ctx.state.get('run_id')}.png"
        elif decision.tool_name == "plot_runs_comparison":
            ctx.state["output_filename"] = "runs_comparison.png"
        elif decision.tool_name == "plot_pressure_distribution":
            ctx.state["output_filename"] = "pressure_distribution.png"
        elif decision.tool_name == "compare_integrated_vs_reported" and ctx.state.get("run_id") is not None:
            ctx.state["output_filename"] = f"compare_integrated_vs_reported_{ctx.state.get('run_id')}.png"
        elif decision.tool_name in ("plot_center_of_pressure", "plot_aerodynamic_efficiency"):
            ctx.state["output_filename"] = "plot.png"

    if decision.tool_name == "unknown":
        res = "unknown"
        ctx.output = res
        yield Event(content=types.Content(role="model", parts=[types.Part.from_text(text=res)]))
    else:
        ctx.route = decision.tool_name


@node
async def run_extract_run_data(ctx: Context, node_input: Any = None):
    run_id = ctx.state.get("run_id")
    if run_id is None:
        res = "Error: run_id was not provided in the request."
    else:
        res = extract_run_data(run_id)
    ctx.output = res
    yield Event(content=types.Content(role="model", parts=[types.Part.from_text(text=res)]))


@node
async def run_get_run_metadata(ctx: Context, node_input: Any = None):
    run_id = ctx.state.get("run_id")
    if run_id is None:
        res = "Error: run_id was not provided in the request."
    else:
        res = get_run_metadata(run_id)
    ctx.output = res
    yield Event(content=types.Content(role="model", parts=[types.Part.from_text(text=res)]))


@node
async def run_plot_time_trend(ctx: Context, node_input: Any = None):
    run_id = ctx.state.get("run_id")
    output_filename = ctx.state.get("output_filename")
    if run_id is None:
        res = "Error: run_id was not provided in the request."
    else:
        if not output_filename:
            output_filename = f"time_trend_run_{run_id}.png"
        res = plot_time_trend(run_id, output_filename)
    ctx.output = res
    yield Event(content=types.Content(role="model", parts=[types.Part.from_text(text=res)]))


@node
async def run_plot_runs_comparison(ctx: Context, node_input: Any = None):
    run_ids = ctx.state.get("run_ids")
    output_filename = ctx.state.get("output_filename")
    if not run_ids:
        res = "Error: run_ids list was not provided in the request."
    else:
        if not output_filename:
            output_filename = "runs_comparison.png"
        res = plot_runs_comparison(run_ids, output_filename)
    ctx.output = res
    yield Event(content=types.Content(role="model", parts=[types.Part.from_text(text=res)]))


@node
async def run_plot_pressure_distribution(ctx: Context, node_input: Any = None):
    run_ids = ctx.state.get("run_ids")
    target_alpha = ctx.state.get("target_alpha")
    target_alphas = ctx.state.get("target_alphas")
    output_filename = ctx.state.get("output_filename")
    if not run_ids:
        res = "Error: run_ids list was not provided in the request."
    elif target_alpha is None and not target_alphas:
        res = "Error: target_alpha (target angle of attack) was not provided in the request."
    else:
        if not output_filename:
            output_filename = "pressure_distribution.png"
        alphas = target_alphas if target_alphas else [target_alpha]
        res = plot_pressure_distribution(run_ids, alphas, output_filename)
    ctx.output = res
    yield Event(content=types.Content(role="model", parts=[types.Part.from_text(text=res)]))


@node
async def run_compare_integrated_vs_reported(ctx: Context, node_input: Any = None):
    run_id = ctx.state.get("run_id")
    output_filename = ctx.state.get("output_filename")
    if run_id is None:
        res = "Error: run_id was not provided in the request."
    else:
        if not output_filename:
            output_filename = f"compare_integrated_vs_reported_{run_id}.png"
        res = compare_integrated_vs_reported(run_id, output_filename)
    ctx.output = res
    yield Event(content=types.Content(role="model", parts=[types.Part.from_text(text=res)]))


@node
async def run_plot_center_of_pressure(ctx: Context, node_input: Any = None):
    data_files = ctx.state.get("data_files")
    run_id = ctx.state.get("run_id")

    filename = "merged_data_L303.csv"
    if data_files and len(data_files) > 0:
        filename = data_files[0]

    csv_path = resolve_data_file(filename)
    if not os.path.exists(csv_path):
        res = f"Error: Data file not found at {csv_path}."
    else:
        try:
            df = pd.read_csv(csv_path)
            if run_id is not None:
                df["RunNo"] = pd.to_numeric(df["RunNo"], errors="coerce")
                df = df[df["RunNo"] == run_id].copy()
                if df.empty:
                    res = f"Error: No data found for RunNo {run_id} in {filename}."
                    ctx.output = res
                    yield Event(content=types.Content(role="model", parts=[types.Part.from_text(text=res)]))
                    return

            plot_center_of_pressure(df)
            res = "Plot saved as plot.png"
        except Exception as e:
            res = f"Error executing plot_center_of_pressure: {e}"

    ctx.output = res
    yield Event(content=types.Content(role="model", parts=[types.Part.from_text(text=res)]))


@node
async def run_plot_aerodynamic_efficiency(ctx: Context, node_input: Any = None):
    data_files = ctx.state.get("data_files")
    run_id = ctx.state.get("run_id")

    filename = "merged_data_L303.csv"
    if data_files and len(data_files) > 0:
        filename = data_files[0]

    csv_path = resolve_data_file(filename)
    if not os.path.exists(csv_path):
        res = f"Error: Data file not found at {csv_path}."
    else:
        try:
            df = pd.read_csv(csv_path)
            if run_id is not None:
                df["RunNo"] = pd.to_numeric(df["RunNo"], errors="coerce")
                df = df[df["RunNo"] == run_id].copy()
                if df.empty:
                    res = f"Error: No data found for RunNo {run_id} in {filename}."
                    ctx.output = res
                    yield Event(content=types.Content(role="model", parts=[types.Part.from_text(text=res)]))
                    return

            plot_aerodynamic_efficiency(df)
            res = "Plot saved as plot.png"
        except Exception as e:
            res = f"Error executing plot_aerodynamic_efficiency: {e}"

    ctx.output = res
    yield Event(content=types.Content(role="model", parts=[types.Part.from_text(text=res)]))


@node
async def run_plot_pressure_time_window(ctx: Context, node_input: Any = None):
    run_ids = ctx.state.get("run_ids")
    run_id = ctx.state.get("run_id")
    time_start = ctx.state.get("time_start")
    time_end = ctx.state.get("time_end")

    if not run_ids and run_id is not None:
        run_ids = [run_id]

    if not run_ids:
        res = "Error: run_ids list was not provided in the request."
    elif time_start is None or time_end is None:
        res = "Error: Both time_start and time_end must be provided in the request."
    else:
        res = plot_pressure_time_window(run_ids, float(time_start), float(time_end))
    ctx.output = res
    yield Event(content=types.Content(role="model", parts=[types.Part.from_text(text=res)]))


# Build the ADK 2.0 Graph Workflow
root_agent = Workflow(
    name="root_agent",
    state_schema=AeroState,
    edges=[
        Edge(from_node=START, to_node=router_node),
        Edge(from_node=router_node, to_node=run_extract_run_data, route="extract_run_data"),
        Edge(from_node=router_node, to_node=run_get_run_metadata, route="get_run_metadata"),
        Edge(from_node=router_node, to_node=run_plot_time_trend, route="plot_time_trend"),
        Edge(from_node=router_node, to_node=run_plot_runs_comparison, route="plot_runs_comparison"),
        Edge(from_node=router_node, to_node=run_plot_pressure_distribution, route="plot_pressure_distribution"),
        Edge(from_node=router_node, to_node=run_compare_integrated_vs_reported, route="compare_integrated_vs_reported"),
        Edge(from_node=router_node, to_node=run_plot_center_of_pressure, route="plot_center_of_pressure"),
        Edge(from_node=router_node, to_node=run_plot_aerodynamic_efficiency, route="plot_aerodynamic_efficiency"),
        Edge(from_node=router_node, to_node=run_plot_pressure_time_window, route="plot_pressure_time_window"),
    ]
)

app = App(
    root_agent=root_agent,
    name="app",
)

if __name__ == "__main__":
    import argparse
    import sys

    from google.adk.agents.run_config import RunConfig, StreamingMode
    from google.adk.runners import Runner
    from google.adk.sessions import InMemorySessionService
    from google.genai import types


    # Handle command-line arguments passed from streamlit_ui.py:
    # python agent.py --data-files [FILES] --query [QUERY]
    parser = argparse.ArgumentParser(description="Run the Ohio Aerodynamic Agent.")
    parser.add_argument("--data-files", nargs="*", default=[], help="Data files to load")
    parser.add_argument("--query", type=str, required=True, help="Query for the agent")
    args = parser.parse_args()

    print(f"Starting agent with query: {args.query}")

    try:
        session_service = InMemorySessionService()
        session = session_service.create_session_sync(user_id="user", app_name="aero-assistant")
        runner = Runner(agent=root_agent, session_service=session_service, app_name="aero-assistant")

        message = types.Content(
            role="user",
            parts=[types.Part.from_text(text=args.query)]
        )

        events = runner.run(
            new_message=message,
            user_id="user",
            session_id=session.id,
            run_config=RunConfig(streaming_mode=StreamingMode.SSE),
        )

        for event in events:
            if event.content and event.content.parts:
                for part in event.content.parts:
                    if part.text:
                        print(part.text, end="", flush=True)
        print()  # Ensure a final newline
        print("Agent finished successfully.")
    except Exception as e:
        print(f"\nError running agent: {e}", file=sys.stderr)
        sys.exit(1)
