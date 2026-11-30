"""Shared constants for the agent, the router LLM backend and the Streamlit UI."""

import re

# --- Model backends (selected with the LLM_BACKEND environment variable) ---
GEMINI_BACKEND = "gemini"
OPENAI_COMPAT_BACKEND = "openai_compat"
BACKENDS = (GEMINI_BACKEND, OPENAI_COMPAT_BACKEND)
BACKEND_LABELS = {
    "Gemini (cloud)": GEMINI_BACKEND,
    "Local / OpenAI-compatible": OPENAI_COMPAT_BACKEND,
}

DEFAULT_GEMINI_MODEL = "gemini-flash-latest"
DEFAULT_LOCAL_MODEL = "qwen3.5:4b"
DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_TIMEOUT_S = 120.0
TEMPERATURE = 0.0
# Fixed so repeated evaluation runs of the same model are comparable
SEED = 42

# Request options that turn off thinking. Each server type spells it differently,
# and sending the wrong one is ignored at best and rejected at worst.
OLLAMA_SERVER = "Ollama"
CHAT_TEMPLATE_SERVER = "vLLM / llama.cpp"
THINKING_OFF_EXTRA_BODY = {
    OLLAMA_SERVER: {"reasoning_effort": "none"},
    CHAT_TEMPLATE_SERVER: {"chat_template_kwargs": {"enable_thinking": False}},
}

# Placeholder keys: the Gemini client needs a non-empty key to start, local servers ignore it
GEMINI_FALLBACK_API_KEY = "MOCK_API_KEY"
LOCAL_PLACEHOLDER_API_KEY = "not-needed"

# --- Router prompt ---
ROUTER_SYSTEM_PROMPT = (
    "You are the intent classifier and entity extractor for the Ohio Aerodynamic Agent.\n"
    "Analyze the user's prompt and select the most appropriate tool to call.\n"
    "If the user wants to:\n"
    "- Extract, get, show, summary, statistics, or view data for a run: select 'extract_run_data'.\n"
    "- Get header information, test conditions, or metadata about a specific run: select 'get_run_metadata'.\n"
    "- Plot, show, visualize Cl/Cdp/Cm over time or time trend for a run: select 'plot_time_trend'.\n"
    "- Compare multiple runs (AOA vs Cl/Cdp/Cm): select 'plot_runs_comparison'.\n"
    "- Plot pressure distribution (Cp vs x/c) for one or more runs at a target alpha/AOA: select 'plot_pressure_distribution'.\n"
    "- Compare integrated vs reported values: select 'compare_integrated_vs_reported'.\n"
    "- Calculate, plot, or visualize the center of pressure: select 'plot_center_of_pressure'.\n"
    "- Calculate, plot, or visualize aerodynamic efficiency: select 'plot_aerodynamic_efficiency'.\n"
    "- Plot, visualize, or show pressure distribution / Cp evolution over a specific time window for run(s): select 'plot_pressure_time_window'.\n"
    "- If the user prompt does not match any of these tools: select 'unknown'.\n"
    "Ensure you extract all required fields: run_id (single integer), run_ids (list of integers), target_alpha (float), target_alphas (list of floats), time_start (float), time_end (float), output_filename (string) if specified, and data_files (list of strings representing dataset filenames)."
)

# Wrappers local models put around the JSON answer
THINK_BLOCK_PATTERN = re.compile(r"<think>.*?</think>", re.DOTALL | re.IGNORECASE)
CODE_FENCE_PATTERN = re.compile(r"```(?:json)?\s*(.*?)```", re.DOTALL | re.IGNORECASE)

# --- Files and folders ---
DATA_DIR = "data"
XC_LOCATIONS_FILE = "xc_locations.csv"
AGENT_SCRIPT = "agent.py"
PLOT_PNG = "plot.png"
PLOT_JSON = "plot.json"
FOLDERS_TO_DELETE = ["runs", "__pycache__"]

# --- UI prompt prefix and suffix (wrapped around every query sent from the Streamlit UI) ---
QUERY_PREFIX = "You have the following datasets loaded: {files}. "
QUERY_SUFFIX = f"\nCRITICAL: If using Matplotlib, save the plot locally exactly as '{PLOT_PNG}'. If using Plotly, save the figure as JSON exactly as '{PLOT_JSON}' using fig.write_json('{PLOT_JSON}'). Do NOT use plt.show() or fig.show() and do NOT print any dataframes. Execute silently. "
