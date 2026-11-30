import json
import os
import shutil
import subprocess
import sys

import pandas as pd
import plotly.io as pio
import streamlit as st

from app.app_utils.router_llm import apply_thinking_mode
from app.constants import (
    AGENT_SCRIPT,
    BACKEND_LABELS,
    DATA_DIR,
    DEFAULT_BASE_URL,
    DEFAULT_GEMINI_MODEL,
    DEFAULT_LOCAL_MODEL,
    FOLDERS_TO_DELETE,
    GEMINI_BACKEND,
    PLOT_JSON,
    PLOT_PNG,
    QUERY_PREFIX,
    QUERY_SUFFIX,
    THINKING_OFF_EXTRA_BODY,
    XC_LOCATIONS_FILE,
)

current_dir = os.path.dirname(os.path.abspath(__file__))

st.set_page_config(page_title="AWTA", layout="wide")
st.title("AWTA: Agentic Wind Tunnel Analysis")

# Model backend (passed to the agent subprocess through its environment)
st.sidebar.header("Model")
agent_env = os.environ.copy()
backend_names = list(BACKEND_LABELS.values())
env_backend = os.environ.get("LLM_BACKEND")
default_index = (
    backend_names.index(env_backend) if env_backend in backend_names else 0
)
backend_label = st.sidebar.selectbox(
    "Backend:", list(BACKEND_LABELS), index=default_index
)
backend = BACKEND_LABELS[backend_label]

if backend == GEMINI_BACKEND:
    user_api_key = st.sidebar.text_input("Gemini API Key:", type="password")
    if not user_api_key:
        st.info("Please provide a Gemini API Key to continue.")
        st.stop()
    agent_env["GEMINI_API_KEY"] = user_api_key
    agent_env["LLM_MODEL"] = st.sidebar.text_input(
        "Model:", value=DEFAULT_GEMINI_MODEL
    )
else:
    agent_env["LLM_MODEL"] = st.sidebar.text_input(
        "Model:", value=os.environ.get("LLM_MODEL") or DEFAULT_LOCAL_MODEL
    )
    agent_env["LLM_BASE_URL"] = st.sidebar.text_input(
        "Server URL:", value=os.environ.get("LLM_BASE_URL") or DEFAULT_BASE_URL
    )
    server = st.sidebar.selectbox(
        "Server type:",
        list(THINKING_OFF_EXTRA_BODY),
        help="Each server turns thinking off with a different request option.",
    )
    thinking = st.sidebar.toggle(
        "Thinking mode",
        value=False,
        help=(
            "Lets the model reason before answering. Can be more accurate, "
            "but is much slower on a laptop."
        ),
    )
    extra_body = json.loads(os.environ.get("LLM_EXTRA_BODY") or "{}")
    agent_env["LLM_EXTRA_BODY"] = json.dumps(
        apply_thinking_mode(extra_body, thinking, server)
    )

agent_env["LLM_BACKEND"] = backend

# Initialize session state variables for unknown fallback
if "show_unknown_warning" not in st.session_state:
    st.session_state.show_unknown_warning = False
if "show_llm_info" not in st.session_state:
    st.session_state.show_llm_info = False



files = [f for f in os.listdir(DATA_DIR) if f.endswith('.csv')] if os.path.exists(DATA_DIR) else []
ui_files=[f for f in files if f != XC_LOCATIONS_FILE]

#Left Bar
st.sidebar.header("Settings")
selected_files = st.sidebar.multiselect("Choose files:", ui_files)
query = st.sidebar.text_area("Query:", height=150)
run_button = st.sidebar.button("Run Agent")

if run_button:
    st.session_state.show_unknown_warning = False
    st.session_state.show_llm_info = False

#Data Preview
if selected_files:
    st.subheader("Dataset Preview")
    for f in selected_files:
        file_path = os.path.join(DATA_DIR, f)
        if os.path.exists(file_path):
            try:
                df = pd.read_csv(file_path)
                with st.expander(f"Data preview: {f}", expanded=False):
                    st.dataframe(df, width="stretch", height=400)
            except Exception as e:
                st.error(f"Error loading {f}: {e}")
    st.divider()

st.subheader("Agent Output")
image=st.empty()
plot_container = st.empty()

#Show the previus image
plot_path=os.path.join(current_dir, PLOT_PNG)
plotly_path = os.path.join(current_dir, PLOT_JSON)

if os.path.exists(plot_path):
    image.image(plot_path, caption="Latest Plot", width="stretch")

# Fallback Warning Box
if st.session_state.get("show_unknown_warning", False):
    with st.container(border=True):
        st.warning("No specific tool was found for your request.")
        st.write("Do you want to generate an answer using the LLM?")
        if st.button("Generate Answer"):
            st.session_state.show_llm_info = True
        if st.session_state.get("show_llm_info", False):
            st.info("The custom LLM is currently under development")



#Agent
if run_button:
    st.session_state.show_unknown_warning = False
    st.session_state.show_llm_info = False

    if not selected_files or not query:
        st.error("Missing file or query!")
    else:

        final_files = selected_files.copy()
        if XC_LOCATIONS_FILE in files:
            final_files.append(XC_LOCATIONS_FILE)

        #Delete the previus plot if exists
        if os.path.exists(plot_path):
            os.remove(plot_path)
            image.empty()

        if os.path.exists(plotly_path):
            os.remove(plotly_path)
            image.empty()
            plot_container.empty()


        #Delete the previus runs
        for folder in FOLDERS_TO_DELETE:
            folder_path = os.path.join(current_dir, folder)
            if os.path.exists(folder_path):
                shutil.rmtree(folder_path, ignore_errors=True)

        files_str=', '.join(final_files)
        prefix = QUERY_PREFIX.format(files=files_str)
        final_query=prefix+query+QUERY_SUFFIX

        #terminal_output = st.empty()
        full_log = ""


        command = [
            sys.executable, "-u", AGENT_SCRIPT,
            "--data-files"
        ]

        for f in final_files:
            command.append(f)

        command.extend(["--query", final_query])

        #print(command)

        st.toast("Agent started! Please wait...")

        process = subprocess.Popen(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding='utf-8',
            env=agent_env,
            cwd=current_dir,
            bufsize=1
        )



        stdout, _=process.communicate()
        return_code=process.returncode

        if return_code==0:
            # Parse agent output by locating start and end markers
            lines = [line.strip() for line in stdout.splitlines() if line.strip()]
            start_idx = -1
            end_idx = -1
            for idx, line in enumerate(lines):
                if line.startswith("Starting agent with query:"):
                    start_idx = idx
                elif line == "Agent finished successfully.":
                    end_idx = idx

            agent_output = ""
            if start_idx != -1 and end_idx != -1 and end_idx > start_idx:
                agent_output = "\n".join(lines[start_idx + 1 : end_idx]).strip()
            else:
                agent_output = stdout.strip()

            if "unknown" in agent_output.lower():
                st.session_state.show_unknown_warning = True
                st.rerun()
            else:
                st.toast("Process completed successfully!")
                if os.path.exists(plotly_path):
                    fig = pio.read_json(plotly_path)
                    plot_container.plotly_chart(fig, width="stretch")
                elif os.path.exists(plot_path):
                    image.image(plot_path, caption="New Plot Generated!", width="stretch")
                else:
                    if "Error:" in agent_output:
                        error_line = next(line for line in agent_output.splitlines() if "Error:" in line)
                        st.error(error_line)
                    else:
                        st.error("Script finished but plot didnt generated.")
                        with st.expander("Debug: Raw Output"):
                            st.code(f"Agent Output: '{agent_output}'\n\nFull Stdout:\n{stdout}")
        else:
            st.error(f"Agent stopped with error code: {return_code}")
            with st.expander("Show Crash Logs"):
                st.code(stdout)
