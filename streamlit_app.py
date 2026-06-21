"""
streamlit_app.py
Web UI for the DVS data-analysis system. Two agents, two purposes:

  1. ANALYSIS AGENT (chat) - ask questions, it calls tools, has memory
     within the session.
  2. REPORT AGENT (button) - separate from the chat agent. Runs a fixed,
     deterministic analysis across ALL experiments and compiles a
     downloadable PDF report. Triggered explicitly, not via chat.

Run:
    streamlit run streamlit_app.py
"""

import os
import streamlit as st

from config import PKL_PATH, BACKEND, OLLAMA_MODEL
from data_loader import load_experiments
from analysis_agent import SYSTEM_PROMPT, build_llm_client, run_agent_turn
from report_agent import generate_report

st.set_page_config(page_title="DVS Data Analysis Agent", page_icon="🧪", layout="wide")

# ---------------------------------------------------------------------------
# Cached resources (loaded once per server process)
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner=False)
def get_experiments():
    return load_experiments(PKL_PATH)


@st.cache_resource(show_spinner=False)
def get_llm():
    return build_llm_client()


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.header("DVS Analysis Agent")
    st.caption(f"Backend: `{BACKEND}`" + (f" / model: `{OLLAMA_MODEL}`" if BACKEND == "ollama" else ""))

    if not os.path.exists(PKL_PATH):
        st.error(f"'{PKL_PATH}' not found in this folder. Place your data file here and restart.")
        st.stop()

    try:
        experiments = get_experiments()
        st.success(f"Loaded {len(experiments)} experiments")
    except Exception as e:
        st.error(f"Failed to load data: {e}")
        st.stop()

    with st.expander("Experiments overview"):
        for i, e in enumerate(experiments):
            st.write(f"**{i}**: {e['T_C']:.0f}°C, {len(e['t_min'])} pts, "
                      f"RH {min(e['rh_steps']):.0f}-{max(e['rh_steps']):.0f}%")

    st.divider()
    if st.button("Reset chat memory"):
        st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]
        st.rerun()

# ---------------------------------------------------------------------------
# Two tabs: Chat agent / Report agent
# ---------------------------------------------------------------------------
tab_chat, tab_report = st.tabs(["💬 Analysis Chat", "📄 PDF Report"])

# --- TAB 1: Chat agent ---
with tab_chat:
    st.subheader("Ask questions about your DVS experiments")
    st.caption("This agent has memory within this session and can call analysis tools "
               "(stats, segment analysis, outlier detection, comparisons, GAB isotherm fitting).")

    if "messages" not in st.session_state:
        st.session_state.messages = [{"role": "system", "content": SYSTEM_PROMPT}]

    # Replay visible history (skip system/tool messages from display)
    for m in st.session_state.messages:
        if m["role"] in ("user", "assistant") and m.get("content"):
            with st.chat_message(m["role"]):
                st.write(m["content"])

    question = st.chat_input("e.g. What's interesting in this dataset overall?")
    if question:
        with st.chat_message("user"):
            st.write(question)
        st.session_state.messages.append({"role": "user", "content": question})

        tool_log = []

        def log_tool_call(name, arguments):
            tool_log.append(f"`{name}({arguments})`")

        with st.chat_message("assistant"):
            status_placeholder = st.empty()
            with st.spinner("Thinking and analyzing..."):
                try:
                    llm = get_llm()
                    answer = run_agent_turn(
                        llm, experiments, st.session_state.messages,
                        on_tool_call=log_tool_call
                    )
                except Exception as e:
                    answer = f"Error: {e}"

            if tool_log:
                with st.expander(f"🔧 {len(tool_log)} tool call(s) made"):
                    for entry in tool_log:
                        st.write(entry)

            st.write(answer)

# --- TAB 2: Report agent ---
with tab_report:
    st.subheader("Generate a PDF analysis report")
    st.caption(
        "This is a SEPARATE agent from the chat above. It runs a fixed, "
        "deterministic battery of analyses across ALL experiments (stats, "
        "segment analysis, outlier detection, GAB isotherm fits), then asks "
        "the LLM to write an executive summary describing the real computed "
        "results - it does not invent any numbers."
    )

    if st.button("Generate Report", type="primary"):
        output_path = "dvs_report.pdf"
        with st.spinner("Running full analysis across all experiments..."):
            try:
                llm = get_llm()
                generate_report(experiments, llm, output_path=output_path)
                st.session_state["report_ready"] = output_path
                st.success("Report generated.")
            except Exception as e:
                st.error(f"Report generation failed: {e}")

    if st.session_state.get("report_ready") and os.path.exists(st.session_state["report_ready"]):
        with open(st.session_state["report_ready"], "rb") as f:
            st.download_button(
                "⬇️ Download PDF Report",
                data=f.read(),
                file_name="dvs_analysis_report.pdf",
                mime="application/pdf",
            )
