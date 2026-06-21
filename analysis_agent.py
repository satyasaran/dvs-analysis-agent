"""
analysis_agent.py
The CHAT agent's core logic: tool-calling loop + memory, shared between the
CLI (agent.py logic, if you still use it) and the Streamlit web app
(streamlit_app.py). Kept separate from report_agent.py, which is a
different, independent agent for PDF report generation.
"""

import json

from config import BACKEND, OLLAMA_MODEL, TEMPERATURE, MAX_AGENT_STEPS
from tools import TOOL_FUNCTIONS
from tool_schemas import TOOL_SCHEMAS
from llm_client import get_llm_client

SYSTEM_PROMPT = """You are a research data analysis assistant for Dynamic Vapor \
Sorption (DVS) moisture uptake experiments on spray-dried milk powder.

You have access to tools that let you inspect and analyze real experimental \
data loaded from deeponet_experiments.pkl - 10 experiments at different \
temperatures (20-40C) and humidity (RH) cycling protocols.

When the user asks a question:
- Decide which tool(s) to call to answer it. You may call multiple tools \
in sequence if needed (e.g. list experiments first, then get stats on a \
specific one).
- After gathering tool results, explain your findings clearly in plain \
language. Reference specific numbers from the tool results - do not make \
up data.
- If the user's question is broad or exploratory ("what's interesting in \
this data?"), feel free to investigate multiple experiments and report \
back what you found - including anything that looks unusual or worth a \
closer look (e.g. outlier segments, poor isotherm fits, unexpected \
temperature trends).
- Be honest about fit quality, missing data, or ambiguous results - do not \
oversell a weak finding as strong.
"""


def build_llm_client():
    if BACKEND == "ollama":
        return get_llm_client("ollama", model=OLLAMA_MODEL, temperature=TEMPERATURE)
    elif BACKEND == "azure":
        return get_llm_client("azure", temperature=TEMPERATURE)
    else:
        raise ValueError(f"Unknown BACKEND '{BACKEND}' in config.py")


def execute_tool_call(experiments, name: str, arguments: dict) -> dict:
    if name not in TOOL_FUNCTIONS:
        return {"error": f"Unknown tool '{name}'"}
    try:
        fn = TOOL_FUNCTIONS[name]
        return fn(experiments, **arguments)
    except Exception as e:
        return {"error": f"Tool '{name}' failed: {e}"}


def run_agent_turn(llm, experiments, messages: list, on_tool_call=None) -> str:
    """Runs the tool-calling loop for one user turn. Mutates `messages` in
    place (this IS the memory - same list persists across turns).

    on_tool_call: optional callback(name, arguments) called right before each
    tool executes - used by the Streamlit UI to show live progress.
    """

    for step in range(MAX_AGENT_STEPS):
        result = llm.chat(messages, tools=TOOL_SCHEMAS)

        if result["tool_calls"]:
            messages.append({
                "role": "assistant",
                "content": result["content"] or "",
                "tool_calls": [
                    {
                        "id": tc["id"],
                        "type": "function",
                        "function": {
                            "name": tc["name"],
                            "arguments": json.dumps(tc["arguments"]),
                        },
                    }
                    for tc in result["tool_calls"]
                ],
            })

            for tc in result["tool_calls"]:
                if on_tool_call:
                    on_tool_call(tc["name"], tc["arguments"])
                tool_result = execute_tool_call(experiments, tc["name"], tc["arguments"])
                messages.append({
                    "role": "tool",
                    "tool_call_id": tc["id"],
                    "content": json.dumps(tool_result),
                })
            continue

        final_answer = result["content"] or "(no response)"
        messages.append({"role": "assistant", "content": final_answer})
        return final_answer

    return ("Reached the maximum number of tool-calling steps for this turn "
            "without a final answer. Try asking a more specific question.")
