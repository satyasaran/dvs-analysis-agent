# DVS Data Analysis Web App (Streamlit)

A web-based version of the DVS moisture-uptake analysis agent, with two
separate agents:

1. **Analysis Chat Agent** — ask questions about your `deeponet_experiments.pkl`
   data in a browser chat interface. Has memory within the session, and
   autonomously decides which analysis tools to call (descriptive stats,
   per-RH-segment analysis, outlier detection, cross-experiment comparison,
   GAB isotherm fitting).
2. **Report Agent** — a separate agent, triggered by a button, that runs a
   fixed, deterministic analysis pass across **all** experiments and
   compiles the findings into a downloadable **PDF report** with charts and
   tables. The LLM is only used to write the narrative Executive Summary
   from the real computed numbers — it does not invent data.

Built on Python only — no Node.js/React/Express, reusing the same
analysis tools, LLM client, and data structures already validated against
your real `deeponet_experiments.pkl` file.

## Why Streamlit instead of React + Node.js

A React/Express version would mean re-implementing every analysis function
(GAB isotherm fitting, outlier detection, etc.) in JavaScript using
different numerical libraries — doubling the surface area for bugs and
losing the direct connection to NumPy/SciPy, which this kind of research
data analysis benefits from. Streamlit gives you a real web UI while
keeping everything in one language, one set of already-tested code.

## Requirements

- Python 3.10+
- [Ollama](https://ollama.com) installed and running, with a model pulled
  (e.g. `mistral`)
- `deeponet_experiments.pkl` in this folder

## Installation

```bash
cd dvs_streamlit_app
python3 -m venv venv
source venv/bin/activate        # macOS/Linux
pip install -r requirements.txt
```

Place `deeponet_experiments.pkl` in this folder (same directory as
`streamlit_app.py`).

## Usage

```bash
streamlit run streamlit_app.py
```

Opens at `http://localhost:8501` with two tabs:

### 💬 Analysis Chat tab
Ask questions like:
```
What experiments do we have?
Compare moisture uptake across different temperatures
Are there any unusual segments in experiment 5?
Fit the GAB isotherm for experiment 1 and tell me if it looks reliable
What's interesting in this dataset overall?
```
Each response shows an expandable "🔧 N tool call(s) made" section so you
can see exactly which analysis functions the agent ran and with what
arguments — real traceable computation, not just generated text.

### 📄 PDF Report tab
Click **Generate Report** to run the full analysis battery across all
experiments and produce a PDF containing:
- An LLM-written executive summary (grounded in real computed numbers)
- An overview chart of moisture uptake across all experiments
- A summary table (points, segments, max uptake, outliers, GAB R² per experiment)
- A GAB isotherm fit-quality bar chart
- Per-experiment detail sections (GAB parameters, outlier segments)

Click **Download PDF Report** once generation completes.

This was tested end-to-end against your real `deeponet_experiments.pkl`
during development. One genuine finding the report surfaced: experiments 5
and 6 (the two long, finely-stepped continuous RH-ramp runs) have
noticeably poor GAB isotherm fits (R²≈0.63 and 0.51) compared to the
discrete-step experiments (R²≈0.90-0.98) — likely because continuous
ramps don't reach the same per-step equilibrium the GAB fit assumes. This
is a real signal in your data, not a bug in the report.

## Switching to Azure OpenAI (once approved)

Same as the CLI version — edit `config.py`:
```python
BACKEND = "azure"
```
and set the required environment variables before running `streamlit run`:
```bash
export AZURE_OPENAI_ENDPOINT="https://<your-resource>.openai.azure.com/"
export AZURE_OPENAI_API_KEY="<your-key>"
export AZURE_OPENAI_DEPLOYMENT="<your-deployment-name>"
export AZURE_OPENAI_API_VERSION="2024-10-21"
```
Azure OpenAI on a Free Trial subscription requires manual approval from
Microsoft and can be rejected (especially for personal email accounts) —
build and test with Ollama first.

## Project structure

```
dvs_streamlit_app/
├── streamlit_app.py      # Main web UI - both tabs/agents
├── analysis_agent.py       # Chat agent: tool-calling loop + memory
├── report_agent.py          # Report agent: deterministic analysis + PDF generation
├── tools.py                  # Analysis functions (shared by both agents)
├── tool_schemas.py             # Tool descriptions exposed to the LLM
├── llm_client.py                # Pluggable LLM backend (Ollama / Azure OpenAI)
├── data_loader.py                 # Loads deeponet_experiments.pkl
├── config.py                        # Switch BACKEND here
├── requirements.txt
├── deeponet_experiments.pkl           # Your data (add yourself; gitignored)
└── README.md
```

## Notes & limitations

- **Tool-calling reliability depends on the model.** `mistral` can
  occasionally misfire on multi-step tool calling. Try
  `OLLAMA_MODEL = "deepseek-r1:8b"` in `config.py` if the chat agent
  struggles.
- **Report generation can take a while** — it runs the GAB isotherm fit
  and full statistics for all 10 experiments, plus one LLM call for the
  narrative. This is normal, not a hang.
- **The report agent's analysis is deterministic** (same numbers every
  time you click Generate Report); only the narrative wording from the LLM
  may vary slightly between runs.
- **Memory is per-browser-session**, cleared on "Reset chat memory" or
  when the Streamlit server restarts. Not persisted to disk.
- If you regenerate `deeponet_experiments.pkl` with a different schema,
  the functions in `tools.py` will need matching updates.

## License

Add a license of your choice (e.g. MIT) if you plan to make this repo public.
