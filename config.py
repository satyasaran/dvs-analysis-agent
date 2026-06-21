"""
config.py
Central configuration. Edit BACKEND to switch between local Ollama and
Azure OpenAI once your Azure access is approved - no other files need
to change.
"""

# "ollama" works today with no setup beyond what you already have.
# "azure" requires an approved Azure OpenAI resource + a deployed model,
# and the AZURE_OPENAI_* environment variables set (see README.md).
BACKEND = "ollama"

# Used when BACKEND = "ollama"
OLLAMA_MODEL = "mistral"   # or "deepseek-r1:8b" for more careful reasoning

# Used when BACKEND = "azure" (deployment name comes from AZURE_OPENAI_DEPLOYMENT env var)
TEMPERATURE = 0.2

PKL_PATH = "deeponet_experiments.pkl"

MAX_AGENT_STEPS = 8  # safety limit on tool-calling loop iterations per question
