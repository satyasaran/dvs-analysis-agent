"""
llm_client.py
Pluggable LLM backend for the agent. Same interface (chat() method) whether
you're using local Ollama or Azure OpenAI - the agent loop in agent.py
doesn't need to know or care which one is active.

Switch backends by changing BACKEND in config.py - no other code changes
needed.
"""

from abc import ABC, abstractmethod


class LLMClient(ABC):
    @abstractmethod
    def chat(self, messages: list, tools: list = None) -> dict:
        """Send messages (+ optional tool schemas) to the model. Returns a
        normalized dict: {"content": str | None, "tool_calls": list}
        where each tool_call is {"id": str, "name": str, "arguments": dict}.
        """
        raise NotImplementedError


class OllamaClient(LLMClient):
    """Local LLM via Ollama. No API key, no cost, runs entirely on your machine."""

    def __init__(self, model: str = "mistral", temperature: float = 0.2):
        import ollama  # imported here so this dependency is optional if unused
        self._ollama = ollama
        self.model = model
        self.temperature = temperature

    def chat(self, messages: list, tools: list = None) -> dict:
        response = self._ollama.chat(
            model=self.model,
            messages=messages,
            tools=tools,
            options={"temperature": self.temperature},
        )
        msg = response["message"]
        tool_calls = []
        for tc in (msg.get("tool_calls") or []):
            tool_calls.append({
                "id": tc.get("id", tc["function"]["name"]),
                "name": tc["function"]["name"],
                "arguments": tc["function"]["arguments"],
            })
        return {"content": msg.get("content"), "tool_calls": tool_calls}


class AzureOpenAIClient(LLMClient):
    """Azure OpenAI backend. Requires an approved Azure OpenAI resource with
    a deployed chat model (see README.md for setup + the approval caveat).

    Reads connection details from environment variables:
      AZURE_OPENAI_ENDPOINT     e.g. https://your-resource.openai.azure.com/
      AZURE_OPENAI_API_KEY      from the Azure portal resource "Keys" page
      AZURE_OPENAI_DEPLOYMENT   the deployment name you chose (not the base model name)
      AZURE_OPENAI_API_VERSION  e.g. "2024-10-21" (check Azure docs for current version)
    """

    def __init__(self, temperature: float = 0.2):
        import os
        from openai import AzureOpenAI  # imported here so this dependency is optional if unused

        endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
        api_key = os.environ.get("AZURE_OPENAI_API_KEY")
        deployment = os.environ.get("AZURE_OPENAI_DEPLOYMENT")
        api_version = os.environ.get("AZURE_OPENAI_API_VERSION", "2024-10-21")

        missing = [name for name, val in [
            ("AZURE_OPENAI_ENDPOINT", endpoint),
            ("AZURE_OPENAI_API_KEY", api_key),
            ("AZURE_OPENAI_DEPLOYMENT", deployment),
        ] if not val]
        if missing:
            raise EnvironmentError(
                f"Missing required environment variable(s): {', '.join(missing)}. "
                f"Set these before using AzureOpenAIClient. See README.md."
            )

        self.client = AzureOpenAI(
            azure_endpoint=endpoint,
            api_key=api_key,
            api_version=api_version,
        )
        self.deployment = deployment
        self.temperature = temperature

    def chat(self, messages: list, tools: list = None) -> dict:
        response = self.client.chat.completions.create(
            model=self.deployment,
            messages=messages,
            tools=tools,
            temperature=self.temperature,
        )
        msg = response.choices[0].message
        tool_calls = []
        for tc in (msg.tool_calls or []):
            import json
            tool_calls.append({
                "id": tc.id,
                "name": tc.function.name,
                "arguments": json.loads(tc.function.arguments),
            })
        return {"content": msg.content, "tool_calls": tool_calls}


def get_llm_client(backend: str, **kwargs) -> LLMClient:
    """Factory: backend is 'ollama' or 'azure'."""
    if backend == "ollama":
        return OllamaClient(**kwargs)
    elif backend == "azure":
        return AzureOpenAIClient(**kwargs)
    else:
        raise ValueError(f"Unknown backend '{backend}'. Use 'ollama' or 'azure'.")
