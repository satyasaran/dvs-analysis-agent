"""
tool_schemas.py
JSON schemas describing each tool to the LLM (OpenAI function-calling format).
This format is used identically by Ollama's tool-calling API and Azure
OpenAI's API - same schema list works for both backends.
"""

TOOL_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "list_experiments",
            "description": (
                "List all DVS experiments with a summary: index, temperature, "
                "number of data points, RH range, and max moisture uptake. "
                "Always call this first to see what experiments are available."
            ),
            "parameters": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_experiment_stats",
            "description": (
                "Get descriptive statistics (min/max/mean/std of moisture "
                "uptake Nw and mass) for one specific experiment."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "exp_index": {
                        "type": "integer",
                        "description": "Index of the experiment (0-9), from list_experiments.",
                    }
                },
                "required": ["exp_index"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "get_segment_stats",
            "description": (
                "Get per-RH-segment statistics for one experiment: how much "
                "moisture uptake/loss happened at each RH step, and the rate "
                "of change. Useful for understanding the step-wise sorption "
                "behavior."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "exp_index": {
                        "type": "integer",
                        "description": "Index of the experiment (0-9).",
                    }
                },
                "required": ["exp_index"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "detect_outlier_segments",
            "description": (
                "Find RH segments within one experiment whose moisture uptake "
                "rate is statistically unusual (z-score) compared to other "
                "segments in the same experiment. Useful for spotting "
                "anomalies or particularly fast/slow sorption steps."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "exp_index": {
                        "type": "integer",
                        "description": "Index of the experiment (0-9).",
                    },
                    "z_threshold": {
                        "type": "number",
                        "description": "Z-score threshold for flagging an outlier (default 2.0).",
                    },
                },
                "required": ["exp_index"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "compare_experiments",
            "description": (
                "Compare summary statistics (max moisture uptake, average "
                "rate, duration, number of segments) across multiple "
                "experiments. Useful for questions about how temperature or "
                "RH protocol affects moisture uptake behavior."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "exp_indices": {
                        "type": "array",
                        "items": {"type": "integer"},
                        "description": "List of experiment indices to compare, e.g. [0, 1, 7, 9].",
                    }
                },
                "required": ["exp_indices"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "fit_gab_isotherm",
            "description": (
                "Fit the GAB (Guggenheim-Anderson-de Boer) sorption isotherm "
                "model to one experiment's equilibrium moisture content vs RH "
                "(using the end-of-segment Nw values on the ascending RH leg). "
                "Returns fitted parameters (m0, C, K) and R-squared. This is "
                "a standard isotherm model for dairy powder moisture analysis."
            ),
            "parameters": {
                "type": "object",
                "properties": {
                    "exp_index": {
                        "type": "integer",
                        "description": "Index of the experiment (0-9).",
                    }
                },
                "required": ["exp_index"],
            },
        },
    },
]
