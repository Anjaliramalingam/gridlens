"""
Evaluation package — lazy imports for heavy SDK adapters (anthropic/openai/genai).
"""

from __future__ import annotations

from gridlens.eval.adapter_base import BaseAdapter  # noqa: F401
from gridlens.eval.scoring import exact_match, score_answer, set_f1  # noqa: F401

__all__ = [
    "BaseAdapter",
    "ClaudeAdapter",
    "OpenAIAdapter",
    "GeminiAdapter",
    "exact_match",
    "set_f1",
    "score_answer",
    "run_evaluation",
    "get_adapter",
]


def __getattr__(name: str):
    if name == "ClaudeAdapter":
        from gridlens.eval.adapter_claude import ClaudeAdapter
        return ClaudeAdapter
    if name == "OpenAIAdapter":
        from gridlens.eval.adapter_openai import OpenAIAdapter
        return OpenAIAdapter
    if name == "GeminiAdapter":
        from gridlens.eval.adapter_gemini import GeminiAdapter
        return GeminiAdapter
    if name in ("run_evaluation", "get_adapter"):
        from gridlens.eval import runner
        return getattr(runner, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
