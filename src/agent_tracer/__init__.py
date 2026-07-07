"""agent-tracer: an OpenTelemetry-style tracer for agent runs.

Nested spans with deterministic tick timing and token + cost accounting, exportable
to JSON and pretty-printable as an indented tree.
"""

from .export import render_tree, to_dict, to_json
from .llm import MockLLM, estimate_tokens, get_llm
from .span import SPAN_KINDS, Span
from .tracer import Tracer

__version__ = "0.1.0"

__all__ = [
    "Tracer",
    "Span",
    "SPAN_KINDS",
    "to_dict",
    "to_json",
    "render_tree",
    "MockLLM",
    "estimate_tokens",
    "get_llm",
]
