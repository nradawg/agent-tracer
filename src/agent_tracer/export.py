"""Serialize and pretty-print a trace tree.

Two views of the same tree:

* :func:`to_dict` / :func:`to_json` — a JSON-serializable nested structure with
  both *self* and *rolled-up* token/cost totals, for storage or downstream tooling.
* :func:`render_tree` — an indented, human-readable tree plus a total-cost line.

Every emitted number is derived from the deterministic tick clock and the span's
own accounting; no wall-clock timestamps ever appear in the output.
"""

from __future__ import annotations

import json

from .span import Span


def to_dict(span: Span) -> dict:
    """Convert a span (and its subtree) to a JSON-serializable nested dict."""
    return {
        "name": span.name,
        "kind": span.kind,
        "span_id": span.span_id,
        "parent_id": span.parent_id,
        "start_tick": span.start_tick,
        "end_tick": span.end_tick,
        "duration": span.duration,
        "tokens": span.tokens,
        "cost": span.cost,
        "rollup_tokens": span.rollup_tokens(),
        "rollup_cost": span.rollup_cost(),
        "attributes": span.attributes,
        "children": [to_dict(child) for child in span.children],
    }


def to_json(span: Span, indent: int = 2) -> str:
    """Serialize a span subtree to a JSON string."""
    return json.dumps(to_dict(span), indent=indent)


def render_tree(span: Span, cost_decimals: int = 6) -> str:
    """Render an indented tree with per-span timing/tokens and a total-cost line.

    Each line shows depth-based indentation, the span kind and name, its duration
    in ticks, its *self* token count, and its *rolled-up* cost (self + descendants).
    A trailing line reports the total rolled-up cost and tokens for the root.
    """
    lines: list[str] = []

    def walk(node: Span, depth: int) -> None:
        indent = "  " * depth
        lines.append(
            f"{indent}{node.kind:<10} {node.name}  "
            f"[dur={node.duration}t  tok={node.tokens}  "
            f"cost=${node.rollup_cost():.{cost_decimals}f}]"
        )
        for child in node.children:
            walk(child, depth + 1)

    walk(span, 0)
    lines.append("")
    lines.append(
        f"TOTAL  cost=${span.rollup_cost():.{cost_decimals}f}  "
        f"tokens={span.rollup_tokens()}"
    )
    return "\n".join(lines)
