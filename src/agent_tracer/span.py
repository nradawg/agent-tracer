"""The :class:`Span` — one timed unit of work in an agent run.

A span records *self* accounting (its own tokens and cost) plus a list of child
spans, so a trace is a tree. Timing is deliberately expressed in **ticks**: a
monotonic integer counter owned by the :class:`~agent_tracer.tracer.Tracer`, not
wall-clock seconds. That keeps every duration deterministic and reproducible in
tests and CI. See :mod:`agent_tracer.tracer` for how the ticks are stamped.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# The span kinds we recognize. "agent_run" is the conventional root.
SPAN_KINDS = ("agent_run", "llm_call", "tool_call", "memory_op")


@dataclass
class Span:
    """A single node in the trace tree.

    Attributes:
        name: Human-readable label (e.g. ``"plan_step"``).
        kind: One of :data:`SPAN_KINDS`.
        span_id: Monotonic id unique within a trace.
        parent_id: ``span_id`` of the enclosing span, or ``None`` for the root.
        start_tick / end_tick: Tick counter values stamped on enter/exit. Both
            are small deterministic integers, never timestamps.
        tokens: *Self* token count attributed to this span (not descendants).
        cost: *Self* cost, kept consistent as ``tokens * cost_per_token``.
        cost_per_token: The rate used to derive ``cost`` for this span's kind.
        attributes: Free-form metadata (model name, tool args, …).
        children: Nested spans, in the order they were opened.
    """

    name: str
    kind: str
    span_id: int
    parent_id: int | None = None
    start_tick: int = 0
    end_tick: int | None = None
    tokens: int = 0
    cost: float = 0.0
    cost_per_token: float = 0.0
    attributes: dict = field(default_factory=dict)
    children: list[Span] = field(default_factory=list)

    @property
    def duration(self) -> int:
        """Tick delta ``end_tick - start_tick``. Deterministic, always ``> 0``.

        Raises ``ValueError`` if the span has not been closed yet.
        """
        if self.end_tick is None:
            raise ValueError(f"span {self.name!r} is still open; duration is undefined")
        return self.end_tick - self.start_tick

    def add_tokens(self, n: int) -> Span:
        """Add ``n`` tokens to this span and re-derive its self cost. Chainable."""
        self.tokens += n
        self.cost = self.tokens * self.cost_per_token
        return self

    def set_tokens(self, n: int) -> Span:
        """Set this span's token count outright and re-derive its self cost."""
        self.tokens = n
        self.cost = self.tokens * self.cost_per_token
        return self

    def rollup_tokens(self) -> int:
        """Self tokens plus the tokens of every descendant span."""
        return self.tokens + sum(child.rollup_tokens() for child in self.children)

    def rollup_cost(self) -> float:
        """Self cost plus the cost of every descendant span."""
        return self.cost + sum(child.rollup_cost() for child in self.children)
