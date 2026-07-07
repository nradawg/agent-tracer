"""The :class:`Tracer` — opens and nests spans and stamps deterministic ticks.

The tracer owns a single monotonic integer counter (the "clock") that increments
once when a span is entered and once when it exits. Because the counter is a plain
integer rather than ``time.time()``, every ``start_tick``, ``end_tick`` and
``duration`` is reproducible: run the same trace twice and you get the same numbers.

Usage::

    tracer = Tracer(cost_per_token=2e-6)
    with tracer.span("agent", kind="agent_run") as root:
        with tracer.span("call", kind="llm_call", tokens=120):
            ...
    print(root.rollup_cost())
"""

from __future__ import annotations

import functools
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from typing import TypeVar

from .span import Span

F = TypeVar("F", bound=Callable)


class Tracer:
    """Creates nested spans with a monotonic tick clock and cost accounting.

    Args:
        cost_per_token: Default per-token rate applied to every span kind.
        rates: Optional per-kind overrides, e.g. ``{"llm_call": 2e-6}``. A kind
            not present falls back to ``cost_per_token``.
    """

    def __init__(
        self,
        cost_per_token: float = 0.0,
        rates: dict[str, float] | None = None,
    ) -> None:
        self.cost_per_token = cost_per_token
        self.rates = dict(rates) if rates else {}
        self._tick = 0
        self._next_id = 0
        self._stack: list[Span] = []
        self.spans: list[Span] = []  # every span opened, in creation order
        self.root: Span | None = None

    @property
    def tick(self) -> int:
        """Current value of the monotonic clock (for inspection/tests)."""
        return self._tick

    def rate_for(self, kind: str) -> float:
        """Return the per-token rate for ``kind`` (per-kind override or default)."""
        return self.rates.get(kind, self.cost_per_token)

    @contextmanager
    def span(
        self,
        name: str,
        kind: str = "agent_run",
        tokens: int = 0,
        attributes: dict | None = None,
    ) -> Iterator[Span]:
        """Open a span as a context manager, nesting under the current span.

        The tick counter advances on entry (stamping ``start_tick``) and again on
        exit (stamping ``end_tick``), so the span's duration is at least one tick.
        Tokens/cost may be supplied up front via ``tokens=`` or accumulated inside
        the block with :meth:`Span.add_tokens`.
        """
        self._tick += 1
        rate = self.rate_for(kind)
        span = Span(
            name=name,
            kind=kind,
            span_id=self._next_id,
            parent_id=self._stack[-1].span_id if self._stack else None,
            start_tick=self._tick,
            cost_per_token=rate,
            attributes=dict(attributes) if attributes else {},
        )
        span.set_tokens(tokens)
        self._next_id += 1
        self.spans.append(span)
        if self._stack:
            self._stack[-1].children.append(span)
        else:
            self.root = span
        self._stack.append(span)
        try:
            yield span
        finally:
            self._tick += 1
            span.end_tick = self._tick
            self._stack.pop()

    def trace(self, kind: str = "tool_call", name: str | None = None) -> Callable[[F], F]:
        """Decorator that wraps a function call in a span.

        The span's name defaults to the function's ``__name__``. Example::

            @tracer.trace("tool_call")
            def search(q): ...
        """

        def decorator(fn: F) -> F:
            @functools.wraps(fn)
            def wrapper(*args, **kwargs):
                with self.span(name or fn.__name__, kind=kind):
                    return fn(*args, **kwargs)

            return wrapper  # type: ignore[return-value]

        return decorator
