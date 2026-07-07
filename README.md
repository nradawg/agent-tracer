# agent-tracer

![CI](https://github.com/nradawg/agent-tracer/actions/workflows/ci.yml/badge.svg)

**A lightweight OpenTelemetry-style tracer for agent runs — nested spans with token and cost accounting, exported to JSON or pretty-printed as an indented tree.**

## Why this exists

Once an LLM agent does more than one thing — plan, call a tool, hit memory, call the model again — a single latency-and-token number tells you nothing about *where* the run spent its budget. You want the shape of the run: which step nested under which, how many tokens each subtree burned, what it cost. Full observability stacks (OpenTelemetry, LangSmith, Langfuse) do this, but they pull in a collector, a backend, and wall-clock timing that makes runs non-reproducible in tests. This is the ~150-line core of that idea: a span tree with roll-up token/cost accounting and a **deterministic integer clock**, so the same agent run always traces to the same numbers.

## What it does

- **Nested spans via a context manager.** `with tracer.span(...)` opens a span that nests under whatever span is currently open, building a tree that mirrors the agent's call structure.
- **Deterministic timing.** The "clock" is a monotonic integer tick counter, not `time.time()`. Every `start_tick`, `end_tick`, and `duration` is reproducible — so durations are assertable in tests and CI.
- **Token + cost accounting.** Set tokens up front or accumulate them inside a span with `span.add_tokens(n)`; cost is derived as `tokens * rate`, with an optional per-kind rate table.
- **Roll-ups.** Any span reports `rollup_tokens()` / `rollup_cost()` = its own total plus every descendant.
- **Two exports.** `to_json(root)` for storage/tooling, `render_tree(root)` for a human-readable indented tree with a total-cost line.
- **Offline-first.** Ships a deterministic `MockLLM` with a stable token estimate, so tests and the demo are green with **no API key and no network**. Swap to real Claude with one env var.

## Quickstart

```bash
pip install -e .
python examples/demo.py
```

Output (produced entirely offline; a mock agent that plans, searches, recalls from memory, and answers):

```
agent_run  research_agent  [dur=11t  tok=0  cost=$0.000034]
  llm_call   plan  [dur=1t  tok=9  cost=$0.000018]
  tool_call  web_search  [dur=1t  tok=0  cost=$0.000000]
  memory_op  recall  [dur=1t  tok=4  cost=$0.000000]
  llm_call   answer  [dur=3t  tok=8  cost=$0.000016]
    tool_call  cite_lookup  [dur=1t  tok=0  cost=$0.000000]

TOTAL  cost=$0.000034  tokens=21
```

Each line shows the span kind, its name, its duration in **ticks** (not seconds), its *self* token count, and its *rolled-up* cost (self + descendants). The `answer` span reads `dur=3t` because it wraps a nested `cite_lookup` tool call — two extra ticks for the child's enter/exit.

## How it works / design decisions

- **A monotonic tick counter instead of a wall clock.** The tracer holds one integer that increments on every span *enter* and *exit*. A leaf span therefore always has `duration >= 1`, and a parent's duration accounts for its children's ticks. No `time.time()` appears anywhere in exported or printed output, which is exactly why the trace is reproducible. (Reach for real timing only in production; the deterministic clock is what makes this testable.)
- **A stack for nesting.** Open spans are pushed onto a stack; a new span takes the stack top as its parent. Closing pops. That is the whole nesting mechanism.
- **Self vs. rolled-up accounting.** Each span stores only *its own* tokens/cost; totals are computed on demand by walking children. This keeps mutation simple and makes `to_dict` emit both views.
- **Cost is derived, never drifted.** `add_tokens` / `set_tokens` recompute `cost = tokens * cost_per_token` every time, so tokens and cost can't fall out of sync. Rates can be global or per-kind (e.g. LLM calls cost tokens; tool calls don't).
- **Offline-first by construction.** The `MockLLM`'s token estimate is a pure function of the text, so a mock run produces stable numbers every test asserts on — no flaky network, no key in CI.

## Using a real model

```bash
export LLM_PROVIDER=anthropic
export ANTHROPIC_API_KEY=sk-...      # never commit this; .env is gitignored
export ANTHROPIC_MODEL=claude-opus-4-8   # optional
```

The `anthropic` SDK is an optional dependency, imported lazily only when this provider is selected. The tracer itself is provider-agnostic — feed it whatever token counts your model reports.

## API sketch

```python
from agent_tracer import Tracer, render_tree, to_json

tracer = Tracer(rates={"llm_call": 2e-6})           # $2 / million LLM tokens

with tracer.span("agent", kind="agent_run") as root:
    with tracer.span("plan", kind="llm_call", tokens=120) as s:
        s.add_tokens(30)                             # accumulate more inside the block

    @tracer.trace("tool_call")                       # decorator form also works
    def search(q): ...
    search("query")

print(render_tree(root))                             # indented tree + total cost
blob = to_json(root)                                 # JSON-serializable trace
```

## Results / metrics

The demo trace above (mock output) totals **21 tokens** across two LLM calls and costs **$0.000034** at a $2/M-token rate, in **11 ticks** of wall-time-free duration. Feed the tracer your model's real token usage and rates to get true per-run cost breakdowns.

## Roadmap

- Async span support (`async with`) for concurrent tool fan-out.
- A flat OTLP-style span list export alongside the nested tree.
- Percentile roll-ups across many traced runs (p50/p95 tokens and cost per span name).
- Optional real-time timing field, kept separate from the deterministic tick clock.
- A tiny HTML flame-graph renderer for a single trace.

---
MIT © 2026 Nick Raddon
