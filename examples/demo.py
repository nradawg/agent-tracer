"""Trace a small MOCK agent run and print the span tree + total cost rollup.

    python examples/demo.py

Everything here is deterministic: the tracer's tick clock is a monotonic integer
(not wall-clock time) and the MockLLM reports a stable token count, so this prints
the same tree and the same cost on every run.
"""

from agent_tracer import MockLLM, Tracer, render_tree

# $2 per million LLM tokens; tool/memory work is free of token cost here.
RATES = {"llm_call": 2e-6, "tool_call": 0.0, "memory_op": 0.0}


def main() -> None:
    llm = MockLLM()
    tracer = Tracer(rates=RATES)

    # A tool the agent can call, traced via the decorator form.
    @tracer.trace("tool_call", name="web_search")
    def web_search(query: str) -> str:
        return f"results for {query}"

    with tracer.span("research_agent", kind="agent_run") as root:
        # 1) Plan: one LLM call.
        with tracer.span("plan", kind="llm_call") as plan:
            _, used = llm.complete_with_usage("Plan how to answer: capital of France?")
            plan.add_tokens(used)
            plan.attributes["model"] = "mock"

        # 2) Act: call a tool (decorated), then read from memory.
        web_search("capital of France")
        with tracer.span("recall", kind="memory_op", attributes={"store": "vector"}) as mem:
            mem.add_tokens(4)  # a few tokens to embed the query

        # 3) Answer: a second LLM call that also drives a nested tool call.
        with tracer.span("answer", kind="llm_call") as answer:
            _, used = llm.complete_with_usage("Write the final answer about France.")
            answer.add_tokens(used)
            with tracer.span("cite_lookup", kind="tool_call"):
                pass

    print(render_tree(root))


if __name__ == "__main__":
    main()
