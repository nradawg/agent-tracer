import json

import pytest

from agent_tracer import MockLLM, Span, Tracer, estimate_tokens, render_tree, to_dict, to_json


def test_span_nesting_sets_parent_and_children():
    tracer = Tracer()
    with tracer.span("root", kind="agent_run") as root:
        with tracer.span("child", kind="llm_call") as child:
            pass
    assert root.parent_id is None
    assert child.parent_id == root.span_id
    assert root.children == [child]
    assert child.children == []


def test_monotonic_ticks_are_deterministic_and_positive():
    tracer = Tracer()
    with tracer.span("root", kind="agent_run") as root:
        with tracer.span("a", kind="llm_call") as a:
            pass
        with tracer.span("b", kind="tool_call") as b:
            pass
    # Exact tick sequence for this known program (counter starts at 0).
    assert (root.start_tick, root.end_tick) == (1, 6)
    assert (a.start_tick, a.end_tick) == (2, 3)
    assert (b.start_tick, b.end_tick) == (4, 5)
    # Every duration is a positive tick delta, never a wall-clock value.
    assert root.duration == 5
    assert a.duration == 1 and b.duration == 1
    for s in (root, a, b):
        assert s.duration > 0


def test_cost_is_tokens_times_rate():
    tracer = Tracer(cost_per_token=0.5)
    with tracer.span("root", kind="agent_run") as root:
        root.add_tokens(10)
    assert root.tokens == 10
    assert root.cost == pytest.approx(5.0)


def test_per_kind_rates_override_default():
    tracer = Tracer(cost_per_token=0.0, rates={"llm_call": 2.0})
    with tracer.span("root", kind="agent_run") as root:
        with tracer.span("call", kind="llm_call", tokens=3) as call:
            pass
    assert root.cost == 0.0
    assert call.cost == pytest.approx(6.0)


def test_rollup_tokens_and_cost_equal_self_plus_children():
    tracer = Tracer(cost_per_token=2.0)
    with tracer.span("root", kind="agent_run", tokens=5) as root:
        with tracer.span("c1", kind="llm_call", tokens=10):
            pass
        with tracer.span("c2", kind="tool_call", tokens=20):
            pass
    assert root.rollup_tokens() == 35
    assert root.rollup_cost() == pytest.approx(70.0)  # 35 tokens * 2.0


def test_to_dict_and_to_json_roundtrip_and_are_serializable():
    tracer = Tracer(cost_per_token=1.0)
    with tracer.span("root", kind="agent_run", tokens=1) as root:
        with tracer.span("child", kind="llm_call", tokens=2, attributes={"model": "mock"}):
            pass
    d = to_dict(root)
    # Round-trips through JSON without loss.
    assert json.loads(to_json(root)) == d
    assert d["rollup_tokens"] == 3
    assert d["children"][0]["name"] == "child"
    assert d["children"][0]["attributes"] == {"model": "mock"}
    assert d["duration"] == root.duration


def test_render_tree_indents_child_and_shows_total():
    tracer = Tracer(cost_per_token=1.0)
    with tracer.span("root", kind="agent_run", tokens=1) as root:
        with tracer.span("child", kind="llm_call", tokens=2):
            pass
    out = render_tree(root)
    lines = out.splitlines()
    assert lines[0].startswith("agent_run")  # root at depth 0, no indent
    child_line = next(line for line in lines if "child" in line)
    assert child_line.startswith("  ")  # child is indented under the parent
    assert any(line.startswith("TOTAL") and "cost=$" in line for line in lines)


def test_decorator_form_creates_a_span():
    tracer = Tracer(cost_per_token=1.0)

    @tracer.trace("tool_call", name="search")
    def search(q):
        return q.upper()

    with tracer.span("root", kind="agent_run") as root:
        result = search("hi")
    assert result == "HI"
    assert len(root.children) == 1
    assert root.children[0].name == "search"
    assert root.children[0].kind == "tool_call"


def test_no_real_timestamps_in_export():
    tracer = Tracer(cost_per_token=1.0)
    with tracer.span("root", kind="agent_run") as root:
        with tracer.span("child", kind="llm_call"):
            pass
    d = to_dict(root)
    # Ticks are the small deterministic integers we expect, not epoch seconds.
    for value in (d["start_tick"], d["end_tick"], d["children"][0]["start_tick"]):
        assert isinstance(value, int)
        assert 0 < value < 100  # a real Unix timestamp would be ~1.7e9


def test_mock_llm_token_estimate_is_deterministic():
    llm = MockLLM()
    _, a = llm.complete_with_usage("capital of France?")
    _, b = llm.complete_with_usage("capital of France?")
    assert a == b
    assert estimate_tokens("one two three") == 3
    assert estimate_tokens("") == 0


def test_open_span_duration_raises():
    span = Span(name="x", kind="llm_call", span_id=0, start_tick=1)
    with pytest.raises(ValueError):
        _ = span.duration
