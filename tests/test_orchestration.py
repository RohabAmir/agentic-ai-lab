import pytest

from ailab.orchestration import END, StateGraph
from ailab.orchestration.graph import GraphError


def counter_graph() -> StateGraph:
    g = StateGraph()
    g.add_node("inc", lambda s: {"n": s["n"] + 1})
    g.add_node("done", lambda s: {"msg": f"reached {s['n']}"})
    g.set_entry("inc")
    g.add_conditional_edges(
        "inc", lambda s: "loop" if s["n"] < 3 else "stop", {"loop": "inc", "stop": "done"}
    )
    g.add_edge("done", END)
    return g


def test_cycles_and_conditional_routing():
    run = counter_graph().run({"n": 0})
    assert run.finished and run.state == {"n": 3, "msg": "reached 3"}
    assert run.path == ["inc", "inc", "inc", "done"]


def test_max_steps_guards_infinite_loops():
    g = StateGraph().add_node("spin", lambda s: {}).set_entry("spin").add_edge("spin", "spin")
    with pytest.raises(GraphError):
        g.run({}, max_steps=5)


def test_interrupt_and_resume():
    g = counter_graph()
    run = g.run({"n": 0}, interrupt_before={"done"})
    assert not run.finished and run.next_node == "done"
    run = g.resume(run, updates={"n": 42})
    assert run.finished and run.state["msg"] == "reached 42"


def test_retries_flaky_node():
    attempts = {"n": 0}

    def flaky(state):
        attempts["n"] += 1
        if attempts["n"] < 3:
            raise TimeoutError
        return {"ok": True}

    g = StateGraph().add_node("f", flaky, retries=2).set_entry("f").add_edge("f", END)
    assert g.run({}).state == {"ok": True}


def test_validation_and_mermaid():
    with pytest.raises(GraphError):
        StateGraph().add_node("a", lambda s: {}).set_entry("a").run({})
    assert "inc -.stop.-> done" in counter_graph().to_mermaid()
