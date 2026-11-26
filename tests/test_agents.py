from ailab.agents import Agent, Supervisor, tool
from ailab.llm import ScriptedLLM, text_response, tool_response


@tool
def add(a: int, b: int) -> int:
    """Add two integers."""
    return a + b


@tool
def boom() -> str:
    """Always fails."""
    raise ValueError("kaput")


def test_tool_schema_from_type_hints():
    spec = add.spec()
    assert spec["name"] == "add" and spec["description"] == "Add two integers."
    assert spec["input_schema"]["properties"] == {"a": {"type": "integer"}, "b": {"type": "integer"}}
    assert spec["input_schema"]["required"] == ["a", "b"]


def test_agent_loop_runs_parallel_tools_and_reports_errors():
    llm = ScriptedLLM(
        [
            tool_response(("t1", "add", {"a": 2, "b": 3}), ("t2", "boom", {}), ("t3", "nope", {})),
            text_response("2 + 3 = 5"),
        ]
    )
    result = Agent("calc", llm, "You do math.", tools=[add, boom]).run("2+3?")
    assert result.output == "2 + 3 = 5" and result.turns == 2
    tool_results = result.messages[2]["content"]
    assert [r["tool_use_id"] for r in tool_results] == ["t1", "t2", "t3"]
    assert tool_results[0]["content"] == "5" and "is_error" not in tool_results[0]
    assert "kaput" in tool_results[1]["content"] and tool_results[1]["is_error"]
    assert tool_results[2]["is_error"]


def test_agent_turn_limit():
    llm = ScriptedLLM(lambda m, s: tool_response(("t", "add", {"a": 1, "b": 1})))
    result = Agent("loop", llm, "x", tools=[add], max_turns=3).run("go")
    assert result.stopped_early and len(result.tool_calls) == 3


def test_supervisor_delegates_to_workers():
    researcher = Agent("researcher", ScriptedLLM(["Fact: RRF fuses rankings."]), "Finds facts.\nBe precise.")
    writer = Agent("writer", ScriptedLLM(["A short paragraph about RRF."]), "Writes prose.")
    boss_llm = ScriptedLLM(
        [
            tool_response(("d1", "delegate_to_researcher", {"brief": "What is RRF?"})),
            tool_response(("d2", "delegate_to_writer", {"brief": "Write about: RRF fuses rankings."})),
            text_response("Final: A short paragraph about RRF."),
        ]
    )
    sup = Supervisor(boss_llm, [researcher, writer])
    result = sup.run("Explain RRF")
    assert result.output.startswith("Final:")
    assert [e["worker"] for e in sup.log] == ["researcher", "writer"]
    tools = {t["name"] for t in boss_llm.calls[0]["tools"]}
    assert tools == {"delegate_to_researcher", "delegate_to_writer"}
    assert "- researcher: Finds facts." in boss_llm.calls[0]["system"]
