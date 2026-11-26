"""A tool-using agent with an explicit, inspectable loop.

The loop is written by hand on purpose (rather than using a framework's tool
runner) to make every moving part visible: tool dispatch, parallel tool calls,
error results, turn limits and a full transcript.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any

from ailab.llm import LLM

from .tools import Tool


@dataclass
class AgentResult:
    output: str
    turns: int
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    messages: list[dict[str, Any]] = field(default_factory=list)
    stopped_early: bool = False


class Agent:
    def __init__(
        self,
        name: str,
        llm: LLM,
        instructions: str,
        tools: Sequence[Tool] = (),
        max_turns: int = 10,
    ):
        self.name = name
        self.llm = llm
        self.instructions = instructions
        self.tools = {t.name: t for t in tools}
        self.max_turns = max_turns

    def _execute(self, call: Any) -> dict[str, Any]:
        tool = self.tools.get(call.name)
        if tool is None:
            content, is_error = f"Unknown tool '{call.name}'", True
        else:
            try:
                content, is_error = tool(**call.input), False
            except Exception as exc:  # report the failure to the model, don't crash
                content, is_error = f"{type(exc).__name__}: {exc}", True
        result = {"type": "tool_result", "tool_use_id": call.id, "content": content}
        if is_error:
            result["is_error"] = True
        return result

    def run(self, task: str, history: Sequence[dict[str, Any]] = ()) -> AgentResult:
        messages: list[dict[str, Any]] = [*history, {"role": "user", "content": task}]
        specs = [t.spec() for t in self.tools.values()] or None
        calls: list[dict[str, Any]] = []
        for turn in range(1, self.max_turns + 1):
            response = self.llm.chat(messages, system=self.instructions, tools=specs)
            messages.append({"role": "assistant", "content": response.raw_content})
            if response.stop_reason == "pause_turn":
                continue
            if response.stop_reason != "tool_use":
                return AgentResult(response.text, turn, calls, messages)
            # All results for one turn go back in a single user message.
            results = []
            for call in response.tool_calls:
                result = self._execute(call)
                calls.append({"tool": call.name, "input": call.input, "error": "is_error" in result})
                results.append(result)
            messages.append({"role": "user", "content": results})
        return AgentResult("Stopped: turn limit reached.", self.max_turns, calls, messages, True)
