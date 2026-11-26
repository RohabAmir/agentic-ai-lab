"""Supervisor / worker multi-agent pattern ("agents as tools").

A supervisor agent gets one ``delegate_to_<worker>`` tool per specialist. Each
specialist runs in its own fresh context, so heavy reading or tool use stays out
of the supervisor's context; only the specialist's final answer comes back.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass, field

from ailab.llm import LLM

from .agent import Agent, AgentResult
from .tools import Tool

SUPERVISOR_PROMPT = """You coordinate a team of specialist agents.
Break the user's task into sub-tasks and delegate each one to the best specialist
using the delegate_to_* tools. Give each specialist a self-contained brief - they
cannot see this conversation. When you have what you need, write the final answer.

Specialists:
{roster}"""


@dataclass
class Supervisor:
    llm: LLM
    workers: Sequence[Agent]
    max_turns: int = 12
    log: list[dict[str, str]] = field(default_factory=list)

    def _delegate_tool(self, worker: Agent) -> Tool:
        def run(brief: str) -> str:
            result = worker.run(brief)
            self.log.append({"worker": worker.name, "brief": brief, "output": result.output})
            return result.output

        schema = {
            "type": "object",
            "properties": {"brief": {"type": "string", "description": "Self-contained task."}},
            "required": ["brief"],
            "additionalProperties": False,
        }
        return Tool(f"delegate_to_{worker.name}", worker.instructions.splitlines()[0], schema, run)

    def run(self, task: str) -> AgentResult:
        roster = "\n".join(f"- {w.name}: {w.instructions.splitlines()[0]}" for w in self.workers)
        boss = Agent(
            "supervisor",
            self.llm,
            SUPERVISOR_PROMPT.format(roster=roster),
            tools=[self._delegate_tool(w) for w in self.workers],
            max_turns=self.max_turns,
        )
        return boss.run(task)
