"""A minimal state-graph orchestration engine.

Built to understand what frameworks like LangGraph do under the hood:

* nodes are plain functions ``state -> partial state update``
* edges are static (``a -> b``) or conditional (a router picks the next node)
* cycles are allowed, guarded by ``max_steps``
* every step is checkpointed, so a run can be inspected or resumed
* optional retries per node for flaky steps (LLM / network calls)
"""

from __future__ import annotations

import copy
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

State = dict[str, Any]
Node = Callable[[State], State | None]
Router = Callable[[State], str]

END = "__end__"


@dataclass
class Step:
    node: str
    update: State
    state: State
    seconds: float


@dataclass
class GraphRun:
    state: State
    steps: list[Step] = field(default_factory=list)
    finished: bool = False
    next_node: str | None = None

    @property
    def path(self) -> list[str]:
        return [s.node for s in self.steps]


class GraphError(RuntimeError):
    pass


class StateGraph:
    def __init__(self) -> None:
        self.nodes: dict[str, Node] = {}
        self.retries: dict[str, int] = {}
        self.edges: dict[str, str] = {}
        self.routers: dict[str, tuple[Router, dict[str, str] | None]] = {}
        self.entry: str | None = None

    def add_node(self, name: str, fn: Node, retries: int = 0) -> StateGraph:
        if name in self.nodes or name == END:
            raise GraphError(f"invalid or duplicate node name: {name}")
        self.nodes[name] = fn
        self.retries[name] = retries
        return self

    def add_edge(self, src: str, dst: str) -> StateGraph:
        self.edges[src] = dst
        return self

    def add_conditional_edges(
        self, src: str, router: Router, mapping: dict[str, str] | None = None
    ) -> StateGraph:
        self.routers[src] = (router, mapping)
        return self

    def set_entry(self, name: str) -> StateGraph:
        self.entry = name
        return self

    def validate(self) -> None:
        if self.entry not in self.nodes:
            raise GraphError("entry node is not set or unknown")
        for src, dst in self.edges.items():
            if src not in self.nodes or (dst != END and dst not in self.nodes):
                raise GraphError(f"bad edge {src} -> {dst}")
        for name in self.nodes:
            if name not in self.edges and name not in self.routers:
                raise GraphError(f"node '{name}' has no outgoing edge")

    def _next(self, node: str, state: State) -> str:
        if node in self.routers:
            router, mapping = self.routers[node]
            choice = router(state)
            target = mapping.get(choice, choice) if mapping else choice
            if target != END and target not in self.nodes:
                raise GraphError(f"router of '{node}' returned unknown node '{target}'")
            return target
        return self.edges[node]

    def _call(self, name: str, state: State) -> State:
        attempts = self.retries[name] + 1
        for attempt in range(attempts):
            try:
                return self.nodes[name](copy.deepcopy(state)) or {}
            except Exception:
                if attempt == attempts - 1:
                    raise
        return {}

    def run(
        self,
        state: State,
        *,
        max_steps: int = 25,
        start: str | None = None,
        interrupt_before: set[str] | None = None,
    ) -> GraphRun:
        """Run until END, ``max_steps``, or a node in ``interrupt_before``.

        An interrupted run can be resumed with ``resume(run)`` - this is how a
        human-in-the-loop approval step is implemented.
        """
        self.validate()
        run = GraphRun(state=copy.deepcopy(state))
        return self._loop(run, start or self.entry, max_steps, interrupt_before or set())

    def resume(self, run: GraphRun, *, max_steps: int = 25, updates: State | None = None) -> GraphRun:
        if run.finished or run.next_node is None:
            raise GraphError("run is already finished")
        run.state.update(updates or {})
        return self._loop(run, run.next_node, max_steps, set(), skip_interrupt=True)

    def _loop(self, run, node, max_steps, interrupt_before, skip_interrupt=False) -> GraphRun:
        for _ in range(max_steps):
            if node == END:
                run.finished, run.next_node = True, None
                return run
            if node in interrupt_before and not skip_interrupt:
                run.next_node = node
                return run
            skip_interrupt = False
            t0 = time.perf_counter()
            update = self._call(node, run.state)
            run.state.update(update)
            run.steps.append(Step(node, update, copy.deepcopy(run.state), time.perf_counter() - t0))
            node = self._next(node, run.state)
        if node == END:
            run.finished, run.next_node = True, None
            return run
        raise GraphError(f"exceeded max_steps={max_steps}; possible infinite loop")

    def to_mermaid(self) -> str:
        lines = ["graph TD", f"    START((start)) --> {self.entry}"]
        for src, dst in self.edges.items():
            lines.append(f"    {src} --> {'END((end))' if dst == END else dst}")
        for src, (_, mapping) in self.routers.items():
            for label, dst in (mapping or {}).items():
                lines.append(f"    {src} -.{label}.-> {'END((end))' if dst == END else dst}")
        return "\n".join(lines)
