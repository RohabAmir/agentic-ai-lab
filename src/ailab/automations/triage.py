"""AI automation: support-ticket triage as an orchestrated workflow.

classify (structured output) -> route:
  * urgent / low confidence  -> pause for human review (interrupt)
  * answerable from the KB   -> draft a grounded reply with RAG
  * otherwise                -> open an engineering issue

Shows how the pieces combine: structured outputs, RAG, the graph engine and
human-in-the-loop checkpoints.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from pydantic import BaseModel, Field

from ailab.llm import LLM
from ailab.orchestration import END, GraphRun, StateGraph
from ailab.rag import RAGPipeline

CLASSIFY_PROMPT = """Classify the support ticket. Be calibrated: use a confidence
below 0.6 when the ticket is ambiguous."""


class TriageDecision(BaseModel):
    category: Literal["billing", "bug", "how_to", "account", "other"]
    priority: Literal["low", "medium", "high", "urgent"]
    confidence: float = Field(ge=0, le=1)
    summary: str


@dataclass
class Ticket:
    id: str
    subject: str
    body: str


class TriageWorkflow:
    def __init__(self, llm: LLM, kb: RAGPipeline, review_threshold: float = 0.6):
        self.llm = llm
        self.kb = kb
        self.review_threshold = review_threshold
        self.graph = self._build()

    def _classify(self, state):
        t: Ticket = state["ticket"]
        decision = self.llm.parse(
            [{"role": "user", "content": f"Subject: {t.subject}\n\n{t.body}"}],
            TriageDecision,
            system=CLASSIFY_PROMPT,
        )
        return {"decision": decision}

    def _route(self, state) -> str:
        d: TriageDecision = state["decision"]
        if state.get("approved") is False:
            return "escalate"
        if d.priority == "urgent" or d.confidence < self.review_threshold:
            return "review" if "approved" not in state else "draft"
        return "draft" if d.category in {"how_to", "billing", "account"} else "escalate"

    def _review(self, state):
        return {"reviewed": True}

    def _draft(self, state):
        t: Ticket = state["ticket"]
        answer = self.kb.query(f"{t.subject}\n{t.body}")
        action = "reply" if answer.grounded else "escalate"
        return {"action": action, "reply": answer.text if answer.grounded else None}

    def _escalate(self, state):
        d: TriageDecision = state["decision"]
        return {"action": "issue", "issue_title": f"[{d.priority}] {d.summary}"}

    def _after_draft(self, state) -> str:
        return END if state["action"] == "reply" else "escalate"

    def _build(self) -> StateGraph:
        g = StateGraph()
        g.add_node("classify", self._classify, retries=2)
        g.add_node("review", self._review)
        g.add_node("draft", self._draft)
        g.add_node("escalate", self._escalate)
        g.set_entry("classify")
        g.add_conditional_edges("classify", self._route)
        g.add_conditional_edges("review", self._route)
        g.add_conditional_edges("draft", self._after_draft)
        g.add_edge("escalate", END)
        return g

    def run(self, ticket: Ticket) -> GraphRun:
        """Runs until done, or pauses before ``review`` for a human decision."""
        return self.graph.run({"ticket": ticket}, interrupt_before={"review"})

    def approve(self, run: GraphRun, approved: bool) -> GraphRun:
        return self.graph.resume(run, updates={"approved": approved})
