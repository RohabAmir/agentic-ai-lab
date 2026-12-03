"""Multi-turn RAG: follow-up questions and conversation history.

A follow-up such as "Does it work offline?" can't be searched on its own words: "it" is
in the previous turn. Before retrieval, a *condenser* rewrites the latest question into a
standalone search query; the answer step then also sees the earlier turns.

* ``LLMCondenser`` - asks the model to rewrite the question (structured output).
* ``HeuristicCondenser`` - no model: if the question looks like a follow-up (a pronoun,
  a leading "and/what about", or very few content words), prepend the previous question.

``examples/eval_followups.py`` measures both, including topic switches where rewriting a
question that was already standalone could make retrieval worse.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Protocol

from pydantic import BaseModel, Field

from ailab.llm import LLM

from .embeddings import tokenize
from .retriever import STOPWORDS


@dataclass(frozen=True)
class Turn:
    question: str
    answer: str


class Condenser(Protocol):
    def condense(self, history: Sequence[Turn], question: str) -> str: ...


_REFERS_BACK = re.compile(
    r"\b(it|its|it's|they|them|their|theirs|that|this|those|these|there|one|ones|too|also|either)\b",
    re.IGNORECASE,
)
_CONNECTIVE = re.compile(r"^\s*(and|or|but|so|then|what about|how about|same for|what if)\b", re.IGNORECASE)


def content_words(text: str) -> list[str]:
    return [t for t in tokenize(text) if t not in STOPWORDS]


def looks_like_follow_up(question: str, max_content_words: int = 4) -> bool:
    return bool(
        _REFERS_BACK.search(question)
        or _CONNECTIVE.search(question)
        or len(content_words(question)) <= max_content_words
    )


class HeuristicCondenser:
    """Prepend the previous question when the new one looks like a follow-up."""

    def __init__(self, max_content_words: int = 4):
        self.max_content_words = max_content_words

    def condense(self, history: Sequence[Turn], question: str) -> str:
        if history and looks_like_follow_up(question, self.max_content_words):
            return f"{history[-1].question} {question}"
        return question


class StandaloneQuestion(BaseModel):
    query: str = Field(
        description="The latest question rewritten so it makes sense without the conversation."
    )


CONDENSE_PROMPT = """Rewrite the user's latest question as a standalone search query for a help-center
knowledge base. Resolve pronouns and references using the conversation so far. If the question
already stands on its own (including when the user changes topic), return it unchanged.
Return only the query, in the user's language."""


class LLMCondenser:
    """Model-based rewrite. Falls back to the heuristic if the model call fails, so a
    condensing problem degrades retrieval quality instead of failing the request."""

    def __init__(self, llm: LLM, max_turns: int = 4, fallback: Condenser | None = None):
        self.llm = llm
        self.max_turns = max_turns
        self.fallback = fallback or HeuristicCondenser()

    def condense(self, history: Sequence[Turn], question: str) -> str:
        if not history:
            return question
        transcript = "\n".join(
            f"User: {t.question}\nAssistant: {_clip(t.answer, 600)}" for t in history[-self.max_turns :]
        )
        prompt = f"Conversation so far:\n{transcript}\n\nLatest question: {question}"
        try:
            rewritten = self.llm.parse(
                [{"role": "user", "content": prompt}], StandaloneQuestion, system=CONDENSE_PROMPT
            )
            return rewritten.query.strip() or question
        except Exception:
            return self.fallback.condense(history, question)


_CITATION = re.compile(r"\s*\[\d+\]")


def _clip(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 1].rstrip() + "…"


def history_messages(history: Sequence[Turn], max_turns: int = 6, max_answer_chars: int = 2000) -> list[dict]:
    """Earlier turns as alternating user/assistant messages: the most recent ``max_turns``,
    with long answers clipped, so a long chat can't crowd the sources out of the prompt."""
    messages: list[dict] = []
    for turn in history[-max_turns:] if max_turns else []:
        # Citation numbers in old answers pointed at *that* turn's sources; left in, they
        # invite the model to cite [n] against a different source list.
        answer = _CITATION.sub("", turn.answer).strip()
        messages.append({"role": "user", "content": turn.question})
        messages.append({"role": "assistant", "content": _clip(answer, max_answer_chars) or "(no answer)"})
    return messages
