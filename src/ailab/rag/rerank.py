"""Second-stage reranking: retrieve many candidates cheaply, then rescore the top ones.

A bi-encoder (embedding model) encodes the query and each passage separately, so
it can search millions of vectors but never sees them together. A reranker reads
the query and one passage *together*, which is much more accurate and much more
expensive, so it is only run on the top ``candidates`` from the first stage.

* ``CrossEncoderReranker`` - a local cross-encoder model (ms-marco MiniLM, BGE reranker)
* ``LLMReranker`` - asks an LLM to grade each passage 0-3, using structured output

``RerankingRetriever`` can also *blend* the first-stage and reranker scores instead
of letting the reranker replace the ranking outright (``alpha`` < 1). That keeps the
first stage's opinion when the reranker is unsure or out of its domain.
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, Field

from ailab.llm import LLM

from .chunking import Chunk


class Reranker(Protocol):
    def scores(self, query: str, chunks: Sequence[Chunk]) -> list[float]: ...

    def rerank(self, query: str, chunks: Sequence[Chunk], top_k: int) -> list[Chunk]: ...


class Retriever(Protocol):
    def retrieve(self, query: str, k: int = 4, candidates: int = 20, where=None) -> list[Chunk]: ...


def _order(chunks: Sequence[Chunk], scores: Sequence[float]) -> list[Chunk]:
    """Sort by score, breaking ties by the first-stage order (stable and deterministic)."""
    order = sorted(range(len(chunks)), key=lambda i: (-scores[i], i))
    return [chunks[i] for i in order]


def _minmax(values: Sequence[float]) -> list[float]:
    lo, hi = min(values), max(values)
    return [1.0 if hi == lo else (v - lo) / (hi - lo) for v in values]


def _rank_scores(values: Sequence[float], k: int = 60) -> list[float]:
    """Replace each score by 1 / (k + rank), the reciprocal-rank-fusion term."""
    order = sorted(range(len(values)), key=lambda i: (-values[i], i))
    out = [0.0] * len(values)
    for rank, i in enumerate(order):
        out[i] = 1.0 / (k + rank + 1)
    return out


BLEND_METHODS = ("minmax", "rank")


def blend_scores(
    first: Sequence[float], rerank: Sequence[float], alpha: float, method: str = "minmax"
) -> list[float]:
    """``alpha * reranker + (1 - alpha) * first stage``, after putting both on one scale.

    * ``minmax`` rescales each list to [0, 1] within the query, keeping score gaps:
      a reranker that is very sure about one passage can still override the first stage.
    * ``rank`` uses only the orderings (weighted reciprocal rank fusion), which is robust
      to badly calibrated scores but ignores how large the gaps are.
    """
    if len(first) != len(rerank):
        raise ValueError("score lists must have the same length")
    if not 0.0 <= alpha <= 1.0:
        raise ValueError("alpha must be in [0, 1]")
    if method not in BLEND_METHODS:
        raise ValueError(f"method must be one of {BLEND_METHODS}")
    if not first:
        return []
    norm = _minmax if method == "minmax" else _rank_scores
    a, b = norm(first), norm(rerank)
    return [alpha * r + (1 - alpha) * f for f, r in zip(a, b, strict=True)]


class CrossEncoderReranker:
    """Scores (query, passage) pairs with a sentence-transformers ``CrossEncoder``."""

    def __init__(self, model_name: str = "cross-encoder/ms-marco-MiniLM-L6-v2", model=None, batch_size=32):
        if model is None:
            from sentence_transformers import CrossEncoder

            model = CrossEncoder(model_name)
        self.model = model
        self.model_name = model_name
        self.batch_size = batch_size

    def scores(self, query: str, chunks: Sequence[Chunk]) -> list[float]:
        if not chunks:
            return []
        pairs = [(query, c.text) for c in chunks]
        return [float(s) for s in self.model.predict(pairs, batch_size=self.batch_size)]

    def rerank(self, query: str, chunks: Sequence[Chunk], top_k: int) -> list[Chunk]:
        return _order(chunks, self.scores(query, chunks))[:top_k]


class PassageGrade(BaseModel):
    index: int = Field(description="The passage number shown in brackets.")
    score: int = Field(ge=0, le=3, description="0 irrelevant, 1 related, 2 partly answers, 3 answers it.")


class Grades(BaseModel):
    grades: list[PassageGrade]


LLM_RERANK_PROMPT = """You grade search results. For each numbered passage, score how well it answers
the query: 0 = irrelevant, 1 = same topic but does not answer, 2 = partly answers,
3 = directly answers. Grade every passage. Judge only the passage text."""


class LLMReranker:
    """Grades all candidates in one structured-output call (listwise, cheap in calls).

    Passages the model skips keep score -1, so they sink but are not dropped.
    """

    def __init__(self, llm: LLM, max_chars: int = 1200):
        self.llm = llm
        self.max_chars = max_chars

    def scores(self, query: str, chunks: Sequence[Chunk]) -> list[float]:
        if not chunks:
            return []
        passages = "\n\n".join(f"[{i}] {c.text[: self.max_chars]}" for i, c in enumerate(chunks))
        grades = self.llm.parse(
            [{"role": "user", "content": f"Query: {query}\n\nPassages:\n{passages}"}],
            Grades,
            system=LLM_RERANK_PROMPT,
        )
        score = {g.index: g.score for g in grades.grades if 0 <= g.index < len(chunks)}
        return [float(score.get(i, -1)) for i in range(len(chunks))]

    def rerank(self, query: str, chunks: Sequence[Chunk], top_k: int) -> list[Chunk]:
        return _order(chunks, self.scores(query, chunks))[:top_k]


class RerankingRetriever:
    """Wraps any retriever: fetch ``candidates`` chunks, rerank, return the top ``k``.

    ``alpha`` = 1 lets the reranker decide alone; ``alpha`` = 0 keeps the first-stage
    order; values in between blend the two with ``blend_scores``. When the first stage
    has no ``retrieve_scored``, its rank order stands in for its scores.
    """

    def __init__(
        self,
        retriever: Retriever,
        reranker: Reranker,
        candidates: int = 20,
        alpha: float = 1.0,
        method: str = "minmax",
    ):
        blend_scores([0.0], [0.0], alpha, method)  # validate arguments early
        self.retriever = retriever
        self.reranker = reranker
        self.candidates = candidates
        self.alpha = alpha
        self.method = method

    def _first_stage(self, query: str, n: int, where) -> tuple[list[Chunk], list[float]]:
        scored = getattr(self.retriever, "retrieve_scored", None)
        if scored:
            pairs = scored(query, k=n, candidates=max(n, 20), where=where)
            return [c for c, _ in pairs], [s for _, s in pairs]
        chunks = self.retriever.retrieve(query, k=n, candidates=max(n, 20), where=where)
        return chunks, [-float(rank) for rank in range(len(chunks))]

    def retrieve(self, query: str, k: int = 4, candidates: int | None = None, where=None) -> list[Chunk]:
        chunks, first = self._first_stage(query, candidates or self.candidates, where)
        if not chunks or self.alpha == 0:
            return chunks[:k]
        second = self.reranker.scores(query, chunks)
        final = second if self.alpha == 1 else blend_scores(first, second, self.alpha, self.method)
        return _order(chunks, final)[:k]
