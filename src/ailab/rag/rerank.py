"""Second-stage reranking: retrieve many candidates cheaply, then rescore the top ones.

A bi-encoder (embedding model) encodes the query and each passage separately, so
it can search millions of vectors but never sees them together. A reranker reads
the query and one passage *together*, which is much more accurate and much more
expensive, so it is only run on the top ``candidates`` from the first stage.

* ``CrossEncoderReranker`` - a local cross-encoder model (ms-marco MiniLM, BGE reranker)
* ``LLMReranker`` - asks an LLM to grade each passage 0-3, using structured output
"""

from __future__ import annotations

from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, Field

from ailab.llm import LLM

from .chunking import Chunk


class Reranker(Protocol):
    def rerank(self, query: str, chunks: Sequence[Chunk], top_k: int) -> list[Chunk]: ...


class Retriever(Protocol):
    def retrieve(self, query: str, k: int = 4, candidates: int = 20, where=None) -> list[Chunk]: ...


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
        scored = zip(self.scores(query, chunks), range(len(chunks)), chunks, strict=True)
        # Sort by score, breaking ties by the first-stage order (stable and deterministic).
        return [c for _, _, c in sorted(scored, key=lambda x: (-x[0], x[1]))][:top_k]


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

    def rerank(self, query: str, chunks: Sequence[Chunk], top_k: int) -> list[Chunk]:
        if not chunks:
            return []
        passages = "\n\n".join(f"[{i}] {c.text[: self.max_chars]}" for i, c in enumerate(chunks))
        grades = self.llm.parse(
            [{"role": "user", "content": f"Query: {query}\n\nPassages:\n{passages}"}],
            Grades,
            system=LLM_RERANK_PROMPT,
        )
        score = {g.index: g.score for g in grades.grades if 0 <= g.index < len(chunks)}
        order = sorted(range(len(chunks)), key=lambda i: (-score.get(i, -1), i))
        return [chunks[i] for i in order[:top_k]]


class RerankingRetriever:
    """Wraps any retriever: fetch ``candidates`` chunks, rerank, return the top ``k``."""

    def __init__(self, retriever: Retriever, reranker: Reranker, candidates: int = 20):
        self.retriever = retriever
        self.reranker = reranker
        self.candidates = candidates

    def retrieve(self, query: str, k: int = 4, candidates: int | None = None, where=None) -> list[Chunk]:
        n = candidates or self.candidates
        first_stage = self.retriever.retrieve(query, k=n, candidates=max(n, 20), where=where)
        return self.reranker.rerank(query, first_stage, k)
