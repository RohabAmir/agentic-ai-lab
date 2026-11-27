"""End-to-end RAG: ingest -> chunk -> embed/index -> retrieve -> grounded answer."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

from ailab.llm import LLM

from .chunking import Chunk, chunk_text
from .embeddings import Embedder, HashingEmbedder
from .rerank import Reranker
from .retriever import HybridRetriever

SYSTEM_PROMPT = """You answer questions using only the numbered sources provided.
Cite every claim with the source number in square brackets, like [1] or [2][3].
If the sources do not contain the answer, say you don't know - do not guess."""


@dataclass
class Answer:
    text: str
    sources: list[Chunk]
    cited: list[int] = field(default_factory=list)

    @property
    def grounded(self) -> bool:
        """True when the answer cites at least one source and only real ones."""
        return bool(self.cited) and all(1 <= c <= len(self.sources) for c in self.cited)


class RAGPipeline:
    def __init__(
        self,
        llm: LLM,
        embedder: Embedder | None = None,
        chunk_size: int = 800,
        overlap: int = 100,
        top_k: int = 4,
        reranker: Reranker | None = None,
        rerank_candidates: int = 20,
        retrieval_mode: str = "hybrid",
    ):
        self.llm = llm
        self.retriever = HybridRetriever(embedder or HashingEmbedder(), mode=retrieval_mode)
        self.reranker = reranker
        self.rerank_candidates = rerank_candidates
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.top_k = top_k

    def ingest_text(self, text: str, doc_id: str, **metadata) -> int:
        chunks = chunk_text(
            text, size=self.chunk_size, overlap=self.overlap, doc_id=doc_id, metadata=metadata
        )
        self.retriever.add(chunks)
        return len(chunks)

    def ingest_dir(self, path: str | Path, pattern: str = "*.md") -> int:
        total = 0
        for file in sorted(Path(path).glob(pattern)):
            total += self.ingest_text(file.read_text(), doc_id=file.stem, source=str(file))
        return total

    @staticmethod
    def build_context(chunks: list[Chunk]) -> str:
        return "\n\n".join(
            f"[{i}] (from {c.metadata.get('doc_id', '?')})\n{c.text}" for i, c in enumerate(chunks, 1)
        )

    def query(self, question: str, where=None) -> Answer:
        if self.reranker:
            candidates = self.retriever.retrieve(question, k=self.rerank_candidates, where=where)
            chunks = self.reranker.rerank(question, candidates, self.top_k)
        else:
            chunks = self.retriever.retrieve(question, k=self.top_k, where=where)
        if not chunks:
            return Answer("I don't know - nothing relevant is indexed.", [])
        prompt = f"Sources:\n{self.build_context(chunks)}\n\nQuestion: {question}"
        response = self.llm.chat([{"role": "user", "content": prompt}], system=SYSTEM_PROMPT)
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", response.text)})
        return Answer(response.text, chunks, cited)
