"""End-to-end RAG: ingest -> chunk -> embed/index -> retrieve -> grounded answer."""

from __future__ import annotations

import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from ailab.llm import LLM, StreamEvent, stream_chat

from .chunking import Chunk, chunk_text
from .conversation import Condenser, HeuristicCondenser, Turn, history_messages
from .embeddings import Embedder, HashingEmbedder
from .rerank import Reranker
from .retriever import HybridRetriever

SYSTEM_PROMPT = """You answer questions using only the numbered sources provided.
Cite every claim with the source number in square brackets, like [1] or [2][3].
If the sources do not contain the answer, say you don't know - do not guess.
Earlier turns of the conversation are context only: the numbered sources in the latest
message are the only ones you may cite."""

NO_SOURCES = "I don't know - nothing relevant is indexed."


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
        condenser: Condenser | None = None,
        max_history_turns: int = 6,
    ):
        self.llm = llm
        self.retriever = HybridRetriever(embedder or HashingEmbedder(), mode=retrieval_mode)
        self.reranker = reranker
        self.condenser = condenser or HeuristicCondenser()
        self.documents: dict[str, dict] = {}  # doc_id -> {"text", "metadata"}
        self.max_history_turns = max_history_turns
        self.rerank_candidates = rerank_candidates
        self.chunk_size = chunk_size
        self.overlap = overlap
        self.top_k = top_k

    def ingest_text(self, text: str, doc_id: str, **metadata) -> int:
        """Index a document. Its original text is kept too, so the index can be rebuilt."""
        chunks = chunk_text(
            text, size=self.chunk_size, overlap=self.overlap, doc_id=doc_id, metadata=metadata
        )
        self.retriever.add(chunks)
        self.documents[doc_id] = {"text": text, "metadata": dict(metadata)}
        return len(chunks)

    def delete_doc(self, doc_id: str) -> int:
        """Remove a document and its chunks. Returns how many chunks were removed."""
        self.documents.pop(doc_id, None)
        return self.retriever.delete_doc(doc_id)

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

    def retrieve(self, question: str, where=None) -> list[Chunk]:
        """First stage (plus the reranker, if any): the sources an answer will cite."""
        if self.reranker:
            candidates = self.retriever.retrieve(question, k=self.rerank_candidates, where=where)
            return self.reranker.rerank(question, candidates, self.top_k)
        return self.retriever.retrieve(question, k=self.top_k, where=where)

    def search_query(self, question: str, history: Sequence[Turn] = ()) -> str:
        """What to retrieve with: the question itself, or a standalone rewrite of a follow-up."""
        return self.condenser.condense(history, question) if history else question

    def _messages(self, question: str, chunks: list[Chunk], history: Sequence[Turn] = ()) -> list[dict]:
        return [
            *history_messages(history, self.max_history_turns),
            {"role": "user", "content": f"Sources:\n{self.build_context(chunks)}\n\nQuestion: {question}"},
        ]

    @staticmethod
    def _answer(text: str, chunks: list[Chunk]) -> Answer:
        cited = sorted({int(n) for n in re.findall(r"\[(\d+)\]", text)})
        return Answer(text, chunks, cited)

    def answer(self, question: str, chunks: list[Chunk], history: Sequence[Turn] = ()) -> Answer:
        """Generate an answer over already-retrieved ``chunks``."""
        if not chunks:
            return Answer(NO_SOURCES, [])
        response = self.llm.chat(self._messages(question, chunks, history), system=SYSTEM_PROMPT)
        return self._answer(response.text, chunks)

    def query(self, question: str, where=None, history: Sequence[Turn] = ()) -> Answer:
        chunks = self.retrieve(self.search_query(question, history), where=where)
        return self.answer(question, chunks, history)

    def stream_answer(
        self, question: str, chunks: list[Chunk], history: Sequence[Turn] = ()
    ) -> Iterator[StreamEvent]:
        """Stream an answer over already-retrieved ``chunks``.

        Yields ``text`` (and possibly ``fallback``) events, then one ``done`` event whose
        ``data`` is the final ``Answer`` with citations parsed from the full text. Raises
        ``LLMRefusal`` after any partial text if the model declined."""
        if not chunks:
            yield StreamEvent("text", NO_SOURCES)
            yield StreamEvent("done", Answer(NO_SOURCES, []))
            return
        parts: list[str] = []
        for event in stream_chat(self.llm, self._messages(question, chunks, history), system=SYSTEM_PROMPT):
            if event.type == "done":
                # Prefer the final message's text; it is the source of truth for citations.
                text = event.data.text or "".join(parts)
                yield StreamEvent("done", self._answer(text, chunks))
                return
            if event.type == "text":
                parts.append(event.data)
            yield event
