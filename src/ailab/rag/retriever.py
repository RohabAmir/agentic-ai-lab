"""Hybrid retrieval: BM25 (lexical) + vector search (dense), fused with RRF."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from ailab.vectordb import VectorStore

from .chunking import Chunk
from .embeddings import Embedder, embed_query, tokenize

# Common English function words. Without this, BM25 matches queries such as
# "can I do X with my account" on "can", "i", "with" and "my".
STOPWORDS = frozenset(
    """a about after all also am an and any are as at be been before being but by can could did do
    does doing for from had has have having he her here hers him his how i if in into is it its
    just me more most my no nor not now of off on once only or other our ours out over own same
    she should so some such than that the their them then there these they this those through to
    too under until up very was we were what when where which while who whom why will with would
    you your yours""".split()
)


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75, stopwords: frozenset[str] = STOPWORDS):
        self.k1, self.b = k1, b
        self.stopwords = stopwords
        self.ids: list[str] = []
        self.tfs: list[Counter[str]] = []
        self.lengths: list[int] = []
        self.df: Counter[str] = Counter()

    def add(self, ids: Sequence[str], texts: Sequence[str]) -> None:
        for id_, text in zip(ids, texts, strict=True):
            tokens = self._tokens(text)
            tf = Counter(tokens)
            self.ids.append(id_)
            self.tfs.append(tf)
            self.lengths.append(len(tokens))
            self.df.update(tf.keys())

    def remove(self, ids: Sequence[str]) -> int:
        """Drop documents and their document-frequency counts. Returns how many were removed."""
        drop = set(ids)
        if not drop:
            return 0
        keep = [i for i, id_ in enumerate(self.ids) if id_ not in drop]
        removed = len(self.ids) - len(keep)
        for i, id_ in enumerate(self.ids):
            if id_ in drop:
                self.df.subtract(self.tfs[i].keys())
        self.df = +self.df  # drop terms whose count fell to zero
        self.ids = [self.ids[i] for i in keep]
        self.tfs = [self.tfs[i] for i in keep]
        self.lengths = [self.lengths[i] for i in keep]
        return removed

    def _tokens(self, text: str) -> list[str]:
        return [t for t in tokenize(text) if t not in self.stopwords]

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        n = len(self.ids)
        if not n:
            return []
        avg = sum(self.lengths) / n
        terms = set(self._tokens(query))
        scored = []
        for id_, tf, length in zip(self.ids, self.tfs, self.lengths, strict=True):
            score = 0.0
            for t in terms:
                if t not in tf:
                    continue
                idf = math.log(1 + (n - self.df[t] + 0.5) / (self.df[t] + 0.5))
                f = tf[t]
                score += idf * f * (self.k1 + 1) / (f + self.k1 * (1 - self.b + self.b * length / avg))
            if score > 0:
                scored.append((id_, score))
        scored.sort(key=lambda x: -x[1])
        return scored[:k]


def reciprocal_rank_fusion(
    rankings: Sequence[Sequence[str]], k: int = 60, weights: Sequence[float] | None = None
) -> list[tuple[str, float]]:
    """Combine several ranked lists without needing comparable scores.

    ``weights`` scales each list's contribution, e.g. trust dense retrieval more."""
    weights = weights or [1.0] * len(rankings)
    fused: dict[str, float] = {}
    for ranking, w in zip(rankings, weights, strict=True):
        for rank, id_ in enumerate(ranking):
            fused[id_] = fused.get(id_, 0.0) + w / (k + rank + 1)
    return sorted(fused.items(), key=lambda x: -x[1])


class HybridRetriever:
    """Retrieves chunks by ``mode``: "hybrid" (dense + BM25 fused with RRF),
    "dense" (vectors only) or "sparse" (BM25 only)."""

    MODES = ("hybrid", "dense", "sparse")

    def __init__(
        self,
        embedder: Embedder,
        store: VectorStore | None = None,
        mode: str = "hybrid",
        dense_weight: float = 1.0,
    ):
        if mode not in self.MODES:
            raise ValueError(f"mode must be one of {self.MODES}")
        self.mode = mode
        self.dense_weight = dense_weight
        self.embedder = embedder
        self.store = store or VectorStore(embedder.dim)
        self.bm25 = BM25()
        self.chunks: dict[str, Chunk] = {}
        self._doc_chunks: dict[str, list[str]] = {}  # doc_id -> chunk ids, so deletes don't scan

    def add(self, chunks: Sequence[Chunk]) -> None:
        chunks = [c for c in chunks if c.id not in self.chunks]
        if not chunks:
            return
        vectors = self.embedder.embed([c.text for c in chunks])
        self.store.upsert([c.id for c in chunks], vectors, [c.metadata for c in chunks])
        self.bm25.add([c.id for c in chunks], [c.text for c in chunks])
        self.chunks.update({c.id: c for c in chunks})
        for c in chunks:
            self._doc_chunks.setdefault(c.metadata.get("doc_id", c.id), []).append(c.id)

    def delete_doc(self, doc_id: str) -> int:
        """Remove every chunk of ``doc_id`` from the vector store, BM25 and chunk map."""
        ids = self._doc_chunks.pop(doc_id, [])
        self.store.delete(ids)
        self.bm25.remove(ids)
        for cid in ids:
            del self.chunks[cid]
        return len(ids)

    def doc_ids(self) -> list[str]:
        return sorted(self._doc_chunks)

    def reindex_docs(self) -> None:
        """Rebuild the doc -> chunks map after ``chunks`` was replaced wholesale (on load)."""
        self._doc_chunks = {}
        for c in self.chunks.values():
            self._doc_chunks.setdefault(c.metadata.get("doc_id", c.id), []).append(c.id)

    def retrieve(self, query: str, k: int = 4, candidates: int = 20, where=None) -> list[Chunk]:
        return [c for c, _ in self.retrieve_scored(query, k, candidates, where)]

    def retrieve_scored(
        self, query: str, k: int = 4, candidates: int = 20, where=None
    ) -> list[tuple[Chunk, float]]:
        """Like ``retrieve`` but also returns each chunk's first-stage score
        (BM25 score, cosine similarity or fused RRF score, depending on the mode).
        Scores are only comparable within one query and one mode."""
        candidates = max(candidates, k)
        if self.mode == "sparse" and not where:
            return [(self.chunks[i], s) for i, s in self.bm25.search(query, k)]
        dense = [
            (r.id, r.score) for r in self.store.search(embed_query(self.embedder, query), candidates, where)
        ]
        if self.mode == "dense":
            return [(self.chunks[i], s) for i, s in dense[:k]]
        allowed = {i for i, _ in dense} if where else None
        sparse = [(i, s) for i, s in self.bm25.search(query, candidates) if allowed is None or i in allowed]
        if self.mode == "sparse":
            return [(self.chunks[i], s) for i, s in sparse[:k]]
        fused = reciprocal_rank_fusion(
            [[i for i, _ in dense], [i for i, _ in sparse]], weights=[self.dense_weight, 1.0]
        )
        return [(self.chunks[i], s) for i, s in fused[:k]]
