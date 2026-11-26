"""Hybrid retrieval: BM25 (lexical) + vector search (dense), fused with RRF."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Sequence

from ailab.vectordb import VectorStore

from .chunking import Chunk
from .embeddings import Embedder, tokenize


class BM25:
    def __init__(self, k1: float = 1.5, b: float = 0.75):
        self.k1, self.b = k1, b
        self.ids: list[str] = []
        self.tfs: list[Counter[str]] = []
        self.lengths: list[int] = []
        self.df: Counter[str] = Counter()

    def add(self, ids: Sequence[str], texts: Sequence[str]) -> None:
        for id_, text in zip(ids, texts, strict=True):
            tokens = tokenize(text)
            tf = Counter(tokens)
            self.ids.append(id_)
            self.tfs.append(tf)
            self.lengths.append(len(tokens))
            self.df.update(tf.keys())

    def search(self, query: str, k: int = 5) -> list[tuple[str, float]]:
        n = len(self.ids)
        if not n:
            return []
        avg = sum(self.lengths) / n
        terms = tokenize(query)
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


def reciprocal_rank_fusion(rankings: Sequence[Sequence[str]], k: int = 60) -> list[tuple[str, float]]:
    """Combine several ranked lists without needing comparable scores."""
    fused: dict[str, float] = {}
    for ranking in rankings:
        for rank, id_ in enumerate(ranking):
            fused[id_] = fused.get(id_, 0.0) + 1.0 / (k + rank + 1)
    return sorted(fused.items(), key=lambda x: -x[1])


class HybridRetriever:
    def __init__(self, embedder: Embedder, store: VectorStore | None = None):
        self.embedder = embedder
        self.store = store or VectorStore(embedder.dim)
        self.bm25 = BM25()
        self.chunks: dict[str, Chunk] = {}

    def add(self, chunks: Sequence[Chunk]) -> None:
        chunks = [c for c in chunks if c.id not in self.chunks]
        if not chunks:
            return
        vectors = self.embedder.embed([c.text for c in chunks])
        self.store.upsert([c.id for c in chunks], vectors, [c.metadata for c in chunks])
        self.bm25.add([c.id for c in chunks], [c.text for c in chunks])
        self.chunks.update({c.id: c for c in chunks})

    def retrieve(self, query: str, k: int = 4, candidates: int = 20, where=None) -> list[Chunk]:
        dense = [r.id for r in self.store.search(self.embedder.embed([query])[0], candidates, where)]
        allowed = set(dense) if where else None
        sparse = [i for i, _ in self.bm25.search(query, candidates) if allowed is None or i in allowed]
        fused = reciprocal_rank_fusion([dense, sparse])
        return [self.chunks[i] for i, _ in fused[:k]]
