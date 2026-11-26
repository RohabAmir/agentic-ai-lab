"""Inverted-file (IVF) approximate nearest-neighbour index.

The same idea FAISS's ``IndexIVFFlat`` uses: cluster the vectors with k-means,
then at query time only scan the ``n_probe`` clusters closest to the query.
Trades a little recall for scanning far fewer vectors.
"""

from __future__ import annotations

import numpy as np


def _normalize(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=-1, keepdims=True)
    return x / np.where(norms == 0, 1, norms)


def kmeans(x: np.ndarray, k: int, iters: int = 20, seed: int = 0) -> np.ndarray:
    """Spherical k-means (cosine). Returns ``k`` unit-norm centroids."""
    rng = np.random.default_rng(seed)
    x = _normalize(x)
    centroids = x[rng.choice(len(x), size=k, replace=False)].copy()
    for _ in range(iters):
        assign = np.argmax(x @ centroids.T, axis=1)
        for c in range(k):
            members = x[assign == c]
            # Re-seed empty clusters with a random point.
            centroids[c] = members.mean(axis=0) if len(members) else x[rng.integers(len(x))]
        centroids = _normalize(centroids)
    return centroids


class IVFIndex:
    def __init__(self, n_lists: int = 16, n_probe: int = 4, seed: int = 0):
        self.n_lists = n_lists
        self.n_probe = n_probe
        self.seed = seed
        self.centroids: np.ndarray | None = None
        self.lists: list[np.ndarray] = []
        self._vectors: np.ndarray | None = None
        self._ids: list[str] = []

    def build(self, ids: list[str], vectors: np.ndarray) -> IVFIndex:
        vectors = _normalize(np.asarray(vectors, dtype=np.float32))
        n_lists = min(self.n_lists, len(vectors))
        self.centroids = kmeans(vectors, n_lists, seed=self.seed)
        assign = np.argmax(vectors @ self.centroids.T, axis=1)
        self.lists = [np.where(assign == c)[0] for c in range(n_lists)]
        self._vectors = vectors
        self._ids = list(ids)
        return self

    def search(self, query: np.ndarray, k: int = 5) -> list[tuple[str, float]]:
        if self.centroids is None or self._vectors is None:
            raise RuntimeError("call build() first")
        q = _normalize(np.asarray(query, dtype=np.float32))
        probe = np.argsort(-(self.centroids @ q))[: self.n_probe]
        candidates = np.concatenate([self.lists[c] for c in probe])
        if candidates.size == 0:
            return []
        scores = self._vectors[candidates] @ q
        order = np.argsort(-scores)[:k]
        return [(self._ids[candidates[i]], float(scores[i])) for i in order]

    def scanned_fraction(self) -> float:
        """Average fraction of the corpus scanned per query (rough cost model)."""
        sizes = sorted((len(lst) for lst in self.lists), reverse=True)
        return sum(sizes[: self.n_probe]) / max(1, len(self._ids))
