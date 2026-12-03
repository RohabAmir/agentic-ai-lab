"""A small vector database built from scratch on NumPy.

Features: cosine / dot / euclidean metrics, metadata filtering (equality,
``$in``, ``$gt``/``$lt``), upserts, deletes and on-disk persistence. Exact
(brute-force) search; see ``ivf.py`` for an approximate index.
"""

from __future__ import annotations

import json
from collections.abc import Iterable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np

Metadata = dict[str, Any]
Filter = dict[str, Any]


@dataclass
class SearchResult:
    id: str
    score: float
    metadata: Metadata = field(default_factory=dict)


def _matches(metadata: Metadata, where: Filter | None) -> bool:
    if not where:
        return True
    for key, cond in where.items():
        value = metadata.get(key)
        if isinstance(cond, dict):
            for op, target in cond.items():
                if op == "$in" and value not in target:
                    return False
                if op == "$nin" and value in target:
                    return False
                if op == "$gt" and not (value is not None and value > target):
                    return False
                if op == "$gte" and not (value is not None and value >= target):
                    return False
                if op == "$lt" and not (value is not None and value < target):
                    return False
                if op == "$lte" and not (value is not None and value <= target):
                    return False
                if op == "$ne" and value == target:
                    return False
        elif value != cond:
            return False
    return True


class VectorStore:
    METRICS = ("cosine", "dot", "euclidean")

    def __init__(self, dim: int, metric: str = "cosine"):
        if metric not in self.METRICS:
            raise ValueError(f"metric must be one of {self.METRICS}")
        self.dim = dim
        self.metric = metric
        # Rows live in a buffer with spare capacity that doubles when full, so adding a
        # vector is amortised O(1) instead of copying the whole matrix (np.vstack) each time.
        self._buf = np.zeros((0, dim), dtype=np.float32)
        self._ids: list[str] = []
        self._meta: list[Metadata] = []
        self._pos: dict[str, int] = {}

    def __len__(self) -> int:
        return len(self._ids)

    @property
    def _vectors(self) -> np.ndarray:
        """The filled rows of the buffer (a view, no copy)."""
        return self._buf[: len(self._ids)]

    @_vectors.setter
    def _vectors(self, value: np.ndarray) -> None:
        self._buf = np.asarray(value, dtype=np.float32)

    def _reserve(self, rows: int) -> None:
        if rows > len(self._buf):
            grown = np.zeros((max(rows, 2 * len(self._buf), 16), self.dim), dtype=np.float32)
            grown[: len(self._ids)] = self._vectors
            self._buf = grown

    @property
    def ids(self) -> list[str]:
        return list(self._ids)

    def __contains__(self, item: str) -> bool:
        return item in self._pos

    def _prepare(self, vectors: np.ndarray) -> np.ndarray:
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors[None, :]
        if vectors.shape[1] != self.dim:
            raise ValueError(f"expected dim {self.dim}, got {vectors.shape[1]}")
        if self.metric == "cosine":
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            vectors = vectors / np.where(norms == 0, 1, norms)
        return vectors

    def upsert(
        self,
        ids: Iterable[str],
        vectors: np.ndarray,
        metadata: Iterable[Metadata] | None = None,
    ) -> None:
        ids = list(ids)
        vectors = self._prepare(vectors)
        metas = list(metadata) if metadata is not None else [{} for _ in ids]
        if not (len(ids) == len(vectors) == len(metas)):
            raise ValueError("ids, vectors and metadata must have the same length")
        new_rows, new_ids, new_meta = [], [], []
        for id_, vec, meta in zip(ids, vectors, metas, strict=True):
            if id_ in self._pos:
                i = self._pos[id_]
                self._vectors[i] = vec
                self._meta[i] = dict(meta)
            else:
                self._pos[id_] = len(self._ids) + len(new_ids)
                new_rows.append(vec)
                new_ids.append(id_)
                new_meta.append(dict(meta))
        if new_rows:
            n = len(self._ids)
            self._reserve(n + len(new_rows))
            self._buf[n : n + len(new_rows)] = np.stack(new_rows)
            self._ids += new_ids
            self._meta += new_meta

    def delete(self, ids: Iterable[str]) -> int:
        drop = {self._pos[i] for i in ids if i in self._pos}
        if not drop:
            return 0
        keep = [i for i in range(len(self._ids)) if i not in drop]
        self._vectors = self._vectors[keep]
        self._ids = [self._ids[i] for i in keep]
        self._meta = [self._meta[i] for i in keep]
        self._pos = {id_: i for i, id_ in enumerate(self._ids)}
        return len(drop)

    def get(self, id_: str) -> tuple[np.ndarray, Metadata]:
        i = self._pos[id_]
        return self._vectors[i].copy(), dict(self._meta[i])

    def scores(self, query: np.ndarray, rows: np.ndarray | None = None) -> np.ndarray:
        q = self._prepare(query)[0]
        mat = self._vectors if rows is None else self._vectors[rows]
        if self.metric == "euclidean":
            return -np.linalg.norm(mat - q, axis=1)
        return mat @ q

    def search(self, query: np.ndarray, k: int = 5, where: Filter | None = None) -> list[SearchResult]:
        if not self._ids:
            return []
        rows = np.array([i for i, m in enumerate(self._meta) if _matches(m, where)], dtype=int)
        if rows.size == 0:
            return []
        scores = self.scores(query, rows)
        k = min(k, rows.size)
        top = np.argpartition(-scores, k - 1)[:k]
        top = top[np.argsort(-scores[top])]
        return [SearchResult(self._ids[rows[t]], float(scores[t]), dict(self._meta[rows[t]])) for t in top]

    def save(self, path: str | Path) -> None:
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        np.save(path / "vectors.npy", self._vectors)
        manifest = {"dim": self.dim, "metric": self.metric, "ids": self._ids, "meta": self._meta}
        (path / "manifest.json").write_text(json.dumps(manifest))

    @classmethod
    def load(cls, path: str | Path) -> VectorStore:
        path = Path(path)
        manifest = json.loads((path / "manifest.json").read_text())
        store = cls(manifest["dim"], manifest["metric"])
        store._vectors = np.load(path / "vectors.npy")
        store._ids = manifest["ids"]
        store._meta = manifest["meta"]
        store._pos = {id_: i for i, id_ in enumerate(store._ids)}
        return store
