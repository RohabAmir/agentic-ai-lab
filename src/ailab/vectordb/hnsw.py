"""Hierarchical Navigable Small World (HNSW) graph index.

A from-scratch implementation of Malkov & Yashunin (2016), the algorithm behind
most production vector databases (pgvector, Qdrant, Weaviate, FAISS IndexHNSW).

How it works:

* Every vector gets a random top layer ``l ~ floor(-ln(U) * mL)``, so each layer
  holds exponentially fewer nodes - like a skip list.
* Each layer is a proximity graph where nodes link to up to ``M`` neighbours
  (``2 * M`` on layer 0, which holds every node).
* Search starts at the single entry point on the top layer, greedily walks to
  the closest node, drops a layer, and repeats. Layer 0 is searched with a beam
  of width ``ef``; a larger ``ef`` means higher recall and slower queries.
* Inserts run the same search to find candidate neighbours, then keep a diverse
  subset of them with the neighbour-selection heuristic (Algorithm 4 of the
  paper), which keeps the graph navigable on clustered data.

Distances are cosine distances (1 - cosine similarity) on unit vectors.
"""

from __future__ import annotations

import heapq
import math
from collections.abc import Iterable

import numpy as np


class HNSWIndex:
    def __init__(
        self,
        dim: int,
        M: int = 16,
        ef_construction: int = 200,
        ef_search: int = 50,
        seed: int = 0,
    ):
        if M < 2:
            raise ValueError("M must be at least 2")
        self.dim = dim
        self.M = M
        self.M0 = 2 * M
        self.ef_construction = max(ef_construction, M)
        self.ef_search = ef_search
        self.mL = 1 / math.log(M)
        self._rng = np.random.default_rng(seed)

        self._vectors = np.zeros((0, dim), dtype=np.float32)
        self._ids: list[str] = []
        self._pos: dict[str, int] = {}
        self._levels: list[int] = []
        # _graph[layer][node] -> list of neighbour node indices
        self._graph: list[dict[int, list[int]]] = []
        self._entry: int | None = None
        self.distance_evals = 0  # instrumentation for benchmarks

    # ------------------------------------------------------------------ helpers
    def __len__(self) -> int:
        return len(self._ids)

    def __contains__(self, id_: str) -> bool:
        return id_ in self._pos

    @property
    def max_level(self) -> int:
        return len(self._graph) - 1

    @staticmethod
    def _normalize(x: np.ndarray) -> np.ndarray:
        norm = np.linalg.norm(x, axis=-1, keepdims=True)
        return x / np.where(norm == 0, 1, norm)

    def _dist(self, q: np.ndarray, nodes: list[int] | int) -> np.ndarray | float:
        if isinstance(nodes, int):
            self.distance_evals += 1
            return float(1.0 - self._vectors[nodes] @ q)
        self.distance_evals += len(nodes)
        return 1.0 - self._vectors[nodes] @ q

    def _random_level(self) -> int:
        return int(-math.log(1.0 - self._rng.random()) * self.mL)

    # ------------------------------------------------------------------ search
    def _search_layer(
        self, q: np.ndarray, entries: list[int], ef: int, layer: int
    ) -> list[tuple[float, int]]:
        """Beam search on one layer. Returns up to ``ef`` (distance, node), nearest first."""
        graph = self._graph[layer]
        visited = set(entries)
        dists = self._dist(q, entries)
        candidates = [(float(d), e) for d, e in zip(dists, entries, strict=True)]  # min-heap
        heapq.heapify(candidates)
        results = [(-d, e) for d, e in candidates]  # max-heap of the best ef so far
        heapq.heapify(results)
        while len(results) > ef:
            heapq.heappop(results)

        while candidates:
            d, node = heapq.heappop(candidates)
            if d > -results[0][0] and len(results) >= ef:
                break  # every remaining candidate is worse than our worst result
            fresh = [n for n in graph.get(node, ()) if n not in visited]
            if not fresh:
                continue
            visited.update(fresh)
            for nd, n in zip(self._dist(q, fresh), fresh, strict=True):
                nd = float(nd)
                if len(results) < ef or nd < -results[0][0]:
                    heapq.heappush(candidates, (nd, n))
                    heapq.heappush(results, (-nd, n))
                    if len(results) > ef:
                        heapq.heappop(results)
        return sorted((-d, n) for d, n in results)

    def _select_neighbors(self, candidates: list[tuple[float, int]], m: int) -> list[int]:
        """Heuristic selection: keep a candidate only if it is closer to the new
        node than to every neighbour already kept. Spreads links in different
        directions instead of all into one dense cluster."""
        selected: list[int] = []
        discarded: list[int] = []
        for d, c in candidates:  # nearest first
            if len(selected) >= m:
                break
            if selected:
                to_selected = 1.0 - self._vectors[selected] @ self._vectors[c]
                self.distance_evals += len(selected)
                if np.any(to_selected < d):
                    discarded.append(c)
                    continue
            selected.append(c)
        # Fill remaining slots with the nearest discarded ones (keepPrunedConnections).
        for c in discarded:
            if len(selected) >= m:
                break
            selected.append(c)
        return selected

    def _shrink(self, node: int, layer: int) -> None:
        links = self._graph[layer][node]
        cap = self.M0 if layer == 0 else self.M
        if len(links) <= cap:
            return
        v = self._vectors[node]
        dists = self._dist(v, links)
        ranked = sorted(zip(dists.tolist(), links, strict=True))
        self._graph[layer][node] = self._select_neighbors(ranked, cap)

    # ------------------------------------------------------------------ public API
    def add(self, ids: Iterable[str], vectors: np.ndarray) -> HNSWIndex:
        ids = list(ids)
        vectors = np.asarray(vectors, dtype=np.float32)
        if vectors.ndim == 1:
            vectors = vectors[None, :]
        if vectors.shape != (len(ids), self.dim):
            raise ValueError(f"expected {len(ids)} vectors of dim {self.dim}, got {vectors.shape}")
        if len(set(ids)) != len(ids) or any(i in self._pos for i in ids):
            raise ValueError("ids must be unique and not already in the index")
        vectors = self._normalize(vectors)
        start = len(self._ids)
        self._vectors = np.vstack([self._vectors, vectors])
        for offset, id_ in enumerate(ids):
            self._insert(start + offset, id_)
        return self

    def _insert(self, node: int, id_: str) -> None:
        self._ids.append(id_)
        self._pos[id_] = node
        level = self._random_level()
        self._levels.append(level)
        while len(self._graph) <= level:
            self._graph.append({})
        for layer in range(level + 1):
            self._graph[layer][node] = []

        if self._entry is None:
            self._entry = node
            return

        q = self._vectors[node]
        entry = self._entry
        top = self._levels[entry]
        # Phase 1: greedy descent through layers above the new node's level.
        for layer in range(top, level, -1):
            entry = self._search_layer(q, [entry], 1, layer)[0][1]
        # Phase 2: connect on every layer from min(level, top) down to 0.
        entries = [entry]
        for layer in range(min(level, top), -1, -1):
            found = self._search_layer(q, entries, self.ef_construction, layer)
            cap = self.M0 if layer == 0 else self.M
            neighbours = self._select_neighbors(found, self.M)
            self._graph[layer][node] = neighbours
            for n in neighbours:
                self._graph[layer][n].append(node)
                if len(self._graph[layer][n]) > cap:
                    self._shrink(n, layer)
            entries = [n for _, n in found]
        if level > top:
            self._entry = node

    def search(self, query: np.ndarray, k: int = 5, ef: int | None = None) -> list[tuple[str, float]]:
        """Return up to ``k`` (id, cosine similarity) pairs, most similar first."""
        if self._entry is None:
            return []
        q = self._normalize(np.asarray(query, dtype=np.float32))
        entry = self._entry
        for layer in range(self._levels[entry], 0, -1):
            entry = self._search_layer(q, [entry], 1, layer)[0][1]
        found = self._search_layer(q, [entry], max(ef or self.ef_search, k), 0)
        return [(self._ids[n], 1.0 - d) for d, n in found[:k]]

    def stats(self) -> dict[str, float]:
        degrees = [len(v) for v in self._graph[0].values()] if self._graph else [0]
        return {
            "nodes": len(self),
            "layers": len(self._graph),
            "avg_degree_l0": float(np.mean(degrees)),
            "max_degree_l0": int(max(degrees)),
        }
