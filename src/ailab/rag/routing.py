"""Query routing: send each query down the retrieval pipeline most likely to suit it.

The eval showed the cross-encoder helps hard negatives (queries sharing vocabulary with a
decoy) but hurts paraphrases. A router decides per query, using only what is known at
query time, never the eval labels:

* ``ThresholdRouter`` - picks a route by comparing one cheap feature to a threshold.
  Features provided: ``lexical_strength`` (how strongly the query's words match the
  corpus, via BM25) and ``dense_confidence`` (the top embedding similarity).
* ``LLMRouter`` - asks an LLM to choose a route from short descriptions (structured output).

``RoutedRetriever`` runs the chosen route and counts decisions, so you can see how much
expensive reranking the router actually saves.
"""

from __future__ import annotations

from collections import Counter
from collections.abc import Callable, Mapping
from typing import Protocol

from pydantic import BaseModel, Field

from ailab.llm import LLM

from .chunking import Chunk
from .embeddings import embed_query
from .retriever import BM25, HybridRetriever

Feature = Callable[[str], float]


class Router(Protocol):
    def route(self, query: str) -> str: ...


class Retriever(Protocol):
    def retrieve(self, query: str, k: int = 4, candidates: int = 20, where=None) -> list[Chunk]: ...


def lexical_strength(bm25: BM25) -> Feature:
    """Top BM25 score divided by the number of distinct query terms (stopwords removed).

    High: the query uses the corpus's own words (keyword or hard-negative queries).
    Low: the query is phrased differently from any document (paraphrases)."""

    def feature(query: str) -> float:
        terms = set(bm25._tokens(query))
        hits = bm25.search(query, 1)
        return hits[0][1] / len(terms) if hits and terms else 0.0

    return feature


def dense_confidence(retriever: HybridRetriever) -> Feature:
    """Cosine similarity of the best-matching chunk."""

    def feature(query: str) -> float:
        hits = retriever.store.search(embed_query(retriever.embedder, query), 1)
        return hits[0].score if hits else 0.0

    return feature


class ThresholdRouter:
    """``above`` when ``feature(query) >= threshold``, else ``below``."""

    def __init__(self, feature: Feature, threshold: float, above: str, below: str):
        self.feature = feature
        self.threshold = threshold
        self.above = above
        self.below = below

    def route(self, query: str) -> str:
        return self.above if self.feature(query) >= self.threshold else self.below


class RouteChoice(BaseModel):
    route: str = Field(description="Exactly one of the route names offered.")
    reason: str = Field(description="One short sentence.")


LLM_ROUTER_PROMPT = """Choose the retrieval route best suited to the user's search query.
Reply with one of the route names exactly as written.

Routes:
{routes}"""


class LLMRouter:
    """Lets an LLM pick a route from plain-language descriptions.

    Unknown answers fall back to ``default`` rather than failing the search."""

    def __init__(self, llm: LLM, routes: Mapping[str, str], default: str):
        if default not in routes:
            raise ValueError("default must be one of the routes")
        self.llm = llm
        self.routes = dict(routes)
        self.default = default
        self.system = LLM_ROUTER_PROMPT.format(
            routes="\n".join(f"- {name}: {desc}" for name, desc in self.routes.items())
        )

    def route(self, query: str) -> str:
        choice = self.llm.parse([{"role": "user", "content": query}], RouteChoice, system=self.system)
        return choice.route if choice.route in self.routes else self.default


class RoutedRetriever:
    def __init__(self, routes: Mapping[str, Retriever], router: Router):
        if not routes:
            raise ValueError("need at least one route")
        self.routes = dict(routes)
        self.router = router
        self.decisions: Counter[str] = Counter()

    def retrieve(self, query: str, k: int = 4, candidates: int = 20, where=None) -> list[Chunk]:
        name = self.router.route(query)
        if name not in self.routes:
            raise KeyError(f"router chose unknown route '{name}'")
        self.decisions[name] += 1
        return self.routes[name].retrieve(query, k=k, candidates=candidates, where=where)
