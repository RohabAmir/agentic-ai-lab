"""Retrieval evaluation: does the retriever put the right documents near the top?

Each example is a query plus the set of document ids that answer it. A ranked
list of chunks is collapsed to a ranked list of unique documents, then scored:

* hit@k     - 1 if any relevant doc is in the top k
* recall@k  - share of the relevant docs found in the top k
* MRR       - 1 / rank of the first relevant doc (0 if none in the ranking)
* nDCG@k    - rank-aware score with binary relevance, 1.0 = ideal ordering
* decoy@1   - for examples that list decoy documents (near-misses that share vocabulary
              but answer a different question): share where a decoy ranked first

``bootstrap_ci`` and ``paired_bootstrap`` say how much of a difference is noise.

Measuring retrieval separately from generation tells you which half of a RAG
system to fix: a model can't cite a passage the retriever never returned.
"""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass, field
from pathlib import Path

from .chunking import Chunk


@dataclass(frozen=True)
class EvalExample:
    query: str
    relevant: frozenset[str]
    tag: str = "all"
    decoys: frozenset[str] = frozenset()


def hit_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    return float(bool(set(ranked[:k]) & set(relevant)))


def recall_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    relevant = set(relevant)
    return len(set(ranked[:k]) & relevant) / len(relevant) if relevant else 0.0


def reciprocal_rank(ranked: Sequence[str], relevant: Iterable[str]) -> float:
    relevant = set(relevant)
    for i, doc in enumerate(ranked, 1):
        if doc in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: Iterable[str], k: int) -> float:
    relevant = set(relevant)
    dcg = sum(1.0 / math.log2(i + 1) for i, doc in enumerate(ranked[:k], 1) if doc in relevant)
    ideal = sum(1.0 / math.log2(i + 1) for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else 0.0


def unique_docs(chunks: Sequence[Chunk]) -> list[str]:
    """Collapse ranked chunks into ranked doc ids, keeping each doc's best rank."""
    seen: dict[str, None] = {}
    for c in chunks:
        seen.setdefault(c.metadata.get("doc_id", c.id), None)
    return list(seen)


@dataclass
class EvalReport:
    k: int
    per_query: list[dict] = field(default_factory=list)

    def _mean(self, metric: str, tag: str | None = None) -> float:
        rows = [r for r in self.per_query if tag is None or r["tag"] == tag]
        return sum(r[metric] for r in rows) / len(rows) if rows else 0.0

    def summary(self, tag: str | None = None) -> dict[str, float]:
        out = {m: self._mean(m, tag) for m in ("hit", "recall", "mrr", "ndcg")}
        with_decoys = [r for r in self.per_query if r["decoy_top1"] is not None and tag in (None, r["tag"])]
        if with_decoys:
            out["decoy@1"] = sum(r["decoy_top1"] for r in with_decoys) / len(with_decoys)
        return out

    def values(self, metric: str, tag: str | None = None) -> list[float]:
        return [r[metric] for r in self.per_query if tag is None or r["tag"] == tag]

    @property
    def tags(self) -> list[str]:
        return sorted({r["tag"] for r in self.per_query})

    def failures(self) -> list[dict]:
        """Queries where no relevant doc made the top k - the ones to read first."""
        return [r for r in self.per_query if r["hit"] == 0]


def evaluate_retrieval(
    retrieve: Callable[[str], Sequence[Chunk]],
    examples: Sequence[EvalExample],
    k: int = 5,
) -> EvalReport:
    report = EvalReport(k=k)
    for ex in examples:
        ranked = unique_docs(retrieve(ex.query))
        report.per_query.append(
            {
                "query": ex.query,
                "tag": ex.tag,
                "relevant": sorted(ex.relevant),
                "ranked": ranked[:k],
                "hit": hit_at_k(ranked, ex.relevant, k),
                "recall": recall_at_k(ranked, ex.relevant, k),
                "mrr": reciprocal_rank(ranked, ex.relevant),
                "ndcg": ndcg_at_k(ranked, ex.relevant, k),
                "decoy_top1": (float(bool(ranked) and ranked[0] in ex.decoys) if ex.decoys else None),
            }
        )
    return report


def load_eval_set(path: str | Path) -> list[EvalExample]:
    """Load JSONL lines like {"query": ..., "relevant": ["doc_id", ...], "tag": ...}."""
    examples = []
    for line in Path(path).read_text().splitlines():
        if line.strip():
            row = json.loads(line)
            examples.append(
                EvalExample(
                    row["query"],
                    frozenset(row["relevant"]),
                    row.get("tag", "all"),
                    frozenset(row.get("decoys", ())),
                )
            )
    return examples


def tag_counts(examples: Sequence[EvalExample]) -> dict[str, int]:
    counts: dict[str, int] = defaultdict(int)
    for ex in examples:
        counts[ex.tag] += 1
    return dict(counts)


def bootstrap_ci(
    values: Sequence[float], n: int = 2000, level: float = 0.95, seed: int = 0
) -> tuple[float, float, float]:
    """Mean with a percentile bootstrap confidence interval: (mean, low, high).

    Resamples queries with replacement, so it answers "how much would this number move
    with a different sample of queries like these?"."""
    if not values:
        return 0.0, 0.0, 0.0
    rng = random.Random(seed)
    means = sorted(sum(rng.choices(values, k=len(values))) / len(values) for _ in range(n))
    lo = means[int((1 - level) / 2 * n)]
    hi = means[min(n - 1, int((1 + level) / 2 * n))]
    return sum(values) / len(values), lo, hi


def paired_bootstrap(
    a: Sequence[float], b: Sequence[float], n: int = 2000, seed: int = 0
) -> tuple[float, float]:
    """Compare two systems scored on the *same* queries.

    Returns (mean difference a - b, share of resamples where a beats b). Pairing by
    query removes query difficulty from the comparison, so it is far more sensitive
    than comparing two separate confidence intervals."""
    if len(a) != len(b):
        raise ValueError("score lists must be paired by query")
    if not a:
        return 0.0, 0.5
    diffs = [x - y for x, y in zip(a, b, strict=True)]
    rng = random.Random(seed)
    wins = 0.0
    for _ in range(n):
        mean = sum(rng.choices(diffs, k=len(diffs))) / len(diffs)
        wins += 1.0 if mean > 0 else 0.5 if mean == 0 else 0.0
    return sum(diffs) / len(diffs), wins / n
