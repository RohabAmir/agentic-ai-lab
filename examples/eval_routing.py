"""Should this query be reranked? Evaluate per-query routing between two pipelines.

    pip install -e ".[neural]"
    python examples/eval_routing.py [--dataset v2] [--k 3] [--candidates 10]

Routes: "dense" (MiniLM embeddings only) and "rerank" (MiniLM top-N -> ms-marco
cross-encoder). A ThresholdRouter reranks when a cheap query-time feature is above a
threshold. The threshold is chosen on half the queries and scored on the other half
(2-fold cross-validation), and compared with:

* always dense / always rerank - the two fixed pipelines
* oracle - picks the better route per query using the labels: an upper bound no real
  router can reach, which shows how much routing could possibly gain here
"""

import argparse
from pathlib import Path

from ailab.rag import (
    CrossEncoderReranker,
    HybridRetriever,
    SentenceTransformerEmbedder,
    chunk_text,
    dense_confidence,
    lexical_strength,
    load_eval_set,
    paired_bootstrap,
)
from ailab.rag.evaluation import reciprocal_rank, unique_docs

DATASETS = {"v1": Path(__file__).parent / "data" / "eval", "v2": Path(__file__).parent / "data" / "eval_v2"}

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", choices=sorted(DATASETS), default="v2")
parser.add_argument("--k", type=int, default=3)
parser.add_argument("--candidates", type=int, default=10)
args = parser.parse_args()
DATA = DATASETS[args.dataset]

examples = load_eval_set(DATA / "queries.jsonl")
chunks = [
    c
    for f in sorted((DATA / "corpus").glob("*.md"))
    for c in chunk_text(f.read_text(), size=400, overlap=60, doc_id=f.stem)
]
dense = HybridRetriever(SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2"), mode="dense")
dense.add(chunks)
reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L6-v2")
features = {"lexical_strength": lexical_strength(dense.bm25), "dense_confidence": dense_confidence(dense)}


def mrr_at_k(ranked_chunks, relevant):
    return reciprocal_rank(unique_docs(ranked_chunks)[: args.k], relevant)


# Score both routes once per query; routing then just picks one of the two numbers.
rows = []
for ex in examples:
    cands = dense.retrieve(ex.query, k=args.candidates, candidates=20)
    reranked = reranker.rerank(ex.query, cands, len(cands))
    rows.append(
        {
            "tag": ex.tag,
            "dense": mrr_at_k(cands, ex.relevant),
            "rerank": mrr_at_k(reranked, ex.relevant),
            **{name: f(ex.query) for name, f in features.items()},
        }
    )


def routed(subset, feature, threshold):
    return [r["rerank"] if r[feature] >= threshold else r["dense"] for r in subset]


def mean(values):
    return sum(values) / len(values) if values else 0.0


def best_threshold(subset, feature):
    # Candidate thresholds: every observed value, plus "never rerank". Ties go to the
    # higher threshold, i.e. fewer (expensive) reranker calls.
    options = sorted({r[feature] for r in subset}) + [float("inf")]
    return max(options, key=lambda t: (mean(routed(subset, feature, t)), t))


folds = [rows[0::2], rows[1::2]]
always_dense = [r["dense"] for r in rows]
always_rerank = [r["rerank"] for r in rows]
oracle = [max(r["dense"], r["rerank"]) for r in rows]
changed = sum(r["dense"] != r["rerank"] for r in rows)

print(f"dataset {args.dataset}: {len(rows)} queries, k={args.k}, candidates={args.candidates}\n")
print(f"reranking changes MRR on {changed} of {len(rows)} queries")
print(f"  always dense   MRR {mean(always_dense):.3f}")
print(f"  always rerank  MRR {mean(always_rerank):.3f}")
print(f"  oracle router  MRR {mean(oracle):.3f}   (upper bound, uses the labels)\n")

for feature in features:
    held_out, pooled_dense, pooled_rerank, reranked_flags = [], [], [], []
    thresholds = []
    for i, tune in enumerate(folds):
        test = folds[1 - i]
        t = best_threshold(tune, feature)
        thresholds.append(t)
        held_out += routed(test, feature, t)
        pooled_dense += [r["dense"] for r in test]
        pooled_rerank += [r["rerank"] for r in test]
        reranked_flags += [(r["tag"], r[feature] >= t) for r in test]
    share = mean([float(f) for _, f in reranked_flags])
    print(f"ThresholdRouter on {feature}: thresholds picked per fold = {[round(t, 3) for t in thresholds]}")
    print(f"  held-out MRR {mean(held_out):.3f}, reranker used on {share:.0%} of queries")
    by_tag = {}
    for tag, flag in reranked_flags:
        by_tag.setdefault(tag, []).append(float(flag))
    print("  share reranked by tag: " + ", ".join(f"{t} {mean(v):.0%}" for t, v in sorted(by_tag.items())))
    for name, other in (("always dense", pooled_dense), ("always rerank", pooled_rerank)):
        diff, p = paired_bootstrap(held_out, other)
        print(f"  vs {name}: diff {diff:+.3f}, P(router is better) = {p:.2f}")
    print()
