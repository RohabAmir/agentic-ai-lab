"""Sweep the reranker/first-stage blend weight and check it on held-out queries.

    pip install -e ".[neural]"
    python examples/eval_blending.py [--dataset v2] [--k 3] [--candidates 10]

final score = alpha * reranker + (1 - alpha) * first stage   (both normalised per query)

alpha = 0 is the first stage alone, alpha = 1 is the reranker alone. Picking alpha on the
same queries you report on overfits, so the script also does 2-fold cross-validation:
choose alpha (and the normalisation method) on half the queries, score the other half.
"""

import argparse
from pathlib import Path

from ailab.rag import (
    CrossEncoderReranker,
    HybridRetriever,
    SentenceTransformerEmbedder,
    blend_scores,
    chunk_text,
    evaluate_retrieval,
    load_eval_set,
    paired_bootstrap,
)

DATASETS = {"v1": Path(__file__).parent / "data" / "eval", "v2": Path(__file__).parent / "data" / "eval_v2"}
ALPHAS = [round(a * 0.1, 1) for a in range(11)]
METHODS = ("minmax", "rank")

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
embedder = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
reranker = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L6-v2")


def per_query(cache, alpha, method, subset):
    def retrieve(query):
        cands, first, second = cache[query]
        final = blend_scores(first, second, alpha, method)
        return [cands[i] for i in sorted(range(len(cands)), key=lambda i: (-final[i], i))]

    return evaluate_retrieval(retrieve, subset, k=args.k).values("mrr")


def mrr(cache, alpha, method, subset):
    values = per_query(cache, alpha, method, subset)
    return sum(values) / len(values)


# Alternate queries between folds so every tag is split roughly evenly.
folds = [examples[0::2], examples[1::2]]
print(
    f"dataset {args.dataset}: {len(examples)} queries, k={args.k}, "
    f"candidates={args.candidates}, reranker={reranker.model_name}\n"
)

for mode in ("dense", "hybrid"):
    retriever = HybridRetriever(embedder, mode=mode)
    retriever.add(chunks)
    cache = {}
    for ex in examples:
        pairs = retriever.retrieve_scored(ex.query, k=args.candidates, candidates=20)
        cands = [c for c, _ in pairs]
        cache[ex.query] = (cands, [s for _, s in pairs], reranker.scores(ex.query, cands))

    print(f"MiniLM {mode} -> cross-encoder: MRR on all {len(examples)} queries")
    print(f"{'alpha':>7}" + "".join(f"{a:>6.1f}" for a in ALPHAS))
    for method in METHODS:
        print(f"{method:>7}" + "".join(f"{mrr(cache, a, method, examples):>6.2f}" for a in ALPHAS))

    held_out = []
    for i, tune in enumerate(folds):
        test = folds[1 - i]
        best = max(((a, m) for m in METHODS for a in ALPHAS), key=lambda am: (mrr(cache, *am, tune), -am[0]))
        held_out.append(
            (best, mrr(cache, *best, test), mrr(cache, 0.0, "minmax", test), mrr(cache, 1.0, "minmax", test))
        )
    print("  2-fold CV (tune on one half, score the other):")
    for (alpha, method), blended, first_only, rerank_only in held_out:
        print(
            f"    picked alpha={alpha} ({method}): held-out MRR {blended:.2f}"
            f"  vs first stage {first_only:.2f}, reranker only {rerank_only:.2f}"
        )
    avg = sum(h[1] for h in held_out) / 2
    print(f"  mean held-out MRR with blending: {avg:.2f}")

    # Pool each query's held-out score (from the fold where it was test data) and compare
    # the tuned blend against both endpoints on exactly the same queries.
    pooled = {"blend": [], "first stage": [], "reranker only": []}
    for i in range(len(folds)):
        (alpha, method), *_ = held_out[i]
        test = folds[1 - i]
        pooled["blend"] += per_query(cache, alpha, method, test)
        pooled["first stage"] += per_query(cache, 0.0, "minmax", test)
        pooled["reranker only"] += per_query(cache, 1.0, "minmax", test)
    for other in ("first stage", "reranker only"):
        diff, p_better = paired_bootstrap(pooled["blend"], pooled[other])
        print(f"  held-out blend vs {other}: diff {diff:+.3f}, P(blend is better) = {p_better:.2f}")
    print()
