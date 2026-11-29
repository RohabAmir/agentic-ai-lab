"""Compare retrievers and rerankers on a labelled eval set: hit@k, recall@k, MRR, nDCG@k.

    pip install -e ".[neural]"      # optional, for the neural and reranker rows
    python examples/eval_retrieval.py [--dataset v2] [--k 3] [--candidates 10] [--show-failures]

Datasets: v1 = 40 queries / 15 docs; v2 (default) = 120 queries / 41 docs. Queries are tagged
"keyword" (share words with the answer), "paraphrase" (same meaning, different words),
"multi-doc" (the answer spans 2+ docs) and "hard-negative" (a decoy doc shares vocabulary but
answers a different question). MRR comes with a 95% bootstrap confidence interval, and
"decoy@1" is how often a decoy ranked first.
Reranker rows ("A -> B") take the top ``--candidates`` chunks from retriever A
and reorder them with reranker B. An LLM-reranker row is added when
ANTHROPIC_API_KEY is set.
"""

import argparse
import importlib.util
import os
import time
from pathlib import Path

from ailab.rag import (
    HashingEmbedder,
    HybridRetriever,
    RerankingRetriever,
    bootstrap_ci,
    chunk_text,
    evaluate_retrieval,
    load_eval_set,
    paired_bootstrap,
)
from ailab.rag.embeddings import SentenceTransformerEmbedder

DATASETS = {"v1": Path(__file__).parent / "data" / "eval", "v2": Path(__file__).parent / "data" / "eval_v2"}

parser = argparse.ArgumentParser()
parser.add_argument("--dataset", choices=sorted(DATASETS), default="v2")
parser.add_argument("--k", type=int, default=3)
parser.add_argument("--candidates", type=int, default=10, help="first-stage results passed to rerankers")
parser.add_argument("--show-failures", action="store_true")
args = parser.parse_args()
DATA = DATASETS[args.dataset]

examples = load_eval_set(DATA / "queries.jsonl")
chunks = [
    c
    for f in sorted((DATA / "corpus").glob("*.md"))
    for c in chunk_text(f.read_text(), size=400, overlap=60, doc_id=f.stem)
]
print(
    f"dataset {args.dataset}: {len(chunks)} chunks, {len(examples)} queries, k={args.k}, "
    f"rerank candidates={args.candidates}\n"
)


def make(embedder, mode, dense_weight=1.0):
    retriever = HybridRetriever(embedder, mode=mode, dense_weight=dense_weight)
    retriever.add(chunks)
    return retriever


hashing = HashingEmbedder()
retrievers = {"BM25": make(hashing, "sparse")}
neural = importlib.util.find_spec("sentence_transformers") is not None
if neural:
    from ailab.rag import CrossEncoderReranker

    minilm = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    bge = SentenceTransformerEmbedder(
        "BAAI/bge-small-en-v1.5", query_prefix=SentenceTransformerEmbedder.BGE_QUERY_PREFIX
    )
    retrievers |= {
        "hashing dense": make(hashing, "dense"),
        "hashing hybrid 1:1": make(hashing, "hybrid"),
        "MiniLM-L6 dense": make(minilm, "dense"),
        "MiniLM-L6 hybrid 1:1": make(minilm, "hybrid"),
        "MiniLM-L6 hybrid 3:1": make(minilm, "hybrid", 3.0),
        "bge-small dense": make(bge, "dense"),
        "bge-small hybrid 1:1": make(bge, "hybrid"),
    }
    ce_minilm = CrossEncoderReranker("cross-encoder/ms-marco-MiniLM-L6-v2")
    ce_bge = CrossEncoderReranker("BAAI/bge-reranker-base")
    for first in ("BM25", "MiniLM-L6 dense", "MiniLM-L6 hybrid 1:1"):
        for name, reranker in (("ms-marco CE", ce_minilm), ("bge-reranker", ce_bge)):
            retrievers[f"{first} -> {name}"] = RerankingRetriever(
                retrievers[first], reranker, args.candidates
            )
else:
    retrievers["hashing dense"] = make(hashing, "dense")
    retrievers["hashing hybrid 1:1"] = make(hashing, "hybrid")
    print("(sentence-transformers not installed: showing non-neural rows only)\n")

if os.environ.get("ANTHROPIC_API_KEY") and neural:
    from ailab.llm import ClaudeLLM
    from ailab.rag import LLMReranker

    retrievers["MiniLM-L6 hybrid 1:1 -> Claude"] = RerankingRetriever(
        retrievers["MiniLM-L6 hybrid 1:1"], LLMReranker(ClaudeLLM(effort="low")), args.candidates
    )

tags = sorted({ex.tag for ex in examples})
short = {"keyword": "kw", "paraphrase": "para", "multi-doc": "multi", "hard-negative": "hardneg"}
header = (
    f"{'retriever':<36}{'MRR [95% CI]':>18}{'hit':>6}{'nDCG':>6}"
    + "".join(f"{short.get(t, t):>8}" for t in tags)
    + f"{'decoy@1':>9}{'ms/q':>7}"
)
print(header + "\n" + "-" * len(header))
reports = {}
for label, retriever in retrievers.items():
    t0 = time.perf_counter()
    # Fetch more than k chunks so several chunks of one doc don't crowd others out.
    report = evaluate_retrieval(lambda q, r=retriever: r.retrieve(q, k=args.k * 3), examples, k=args.k)
    ms = (time.perf_counter() - t0) / len(examples) * 1000
    reports[label] = report
    s = report.summary()
    mean, lo, hi = bootstrap_ci(report.values("mrr"))
    per_tag = "".join(f"{report.summary(t)['mrr']:>8.2f}" for t in tags)
    decoy = f"{s['decoy@1']:>9.2f}" if "decoy@1" in s else f"{'-':>9}"
    ci = f"{mean:>6.2f} [{lo:.2f}-{hi:.2f}]"
    print(f"{label:<36}{ci}{s['hit']:>6.2f}{s['ndcg']:>6.2f}{per_tag}{decoy}{ms:>7.1f}")
print("\n(per-tag columns are MRR; decoy@1 = share of decoy-labelled queries where a decoy ranked first;")
print(" hybrid 3:1 weights the dense ranking 3x the BM25 ranking in RRF)")

COMPARISONS = [
    ("MiniLM-L6 dense", "BM25"),
    ("MiniLM-L6 dense", "MiniLM-L6 hybrid 1:1"),
    ("MiniLM-L6 dense", "bge-small dense"),
    ("MiniLM-L6 hybrid 1:1 -> ms-marco CE", "MiniLM-L6 hybrid 1:1"),
    ("MiniLM-L6 dense", "MiniLM-L6 dense -> ms-marco CE"),
]
pairs = [(a, b) for a, b in COMPARISONS if a in reports and b in reports]
if pairs:
    print("\nPaired bootstrap on MRR (same queries, 2000 resamples):")
    for a, b in pairs:
        diff, p_better = paired_bootstrap(reports[a].values("mrr"), reports[b].values("mrr"))
        print(f"  {a}  vs  {b}: diff {diff:+.3f}, P(first is better) = {p_better:.2f}")

if args.show_failures:
    for label, report in reports.items():
        misses = report.failures()
        if misses:
            print(f"\n{label}: {len(misses)} misses at k={args.k}")
            for r in misses:
                print(f"  - [{r['tag']}] {r['query']!r}: wanted {r['relevant']}, got {r['ranked']}")
