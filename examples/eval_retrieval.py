"""Compare retrievers and rerankers on a labelled eval set: hit@k, recall@k, MRR, nDCG@k.

    pip install -e ".[neural]"      # optional, for the neural and reranker rows
    python examples/eval_retrieval.py [--k 3] [--candidates 10] [--show-failures]

Queries are tagged "keyword" (they share words with the answer) or
"paraphrase" (same meaning, different words) to show where each method wins.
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
    chunk_text,
    evaluate_retrieval,
    load_eval_set,
)
from ailab.rag.embeddings import SentenceTransformerEmbedder

DATA = Path(__file__).parent / "data" / "eval"

parser = argparse.ArgumentParser()
parser.add_argument("--k", type=int, default=3)
parser.add_argument("--candidates", type=int, default=10, help="first-stage results passed to rerankers")
parser.add_argument("--show-failures", action="store_true")
args = parser.parse_args()

examples = load_eval_set(DATA / "queries.jsonl")
chunks = [
    c
    for f in sorted((DATA / "corpus").glob("*.md"))
    for c in chunk_text(f.read_text(), size=400, overlap=60, doc_id=f.stem)
]
print(f"{len(chunks)} chunks, {len(examples)} queries, k={args.k}, rerank candidates={args.candidates}\n")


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

header = (
    f"{'retriever':<36}{'hit':>6}{'recall':>8}{'MRR':>7}{'nDCG':>7}"
    f"   {'keyword':>8}{'paraphrase':>11}{'ms/query':>10}"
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
    kw, para = report.summary("keyword")["mrr"], report.summary("paraphrase")["mrr"]
    metrics = f"{s['hit']:>6.2f}{s['recall']:>8.2f}{s['mrr']:>7.2f}{s['ndcg']:>7.2f}"
    print(f"{label:<36}{metrics}   {kw:>8.2f}{para:>11.2f}{ms:>10.1f}")
print("\n(keyword / paraphrase columns are MRR on each half of the queries;")
print(" hybrid 3:1 weights the dense ranking 3x the BM25 ranking in RRF)")

if args.show_failures:
    for label, report in reports.items():
        misses = report.failures()
        if misses:
            print(f"\n{label}: {len(misses)} misses at k={args.k}")
            for r in misses:
                print(f"  - {r['query']!r}: wanted {r['relevant']}, got {r['ranked']}")
