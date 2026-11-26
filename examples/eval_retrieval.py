"""Compare retrievers on a labelled eval set: hit@k, recall@k, MRR, nDCG@k.

    pip install -e ".[neural]"      # optional, for the neural rows
    python examples/eval_retrieval.py [--k 3] [--show-failures]

Queries are tagged "keyword" (they share words with the answer) or
"paraphrase" (same meaning, different words) to show where each method wins.
"""

import argparse
import importlib.util
from pathlib import Path

from ailab.rag import HashingEmbedder, HybridRetriever, chunk_text, evaluate_retrieval, load_eval_set
from ailab.rag.embeddings import SentenceTransformerEmbedder

DATA = Path(__file__).parent / "data" / "eval"

parser = argparse.ArgumentParser()
parser.add_argument("--k", type=int, default=3)
parser.add_argument("--show-failures", action="store_true")
args = parser.parse_args()

examples = load_eval_set(DATA / "queries.jsonl")
chunks = [
    c
    for f in sorted((DATA / "corpus").glob("*.md"))
    for c in chunk_text(f.read_text(), size=400, overlap=60, doc_id=f.stem)
]
print(f"{len(chunks)} chunks, {len(examples)} queries, k={args.k}\n")

embedders = {"hashing": HashingEmbedder()}
if importlib.util.find_spec("sentence_transformers"):
    embedders["MiniLM-L6"] = SentenceTransformerEmbedder("sentence-transformers/all-MiniLM-L6-v2")
    embedders["bge-small"] = SentenceTransformerEmbedder(
        "BAAI/bge-small-en-v1.5", query_prefix=SentenceTransformerEmbedder.BGE_QUERY_PREFIX
    )
else:
    print("(sentence-transformers not installed: showing non-neural rows only)\n")

configs = [("BM25", "hashing", "sparse", 1.0)]
for name in embedders:
    configs += [
        (f"{name} dense", name, "dense", 1.0),
        (f"{name} hybrid 1:1", name, "hybrid", 1.0),
        (f"{name} hybrid 3:1", name, "hybrid", 3.0),
    ]

header = f"{'retriever':<26}{'hit':>6}{'recall':>8}{'MRR':>7}{'nDCG':>7}   {'keyword':>8}{'paraphrase':>11}"
print(header + "\n" + "-" * len(header))
reports = {}
for label, emb, mode, dense_weight in configs:
    retriever = HybridRetriever(embedders[emb], mode=mode, dense_weight=dense_weight)
    retriever.add(chunks)
    report = evaluate_retrieval(lambda q, r=retriever: r.retrieve(q, k=args.k * 3), examples, k=args.k)
    reports[label] = report
    s = report.summary()
    kw, para = report.summary("keyword")["mrr"], report.summary("paraphrase")["mrr"]
    metrics = f"{s['hit']:>6.2f}{s['recall']:>8.2f}{s['mrr']:>7.2f}{s['ndcg']:>7.2f}"
    print(f"{label:<26}{metrics}   {kw:>8.2f}{para:>11.2f}")
print("\n(keyword / paraphrase columns are MRR on each half of the queries;")
print(" hybrid 3:1 weights the dense ranking 3x the BM25 ranking in RRF)")

if args.show_failures:
    for label, report in reports.items():
        misses = report.failures()
        if misses:
            print(f"\n{label}: {len(misses)} misses at k={args.k}")
            for r in misses:
                print(f"  - {r['query']!r}: wanted {r['relevant']}, got {r['ranked']}")
