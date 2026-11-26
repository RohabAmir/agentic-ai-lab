"""Benchmark exact search vs. IVF vs. HNSW: build time, query latency, recall@10.

    python examples/bench_ann.py [--n 5000] [--dim 64]

Data is clustered Gaussian noise, which is closer to real embeddings than
uniform random vectors. "scanned" is the average number of vectors each query
compares against, as a share of the corpus.
"""

import argparse
import time

import numpy as np

from ailab.vectordb import HNSWIndex, IVFIndex, VectorStore

parser = argparse.ArgumentParser()
parser.add_argument("--n", type=int, default=5000)
parser.add_argument("--dim", type=int, default=64)
parser.add_argument("--queries", type=int, default=200)
args = parser.parse_args()

rng = np.random.default_rng(0)
centers = rng.normal(size=(max(10, args.n // 100), args.dim))


def sample(n):
    """Points around random cluster centres; spread wide enough that clusters overlap."""
    return centers[rng.integers(len(centers), size=n)] + 0.8 * rng.normal(size=(n, args.dim))


data = sample(args.n).astype(np.float32)
ids = [str(i) for i in range(args.n)]
queries = sample(args.queries)  # unseen points, not copies of indexed ones
K = 10


def timed(fn):
    t0 = time.perf_counter()
    out = fn()
    return out, time.perf_counter() - t0


exact, exact_build = timed(lambda: (s := VectorStore(args.dim), s.upsert(ids, data))[0])
truth = [{r.id for r in exact.search(q, k=K)} for q in queries]


def evaluate(name, build_s, search, scanned):
    t0 = time.perf_counter()
    results = [search(q) for q in queries]
    ms = (time.perf_counter() - t0) / len(queries) * 1000
    recall = sum(len(t & set(r)) for t, r in zip(truth, results, strict=True)) / (K * len(queries))
    print(f"{name:<22}{build_s:>9.2f}s{ms:>10.3f}ms{recall:>10.3f}{scanned:>10.1%}")


print(f"n={args.n} dim={args.dim} queries={args.queries} k={K}\n")
print(f"{'index':<22}{'build':>10}{'query':>12}{'recall':>10}{'scanned':>10}")
evaluate("exact (brute force)", exact_build, lambda q: [r.id for r in exact.search(q, k=K)], 1.0)

ivf, build = timed(lambda: IVFIndex(n_lists=64, n_probe=8).build(ids, data))
evaluate("IVF lists=64 probe=8", build, lambda q: [i for i, _ in ivf.search(q, k=K)], ivf.scanned_fraction())

hnsw, build = timed(lambda: HNSWIndex(args.dim, M=16, ef_construction=100).add(ids, data))
for ef in (16, 64, 128):
    hnsw.distance_evals = 0
    t0 = time.perf_counter()
    results = [[i for i, _ in hnsw.search(q, k=K, ef=ef)] for q in queries]
    ms = (time.perf_counter() - t0) / len(queries) * 1000
    recall = sum(len(t & set(r)) for t, r in zip(truth, results, strict=True)) / (K * len(queries))
    scanned = hnsw.distance_evals / len(queries) / args.n
    print(f"{f'HNSW M=16 ef={ef}':<22}{build:>9.2f}s{ms:>10.3f}ms{recall:>10.3f}{scanned:>10.1%}")
print(f"\nHNSW graph: {hnsw.stats()}")
