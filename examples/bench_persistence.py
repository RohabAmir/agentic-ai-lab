"""What does it cost to make one document change durable? Snapshot-per-change vs. change log.

    python examples/bench_persistence.py [--sizes 200 2000 10000] [--changes 20]

For each corpus size, time one change (index the document + make it durable):
  snapshot - rewrite the whole snapshot after the change (the previous approach)
  log      - append one fsync'd line to the change log (DurableStore)
and the startup cost of replaying a log of that many changes on top of the snapshot.
Uses the hashing embedder, so the numbers are about storage, not embedding speed.
"""

import argparse
import tempfile
import time

from ailab.llm import ScriptedLLM
from ailab.rag import HashingEmbedder, RAGPipeline, persistence
from ailab.rag.persistence import DurableStore

parser = argparse.ArgumentParser()
parser.add_argument("--sizes", type=int, nargs="+", default=[200, 2000, 10000])
parser.add_argument("--changes", type=int, default=20)
args = parser.parse_args()


def corpus(n: int) -> RAGPipeline:
    rag = RAGPipeline(ScriptedLLM([]), embedder=HashingEmbedder(1024))
    for i in range(n):
        rag.ingest_text(
            f"Document {i} about topic {i % 37}: refunds, invoices, SSO and webhooks.", doc_id=f"d{i}"
        )
    return rag


header = f"{'docs':>7}{'snapshot/change':>18}{'log/change':>13}{'speed-up':>10}"
print(header + f"{'start, no log':>15}{'start + log':>13}")
for n in args.sizes:
    with tempfile.TemporaryDirectory() as snap_dir, tempfile.TemporaryDirectory() as log_dir:
        rag = corpus(n)
        persistence.save(rag, snap_dir)
        t0 = time.perf_counter()
        for j in range(args.changes):
            rag.ingest_text(f"New document {j}.", doc_id=f"new{j}")
            persistence.save(rag, snap_dir)
        snapshot_ms = (time.perf_counter() - t0) / args.changes * 1000

        store = DurableStore(corpus(n), log_dir, compact_every=10**9)
        store.checkpoint()
        t0 = time.perf_counter()
        for j in range(args.changes):
            store.put(f"new{j}", f"New document {j}.")
        log_ms = (time.perf_counter() - t0) / args.changes * 1000
        store.close()

        t0 = time.perf_counter()
        persistence.load(RAGPipeline(ScriptedLLM([]), embedder=HashingEmbedder(1024)), snap_dir)
        start_plain = (time.perf_counter() - t0) * 1000
        t0 = time.perf_counter()
        reopened = DurableStore(RAGPipeline(ScriptedLLM([]), embedder=HashingEmbedder(1024)), log_dir, 10**9)
        reopened.open()
        start_log = (time.perf_counter() - t0) * 1000
        reopened.close()
        assert reopened.replayed == args.changes

    print(
        f"{n:>7}{snapshot_ms:>15.1f} ms{log_ms:>10.2f} ms{snapshot_ms / log_ms:>9.0f}x"
        f"{start_plain:>12.0f} ms{start_log:>10.0f} ms"
    )
print(f"\n(start + log replays {args.changes} logged changes on top of the snapshot)")
