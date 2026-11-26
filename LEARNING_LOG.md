# Learning log

Short notes on what I built, what surprised me and what I'd do differently. Newest first.

---

## 2026-11-26 - HNSW index from scratch

**Built**
- `HNSWIndex`: random layer assignment (`mL = 1/ln M`), greedy descent through upper
  layers, beam search with width `ef` on layer 0, and the paper's neighbour-selection
  heuristic with pruned-connection backfill.
- `examples/bench_ann.py` to compare exact search, IVF and HNSW.

**Learned**
- `ef` is the recall/latency dial at query time; `M` and `ef_construction` trade build time
  and memory for graph quality.
- Picking the nearest M neighbours is not enough on clustered data; the heuristic keeps
  links that point in different directions, so search can leave a cluster.
- Layer 0 needs a higher degree cap (2M) because every node lives there.
- At 5k vectors, HNSW (ef=16) compared against <5% of vectors and was ~3x faster per query
  than NumPy brute force, yet IVF was faster still, and the Python graph build took ~13 s.
  Interpreter overhead dominates the build, which is why real implementations are C++/Rust.

**Next**
- Deletes (tombstones), persistence, and plugging HNSW into `VectorStore` as an index option.

---

## 2026-11-26 - Lab set up: vector DB, RAG, orchestration, agents, automation

**Built**
- Vector store on NumPy plus an IVF index. With 8 clusters and 2 probed, recall@10 stayed
  above 90% while scanning at most half the corpus.
- Hybrid retriever (BM25 + dense) fused with reciprocal rank fusion.
- A small state-graph engine to understand LangGraph's model: nodes return partial state,
  routers choose the next node, `interrupt_before` gives human-in-the-loop.
- A hand-written agent loop and a supervisor that delegates to workers as tools.

**Learned**
- All tool results from one turn have to go back in a single user message.
- Tool failures should go back to the model as `is_error` results rather than crash the loop;
  the model can usually recover.
- A `max_steps` / `max_turns` guard is not optional for anything with cycles.
- An answer with no citations is a signal to escalate, not to ship.

**Next**
- Swap in a neural embedding model and build a retrieval eval (recall@k, MRR).

---

<!-- Template for new entries:

## YYYY-MM-DD - Title

**Built**
-

**Learned**
-

**Next**
-

-->
