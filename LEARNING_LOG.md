# Learning log

Short notes on what I built, what surprised me and what I'd do differently. Newest first.

---

## 2026-11-27 - Blending first-stage and reranker scores

**Built**
- `retrieve_scored` on the retriever, `blend_scores` (min-max or rank normalisation) and an
  `alpha` on `RerankingRetriever`; `examples/eval_blending.py` sweeps alpha with 2-fold CV.

**Learned**
- Blending is an interpolation, not magic: here MRR moved almost monotonically between the
  two endpoints, so the best alpha was 0 (dense) or 1 (hybrid). It only pays off when each
  stage is right on different queries.
- Normalisation matters: min-max keeps how confident each stage is, rank-based throws that
  away. Rank blending was smoother on hybrid (0.88 at alpha 0.9) but not better overall.
- Cross-validation caught overfitting I would have missed: one fold picked alpha=0 for
  hybrid and scored 0.75 on the other fold, against 0.85 for the plain reranker. A
  40-query eval is enough to compare methods, not to tune weights.

**Next**
- Grow the eval set before tuning anything else.

---

## 2026-11-27 - Rerankers

**Built**
- `CrossEncoderReranker` (ms-marco MiniLM, BGE reranker), `LLMReranker` (one structured-output
  call that grades every candidate 0-3) and `RerankingRetriever` to put either behind any
  first-stage retriever. `RAGPipeline` takes an optional reranker.
- Reranker rows in the eval, with per-query latency.

**Learned**
- Check first-stage recall at the candidate depth before blaming or crediting the reranker.
  Dense and hybrid had recall@10 = 1.0, so every miss after reranking was the reranker's.
- The cross-encoder lifted hybrid from 0.83 to 0.88 MRR but pulled dense down from 0.94 to
  0.88. The ms-marco models were trained on web search questions and stumble on short,
  indirect paraphrases in a help-centre corpus.
- A bigger reranker is not automatically better: bge-reranker-base was ~6x slower than the
  MiniLM cross-encoder and scored the same.
- A reranker cannot fix recall: BM25 + reranker stayed at 0.70 because BM25 never retrieved
  the answer for 30% of queries.

**Next**
- Run the Claude reranker on the eval; try blending first-stage and reranker scores.

---

## 2026-11-26 - Neural embeddings and a retrieval eval

**Built**
- `SentenceTransformerEmbedder` (MiniLM, BGE, ...) with a query-only prefix for models
  trained with an instruction, plus dense / sparse / hybrid modes on the retriever.
- An eval harness (hit@k, recall@k, MRR, nDCG@k, per-tag breakdown, failure listing) and a
  40-query labelled set split into keyword and paraphrase queries.

**Learned**
- Neural dense retrieval took MRR from 0.65 (BM25) to 0.94, almost all of it on paraphrases
  (0.31 -> 0.89). Keyword queries were already solved by every method.
- My BM25 had no stopword list, so "can I ... with my ..." matched unrelated docs. The
  failure listing found it; fixing it lifted hybrid MRR from 0.79 to 0.83.
- Hybrid with RRF still lost to pure dense here. With k=60 the rank terms are nearly flat,
  so agreement between lists beats rank, and BM25's noisy matches outvote the dense
  ranking. Weighting dense 3:1 barely helped. Hybrid is a default to test, not to assume.
- Read the misses, not just the averages: per-query failures explained every metric change.
- Hugging Face's Xet download client needed hosts outside my sandbox's allowlist;
  `HF_HUB_DISABLE_XET=1` falls back to plain HTTPS.

**Next**
- Add a cross-encoder reranker and measure whether it rescues the hybrid ranking.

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
