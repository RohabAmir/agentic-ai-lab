# Learning log

Short notes on what I built, what surprised me and what I'd do differently. Newest first.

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
