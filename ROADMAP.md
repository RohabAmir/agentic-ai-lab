# Roadmap

## Done
- [x] Vector store with metadata filters and persistence
- [x] IVF approximate index with a recall test against exact search
- [x] HNSW index with the neighbour-selection heuristic, plus an exact/IVF/HNSW benchmark
- [x] RAG pipeline: chunking, hashing embeddings, BM25, hybrid retrieval with RRF, cited answers
- [x] Neural embeddings (sentence-transformers) and a retrieval eval (hit@k, recall@k, MRR, nDCG)
- [x] Cross-encoder and LLM rerankers, measured with the eval
- [x] Score blending between first stage and reranker, with an alpha sweep and 2-fold CV
- [x] State-graph orchestration engine with routing, retries, interrupts/resume
- [x] Tool-using agent and a supervisor/worker multi-agent system
- [x] Ticket-triage automation with structured outputs and human review

## Next
### RAG
- [ ] Voyage AI embeddings behind the same `Embedder` protocol
- [ ] Run the Claude reranker through the eval and compare cost/latency with cross-encoders
- [ ] Fusion experiments: RRF k, score-based (convex) fusion, query-dependent weighting
- [ ] Query rewriting / HyDE, and contextual chunk headers
- [ ] Grow the eval set (more docs, multi-doc answers, hard negatives) and add answer faithfulness scoring;
      at 40 queries, tuned weights don't transfer reliably between folds

### Vector DB
- [ ] HNSW: deletes, persistence, and a vectorized/compiled search path
- [ ] Product quantization
- [ ] Adapters for pgvector and Qdrant behind the same interface

### Agents and orchestration
- [ ] Streaming responses and token/cost tracking per step
- [ ] Parallel fan-out nodes in the graph engine
- [ ] MCP server exposing `search_kb` to other agents
- [ ] Planner/executor and critic/reviser patterns
- [ ] Persistent checkpoints (SQLite) so runs survive restarts

### Full-stack
- [ ] FastAPI service for the RAG + triage endpoints
- [ ] Small Next.js UI with streaming chat and source highlighting
- [ ] Docker Compose deployment, tracing with OpenTelemetry
