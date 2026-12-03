# Roadmap

## Done
- [x] Vector store with metadata filters and persistence
- [x] IVF approximate index with a recall test against exact search
- [x] HNSW index with the neighbour-selection heuristic, plus an exact/IVF/HNSW benchmark
- [x] HNSW deletes (tombstones, self-widening search, rebuild) and exact save/load
- [x] FastAPI service: ingest, search, cited Q&A, triage with human review, auth, offline mode, Docker + CI smoke test
- [x] Streaming answers over server-sent events, with refusal/fallback handling and disconnect cleanup
- [x] Web UI (no build step): streaming chat with citations, search, documents, triage review; browser tests in CI
- [x] Conversations: follow-up rewriting (LLM or heuristic), history in the prompt, stateless API, follow-up eval
- [x] Persistent index: documents as source of truth, fingerprinted cache, atomic snapshots, Docker volume
- [x] Write-ahead change log with checksums, replay and compaction; O(1) amortised vector inserts
- [x] RAG pipeline: chunking, hashing embeddings, BM25, hybrid retrieval with RRF, cited answers
- [x] Neural embeddings (sentence-transformers) and a retrieval eval (hit@k, recall@k, MRR, nDCG)
- [x] Cross-encoder and LLM rerankers, measured with the eval
- [x] Score blending between first stage and reranker, with an alpha sweep and 2-fold CV
- [x] Eval set v2: 120 queries / 41 docs with multi-doc and hard-negative queries, decoy@1, bootstrap CIs and paired tests
- [x] Query routing (threshold and LLM routers) with an oracle upper bound and cross-validated thresholds
- [x] State-graph orchestration engine with routing, retries, interrupts/resume
- [x] Tool-using agent and a supervisor/worker multi-agent system
- [x] Ticket-triage automation with structured outputs and human review

## Next
### RAG
- [ ] Voyage AI embeddings behind the same `Embedder` protocol
- [ ] Run the Claude reranker through the eval and compare cost/latency with cross-encoders
- [ ] Fusion experiments: RRF k, score-based (convex) fusion, query-dependent weighting
- [ ] Query rewriting / HyDE, and contextual chunk headers
- [ ] Answer faithfulness scoring: does the generated answer stick to the retrieved sources?
- [ ] Evaluate `LLMRouter` (Claude) against the threshold routers, including its latency and cost
- [ ] Have someone else write a held-out batch of queries, to check for author bias in the eval set

### Vector DB
- [ ] HNSW: a vectorized/compiled search path, and plugging it into `VectorStore` as an index option
- [ ] Product quantization
- [ ] Adapters for pgvector and Qdrant behind the same interface

### Agents and orchestration
- [ ] Streaming responses and token/cost tracking per step
- [ ] Parallel fan-out nodes in the graph engine
- [ ] MCP server exposing `search_kb` to other agents
- [ ] Planner/executor and critic/reviser patterns
- [ ] Persistent checkpoints (SQLite) so runs survive restarts

### Full-stack
- [ ] Evaluate `LLMCondenser` (Claude) on the follow-up set, and add longer topic switches to it
- [ ] Docker Compose deployment, tracing with OpenTelemetry
