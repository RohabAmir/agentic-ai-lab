# Learning log

Short notes on what I built, what surprised me and what I'd do differently. Newest first.

---

## 2026-12-04 - Making the demo honest

**Built**
- `AILAB_EMBEDDER=auto` (MiniLM when installed), the embedder shown in `/health`, and a Docker
  image with CPU-only PyTorch and the model downloaded at build time.
- New example buttons, each checked to retrieve the right page, plus one labelled hard case.

**Learned**
- Writing a test guide exposed what my unit tests didn't: with the default hashing embedder,
  all three example buttons retrieved the decoy page. The eval had measured exactly this
  weakness, but the demo defaults ignored it.
- Defaults are part of the product. The best model is now the default wherever it is
  installed, and the image starts with no network access, so startup can't hang on a
  download (CI runs it with `--network none`).
- The cost is size: 2.3 GB instead of 340 MB. A slim build stays available, and the README
  says what it trades away.

---

## 2026-12-04 - Append-only change log

**Built**
- `DurableStore`: a write-ahead log per snapshot (one JSON line per change, CRC32, fsync
  before applying), replay on open, compaction into a new snapshot after N changes.
- `examples/bench_persistence.py`, and the API now writes through the log.

**Learned**
- Write-ahead means the order matters: log and fsync first, then apply. A test kills the
  process between the two, and the change still appears after a restart.
- A checksum per line separates "crash mid-write" from "corruption". Only a damaged *last*
  line is safe to drop; anywhere else it means data I can't trust, so loading stops.
- My first benchmark showed only 5-7x and costs that still grew with the corpus. The profile
  said the log was fine and the in-memory index was not: `np.vstack` on every insert and a
  full scan to find a document's chunks. Fixing those took it to 49-58x. Measure before
  writing the README.
- `snap-*` also matched the new `snap-*.log.jsonl` files, so cleanup was calling `rmtree`
  on files and silently failing. A test that counted snapshots caught it.

**Next**
- The evaluations that need an API key: Claude as condenser, reranker and router.

---

## 2026-12-04 - Keeping the index across restarts

**Built**
- `rag.persistence`: save/load a pipeline as snapshots under a data directory, with an
  atomic `CURRENT` pointer; the API saves after each change and loads on startup;
  `/data` volume in the Docker image and a restart check in CI.

**Learned**
- Store the inputs, cache the outputs. Vectors only make sense for the embedder that made
  them, so the snapshot keeps the documents and tags the vectors with a fingerprint;
  changing models triggers a rebuild instead of silently mixing incompatible vectors.
- Atomic replacement works for files, not directories, so the commit point is a pointer
  file: write the new snapshot, then rename `CURRENT.tmp` over `CURRENT`. A simulated crash
  in the middle of a save proves the old data stays live.
- The dangerous failure is the quiet one. If unreadable data made the server start empty,
  the next save would overwrite the real documents; refusing to start is safer.
- Seeding has to be "first start only", or documents deleted through the API reappear on
  every restart.
- I checked it in a real container: delete a document, add one, replace the container,
  and the new one loads the changes from the volume.

**Next**
- The evaluations that need an API key: Claude as condenser, reranker and router.

---

## 2026-12-03 - Conversations and follow-up questions

**Built**
- `Turn`, `HeuristicCondenser`, `LLMCondenser` and `history_messages`; `RAGPipeline` takes a
  history, rewrites follow-ups before retrieval and passes earlier turns to the model.
- A stateless API (`history` in the request, `search_query` in the response) and a
  conversation thread in the UI with "Searched for: …" and New conversation.
- A 30-conversation follow-up eval with topic switches and hand-written rewrites.

**Learned**
- In conversational RAG the retrieval query and the question are different things. Searching
  with the raw follow-up scored 0.62-0.72 MRR; any use of the previous turn lifted it to
  0.92-0.98.
- My topic-switch detection was a negative result: it flagged 6 of 6 switches as follow-ups.
  Short standalone questions look exactly like follow-ups to a word-count rule. I left the
  eval set as it was rather than add long switches afterwards to make the heuristic look
  better, and wrote down the gap instead.
- Multi-query fusion (raw + merged query) sounded robust but scored lower (0.67 / 0.78): the
  raw follow-up's ranking is mostly noise, and RRF gives it equal weight.
- Old answers carry `[n]` markers that refer to their own sources. Leaving them in the
  history invites the model to cite the wrong source list, so they are stripped.
- Only completed answers become context: a stopped or failed turn would otherwise feed a
  half-answer back into the next prompt. A browser test checks the request body for this.

**Next**
- Evaluate the Claude condenser; persist the API's index across restarts.

---

## 2026-12-03 - Web UI

**Built**
- A single-page UI served by FastAPI: streaming Q&A with clickable citations and a Stop
  button, search, document management and the triage review flow. Plain HTML/CSS/JS.
- Browser tests (Playwright + Chromium) against a live server, run in their own CI job.

**Learned**
- `EventSource` can't send a POST body, so the page reads the SSE stream from `fetch()`
  with a small parser. The Stop button aborts the fetch, and the server's disconnect
  handling from the last change then closes the model stream.
- `[hidden]` loses to any author `display` rule: the Approve/Reject row stayed visible
  after a decision because `.row` sets `display: flex`. A browser test caught it; a global
  `[hidden] { display: none !important }` fixed it, and the test now guards it.
- The browser tests also caught a 404 for `/favicon.ico` that the browser requests on its
  own; a console-error check is a cheap net for this kind of thing.
- Looking at screenshots changed the wording: offline mode answered a question from the
  wrong page and the badge still said "Grounded". "Grounded" only meant "cites a real
  source", so the label now says exactly that.
- Rendering everything with `textContent` made the HTML-injection test pass on the first
  try; that is the reason to choose it over `innerHTML` from the start.

**Next**
- Conversation history and follow-up questions; persist the API's index across restarts.

---

## 2026-12-03 - Streaming answers

**Built**
- `ClaudeLLM.stream_chat` on the SDK's streaming API with server-side refusal fallbacks; a
  word-chunking fallback so offline and test models drive the same code path.
- `RAGPipeline.retrieve` / `answer` / `stream_answer`, and `POST /ask/stream` (server-sent
  events: sources, tokens, fallback, done or error). A small terminal client example.

**Learned**
- I wrote a comment claiming a client disconnect would close the upstream model stream, then
  tested it against a real server: it didn't. Starlette stops pulling from a sync generator
  but never closes it, so a real Claude stream would keep generating (and billing) for
  nobody. Running the generator in a worker thread with a stop flag fixed it; it now closes
  within one token, and a regression test covers it. Test the claims in your comments.
- Once the 200 status and first bytes are sent, errors can only travel in-band, so the
  protocol needs an `error` event and a rule for what the client does with partial text.
- With server-side fallbacks, a mid-stream decline doesn't invalidate streamed text: the
  fallback model continues from it. Only a refusal of the whole chain means "discard".
- Splitting retrieval from generation let the API hold its index lock for retrieval only;
  before, one slow answer blocked every other request.
- A test client reads the whole response at once, so it can't show whether tokens arrive
  incrementally. A slow fake model behind a real uvicorn server, timing each event, can.

**Next**
- A small web UI on top of `/ask/stream`.

---

## 2026-12-01 - FastAPI service

**Built**
- `ailab.api`: endpoints for documents, search, cited Q&A and triage, including a
  pause-and-review step that resumes the triage graph. API-key auth, input validation,
  a bounded store of triage runs, and model refusals mapped to HTTP 422.
- An offline mode (extractive answers, rule-based triage) so the service runs without a key.
- A Dockerfile (non-root user, health check) and a CI job that builds and smoke-tests it.

**Learned**
- An app factory with injected dependencies made the API testable without a network or key:
  the tests pass a scripted model, the same trick the rest of the lab uses.
- Deleting a document touched three structures (vector store, BM25 statistics, chunk map);
  BM25 needed its document frequencies decremented, or scores drift after deletes.
- Sync FastAPI endpoints run in a thread pool, so the shared index needs a lock.
- A per-request search mode must be restored after the request, or it leaks into later
  ones; there is a test for that now.
- Building the image here hit two environment problems: Docker Hub's anonymous rate limit,
  and a TLS-inspecting proxy. I passed the proxy CA as a BuildKit secret so it is used
  during `pip install` but never stored in an image layer, and checked the image for it.

**Next**
- Streaming answers, then a small web UI.

---

## 2026-12-01 - HNSW deletes and persistence

**Built**
- Tombstone deletes, a search that widens its beam when tombstones crowd out live results,
  `rebuild()` with an optional automatic threshold, and versioned `save()` / `load()`.
- Delete/rebuild rows in the ANN benchmark.

**Learned**
- Deleting a node outright breaks the graph: other nodes route through it. Tombstones keep
  the paths and hide the node, which is how hnswlib and most vector databases do it.
- A fixed-width beam silently returns fewer than k results once most of its candidates are
  tombstones. Widening on demand fixed that; a test with 3 live nodes out of 400 covers it.
- The cost of tombstones is non-linear: no measurable cost at 30% deleted, 1.7x the
  distance work at 70%, 6x at 90%. Recall held throughout, so this only shows up in latency
  and would be easy to miss without measuring it.
- Exact persistence needs the random-number state too. Without it, a loaded index assigns
  different layers to new vectors than the original would have, and the two drift apart.

**Next**
- A vectorized search path, then use HNSW inside `VectorStore`.

---

## 2026-11-30 - Query routing

**Built**
- `Router` protocol with `ThresholdRouter` (features: `lexical_strength`, `dense_confidence`)
  and `LLMRouter`, plus `RoutedRetriever`, which counts decisions.
- `examples/eval_routing.py`: cross-validated thresholds, paired tests, per-tag routing rates
  and an oracle router as the upper bound.

**Learned**
- Compute the ceiling before building. The reranker changed the outcome on only 24 of 120
  queries, so even a perfect router adds at most +0.05 MRR. That framed every later number.
- My first hypothesis was wrong: the gap between the top two dense scores had no correlation
  with when reranking helps (-0.02). Lexical strength (0.20) and top similarity (0.18) did.
- The routers did the right thing for the right reasons (paraphrases mostly skip the reranker)
  and beat always-reranking with 22-32% fewer reranker calls, but their gain over plain dense
  retrieval was not significant (P = 0.80-0.83).
- A cheap feature with a weak signal gives an unstable threshold: 1.63 on one fold, 1.02 on
  the other. More data, or combining features, would be needed before trusting it.

**Next**
- Evaluate the Claude router; answer faithfulness scoring.

---

## 2026-11-29 - Growing the eval set (v2)

**Built**
- Eval set v2: 26 more documents (41 total) and 120 queries tagged keyword, paraphrase,
  multi-doc and hard-negative. Hard negatives come with decoy documents that share the
  vocabulary but answer something else (SLA credits vs. refunds, SCIM vs. SSO).
- `decoy@1`, bootstrap confidence intervals, a paired bootstrap test, and a test that
  checks the labels themselves. v1 is kept unchanged behind `--dataset v1`.

**Learned**
- Two v1 conclusions did not survive. "The reranker hurts dense retrieval" (0.94 -> 0.88)
  shrank to a tie (P = 0.66), and blending went from useless to a small held-out gain
  (+0.017, P = 0.93). Forty queries were too few; I should have had error bars from day one.
- Per-tag results explain the aggregate: the cross-encoder fixes hard negatives
  (0.87 -> 1.00) but loses paraphrases (0.83 -> 0.69), so the overall MRR barely moves.
  That trade-off is also why blending helps.
- Paired tests beat comparing confidence intervals: the intervals for dense and hybrid
  overlap, yet dense wins on the same queries in every resample.
- Adding documents means re-checking old labels: the new SLA-credits page became a second
  correct answer for an old query.

**Next**
- Answer faithfulness scoring, and routing queries to a reranker only when it helps.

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
