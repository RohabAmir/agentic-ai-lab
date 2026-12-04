"""HTTP API for the lab: document ingest, search, grounded Q&A and ticket triage.

    pip install -e ".[api]"
    ailab-api                       # or: uvicorn ailab.api.app:app --reload

Configuration (environment variables):

* ``ANTHROPIC_API_KEY`` - use Claude; without it the service runs in offline mode
* ``AILAB_API_KEY``     - if set, every endpoint except /health needs ``X-API-Key``
* ``AILAB_EMBEDDER``    - ``auto`` (default: MiniLM if sentence-transformers is installed, else
                          ``hashing``), ``hashing`` (no download), or a sentence-transformers model name
* ``AILAB_SEED_DIR``    - a folder of .md files to ingest at startup
* ``AILAB_HOST`` / ``AILAB_PORT`` - bind address for ``ailab-api``

Interactive docs are served at /docs.
"""

from __future__ import annotations

import asyncio
import importlib.util
import json
import logging
import os
import secrets
import threading
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Iterator
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Annotated, Any, Literal

from fastapi import Depends, FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ailab import __version__
from ailab.automations import Ticket, TriageDecision, TriageWorkflow
from ailab.llm import LLM, LLMRefusal
from ailab.orchestration import GraphRun
from ailab.rag import (
    Chunk,
    Embedder,
    HashingEmbedder,
    HeuristicCondenser,
    LLMCondenser,
    RAGPipeline,
    Turn,
)
from ailab.rag.persistence import DurableStore

from .offline import OfflineLLM

log = logging.getLogger("ailab.api")
STATIC_DIR = Path(__file__).parent / "static"


_DONE = object()


async def stream_in_thread(make_iterator: Callable[[], Iterator[str]]) -> AsyncIterator[str]:
    """Run a blocking iterator in a worker thread and re-yield its items asynchronously.

    Why not hand the sync generator to StreamingResponse directly? When a client hangs up,
    Starlette stops pulling from a sync generator but never closes it, so the upstream
    model stream stays open (and keeps generating) until garbage collection. Here, a
    disconnect cancels this coroutine, the ``finally`` sets ``stop``, and the worker closes
    the generator after its current item, which closes the model stream too."""
    loop = asyncio.get_running_loop()
    queue: asyncio.Queue[Any] = asyncio.Queue()
    stop = threading.Event()

    def put(item: Any) -> None:
        try:
            loop.call_soon_threadsafe(queue.put_nowait, item)
        except RuntimeError:  # event loop already closed (server shutting down)
            pass

    def worker() -> None:
        iterator = make_iterator()
        try:
            for item in iterator:
                if stop.is_set():
                    break
                put(item)
        finally:
            close = getattr(iterator, "close", None)
            if close:
                close()
            put(_DONE)

    loop.run_in_executor(None, worker)
    try:
        while (item := await queue.get()) is not _DONE:
            yield item
    finally:
        stop.set()


def sse(event: str, data: Any) -> str:
    """One server-sent event. ``data`` is JSON, so newlines in text can't break framing."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


# ----------------------------------------------------------------------------- settings
class Settings(BaseModel):
    api_key: str | None = None
    embedder: str = "auto"
    seed_dir: str | None = None
    data_dir: str | None = None
    chunk_size: int = 600
    overlap: int = 80
    top_k: int = 4
    max_triage_runs: int = 1000
    compact_every: int = 200  # change-log entries before a new snapshot is written

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            api_key=os.environ.get("AILAB_API_KEY") or None,
            embedder=os.environ.get("AILAB_EMBEDDER", "auto"),
            seed_dir=os.environ.get("AILAB_SEED_DIR") or None,
            data_dir=os.environ.get("AILAB_DATA_DIR") or None,
        )


def default_llm() -> LLM:
    if os.environ.get("ANTHROPIC_API_KEY") or os.environ.get("ANTHROPIC_AUTH_TOKEN"):
        from ailab.llm import ClaudeLLM

        return ClaudeLLM()
    return OfflineLLM()


DEFAULT_NEURAL_MODEL = "sentence-transformers/all-MiniLM-L6-v2"


def make_embedder(name: str) -> Embedder:
    """``auto`` picks the best embedder that is installed. The hashing embedder is the
    baseline from the evals: fine for tests, but it falls for decoy documents that a
    neural model gets right (see the README's retrieval eval)."""
    if name == "auto":
        if importlib.util.find_spec("sentence_transformers") is None:
            log.warning("sentence-transformers not installed: using the hashing baseline embedder")
            return HashingEmbedder()
        name = DEFAULT_NEURAL_MODEL
    if name == "hashing":
        return HashingEmbedder()
    from ailab.rag import SentenceTransformerEmbedder

    return SentenceTransformerEmbedder(name)


def embedder_name(embedder: Embedder) -> str:
    return getattr(embedder, "model_name", None) or f"hashing-{embedder.dim}"


# ----------------------------------------------------------------------------- schemas
class DocumentIn(BaseModel):
    doc_id: str = Field(min_length=1, max_length=200, pattern=r"^[\w.\-]+$")
    text: str = Field(min_length=1, max_length=200_000)
    metadata: dict[str, str | int | float | bool] = Field(default_factory=dict)


class DocumentOut(BaseModel):
    doc_id: str
    chunks: int
    replaced: bool = Field(description="True if a document with this id existed and was replaced.")


class SearchIn(BaseModel):
    query: str = Field(min_length=1, max_length=2000)
    k: int = Field(default=5, ge=1, le=50)
    mode: Literal["hybrid", "dense", "sparse"] | None = None


class Hit(BaseModel):
    chunk_id: str
    doc_id: str
    score: float
    text: str


class TurnIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    answer: str = Field(default="", max_length=20_000)


class AskIn(BaseModel):
    question: str = Field(min_length=1, max_length=2000)
    history: list[TurnIn] = Field(
        default_factory=list,
        max_length=20,
        description="Earlier turns, oldest first. The server keeps no conversation state.",
    )

    def turns(self) -> list[Turn]:
        return [Turn(t.question, t.answer) for t in self.history]


class Source(BaseModel):
    n: int
    chunk_id: str
    doc_id: str
    text: str


class AskOut(BaseModel):
    answer: str
    grounded: bool
    cited: list[int]
    sources: list[Source]
    model: str
    search_query: str = Field(
        description="What was retrieved with: the question, or a standalone rewrite of a follow-up."
    )


class TicketIn(BaseModel):
    subject: str = Field(min_length=1, max_length=300)
    body: str = Field(default="", max_length=20_000)


class TriageOut(BaseModel):
    run_id: str
    status: Literal["done", "needs_review"]
    decision: TriageDecision
    path: list[str]
    action: str | None = None
    reply: str | None = None
    issue_title: str | None = None


class ReviewIn(BaseModel):
    approved: bool


# ----------------------------------------------------------------------------- app
def create_app(
    llm: LLM | None = None,
    embedder: Embedder | None = None,
    settings: Settings | None = None,
) -> FastAPI:
    settings = settings or Settings.from_env()
    llm = llm or default_llm()
    rag = RAGPipeline(
        llm,
        embedder=embedder or make_embedder(settings.embedder),
        chunk_size=settings.chunk_size,
        overlap=settings.overlap,
        top_k=settings.top_k,
        # Offline mode has no model to rewrite follow-ups, so it uses the heuristic.
        condenser=HeuristicCondenser() if isinstance(llm, OfflineLLM) else LLMCondenser(llm),
    )
    triage = TriageWorkflow(llm, rag)
    runs: OrderedDict[str, GraphRun] = OrderedDict()
    # Endpoints are sync and run in a thread pool; one lock keeps index updates and
    # reads from interleaving (NumPy arrays and dicts are replaced during writes).
    lock = threading.RLock()

    # Startup: saved data wins; the seed folder is only used the very first time, so
    # documents deleted through the API don't come back on the next restart.
    origin = "empty"
    store = DurableStore(rag, settings.data_dir, settings.compact_every) if settings.data_dir else None
    if store:
        # Loads the snapshot and replays its change log; raises rather than start empty on bad data.
        origin = store.open() or "empty"
    if origin == "empty" and settings.seed_dir:
        rag.ingest_dir(Path(settings.seed_dir))
        origin = "seed"
        if store:
            store.checkpoint()  # the seeded documents become the base snapshot

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        yield
        if store:
            store.close()

    app = FastAPI(
        title="agentic-ai-lab API",
        version=__version__,
        description="Document ingest, hybrid search, grounded Q&A with citations, and ticket triage.",
        lifespan=lifespan,
    )
    app.state.rag, app.state.triage, app.state.runs = rag, triage, runs
    app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")

    @app.get("/", include_in_schema=False)
    def web_ui() -> FileResponse:
        # The page itself is public; the API calls it makes still need X-API-Key if one is set.
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/favicon.ico", include_in_schema=False)
    def favicon() -> FileResponse:
        # Browsers request this path on their own, whatever the page links to.
        return FileResponse(STATIC_DIR / "favicon.svg", media_type="image/svg+xml")

    def require_key(x_api_key: Annotated[str | None, Header()] = None) -> None:
        if settings.api_key and not (x_api_key and secrets.compare_digest(x_api_key, settings.api_key)):
            raise HTTPException(status_code=401, detail="missing or invalid X-API-Key")

    auth = [Depends(require_key)]

    @app.exception_handler(LLMRefusal)
    def refusal_handler(request: Request, exc: LLMRefusal) -> JSONResponse:
        return JSONResponse(status_code=422, content={"detail": f"the model declined: {exc}"})

    @app.get("/health")
    def health() -> dict[str, Any]:
        with lock:
            docs, chunks = len(rag.retriever.doc_ids()), len(rag.retriever.chunks)
        return {
            "status": "ok",
            "version": __version__,
            "llm": model_name,
            "embedder": embedder_name(rag.retriever.embedder),
            "documents": docs,
            "chunks": chunks,
            "storage": {
                "persistent": store is not None,
                "loaded_from": origin,
                "log_entries": store.log_entries if store else 0,
                "replayed_on_start": store.replayed if store else 0,
            },
        }

    @app.post("/documents", response_model=DocumentOut, status_code=201, dependencies=auth)
    def add_document(doc: DocumentIn) -> DocumentOut:
        with lock:
            if store:  # logged to disk before it is applied
                n, replaced = store.put(doc.doc_id, doc.text, doc.metadata)
            else:
                replaced = rag.delete_doc(doc.doc_id) > 0  # re-posting a doc replaces it
                n = rag.ingest_text(doc.text, doc_id=doc.doc_id, **doc.metadata)
        return DocumentOut(doc_id=doc.doc_id, chunks=n, replaced=bool(replaced))

    @app.get("/documents", dependencies=auth)
    def list_documents() -> dict[str, list[str]]:
        with lock:
            return {"documents": rag.retriever.doc_ids()}

    @app.delete("/documents/{doc_id}", status_code=204, dependencies=auth)
    def delete_document(doc_id: str) -> None:
        with lock:
            removed = store.delete(doc_id) if store else rag.delete_doc(doc_id)
            if not removed:
                raise HTTPException(status_code=404, detail=f"no document '{doc_id}'")

    @app.post("/search", response_model=list[Hit], dependencies=auth)
    def search(body: SearchIn) -> list[Hit]:
        with lock:
            retriever = rag.retriever
            previous, retriever.mode = retriever.mode, body.mode or retriever.mode
            try:
                scored = retriever.retrieve_scored(body.query, k=body.k)
            finally:
                retriever.mode = previous
        return [
            Hit(chunk_id=c.id, doc_id=c.metadata.get("doc_id", c.id), score=round(s, 6), text=c.text)
            for c, s in scored
        ]

    model_name = getattr(llm, "name", None) or getattr(llm, "model", type(llm).__name__)

    def sources_of(chunks: list[Chunk]) -> list[Source]:
        return [
            Source(n=i, chunk_id=c.id, doc_id=c.metadata.get("doc_id", c.id), text=c.text)
            for i, c in enumerate(chunks, 1)
        ]

    @app.post("/ask", response_model=AskOut, dependencies=auth)
    def ask(body: AskIn) -> AskOut:
        history = body.turns()
        query = rag.search_query(body.question, history)  # may call the model: outside the lock
        with lock:  # hold the index lock for retrieval only, not for the LLM calls
            chunks = rag.retrieve(query)
        answer = rag.answer(body.question, chunks, history)
        return AskOut(
            answer=answer.text,
            grounded=answer.grounded,
            cited=answer.cited,
            sources=sources_of(answer.sources),
            model=model_name,
            search_query=query,
        )

    @app.post("/ask/stream", dependencies=auth, response_class=StreamingResponse)
    def ask_stream(body: AskIn) -> StreamingResponse:
        """Server-sent events: ``sources``, then ``token``s (and ``fallback`` if another model
        took over mid-answer), then ``done`` with citations - or ``error``. On an ``error``
        with ``discard_partial: true`` the client must drop the tokens it already showed."""
        history = body.turns()
        query = rag.search_query(body.question, history)
        with lock:
            chunks = rag.retrieve(query)

        def events() -> Iterator[str]:
            yield sse(
                "sources",
                {
                    "model": model_name,
                    "search_query": query,
                    "sources": [s.model_dump() for s in sources_of(chunks)],
                },
            )
            try:
                for event in rag.stream_answer(body.question, chunks, history):
                    if event.type == "text":
                        yield sse("token", {"text": event.data})
                    elif event.type == "fallback":
                        yield sse("fallback", {"model": event.data})
                    elif event.type == "done":
                        answer = event.data
                        yield sse(
                            "done",
                            {"answer": answer.text, "grounded": answer.grounded, "cited": answer.cited},
                        )
            except LLMRefusal as exc:
                yield sse(
                    "error",
                    {"code": "refusal", "detail": f"the model declined: {exc}", "discard_partial": True},
                )
            except Exception:
                # The 200 status is already sent, so errors must travel in-band. Log the
                # details server-side; don't leak internals to the client.
                log.exception("streaming answer failed")
                yield sse(
                    "error",
                    {"code": "internal", "detail": "answer generation failed", "discard_partial": True},
                )

        return StreamingResponse(
            stream_in_thread(events),
            media_type="text/event-stream",
            headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
        )

    def triage_out(run_id: str, run: GraphRun) -> TriageOut:
        st = run.state
        return TriageOut(
            run_id=run_id,
            status="done" if run.finished else "needs_review",
            decision=st["decision"],
            path=run.path,
            action=st.get("action"),
            reply=st.get("reply"),
            issue_title=st.get("issue_title"),
        )

    @app.post("/triage", response_model=TriageOut, dependencies=auth)
    def triage_ticket(body: TicketIn) -> TriageOut:
        run_id = uuid.uuid4().hex
        with lock:
            run = triage.run(Ticket(run_id, body.subject, body.body))
            runs[run_id] = run
            while len(runs) > settings.max_triage_runs:
                runs.popitem(last=False)  # forget the oldest runs; bounded memory
        return triage_out(run_id, run)

    @app.get("/triage/{run_id}", response_model=TriageOut, dependencies=auth)
    def get_triage(run_id: str) -> TriageOut:
        with lock:
            run = runs.get(run_id)
        if run is None:
            raise HTTPException(status_code=404, detail="unknown run_id")
        return triage_out(run_id, run)

    @app.post("/triage/{run_id}/review", response_model=TriageOut, dependencies=auth)
    def review_triage(run_id: str, body: ReviewIn) -> TriageOut:
        with lock:
            run = runs.get(run_id)
            if run is None:
                raise HTTPException(status_code=404, detail="unknown run_id")
            if run.finished:
                raise HTTPException(status_code=409, detail="this run does not need review")
            run = triage.approve(run, body.approved)
            runs[run_id] = run
        return triage_out(run_id, run)

    return app


def main() -> None:
    import uvicorn

    uvicorn.run(
        create_app(),
        host=os.environ.get("AILAB_HOST", "127.0.0.1"),
        port=int(os.environ.get("AILAB_PORT", "8000")),
    )


def __getattr__(name: str):
    # `uvicorn ailab.api.app:app` builds the app lazily from the environment.
    if name == "app":
        return create_app()
    raise AttributeError(name)
