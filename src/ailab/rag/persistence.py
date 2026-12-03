"""Saving and loading a RAG pipeline's index across restarts.

Layout of a data directory::

    data_dir/
      CURRENT                 name of the live snapshot (replaced atomically)
      snap-<time>-<id>/
        manifest.json         format version, fingerprint, counts
        documents.jsonl       source of truth: doc_id, text, metadata
        chunks.jsonl          derived: chunk id, text, metadata
        vectors/              derived: VectorStore.save()

Two ideas:

* **Documents are the source of truth; the index is a cache.** The vectors are tagged with a
  *fingerprint* (embedder, dimension, chunk size, overlap). If the server starts with
  different settings, the cache is ignored and the index is rebuilt from the documents,
  instead of mixing vectors from two embedding models.
* **Crash-safe writes.** Each save goes to a new snapshot directory; only when it is fully
  written does ``CURRENT`` switch to it, via an atomic rename. A crash mid-save leaves the
  previous snapshot live. Old snapshots are then removed.

A whole snapshot is rewritten on every save, which is fine for thousands of documents. A
large corpus would want an append-only log instead.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
from pathlib import Path
from typing import Any, Literal

from ailab.vectordb import VectorStore

from .chunking import Chunk
from .pipeline import RAGPipeline
from .retriever import BM25

FORMAT_VERSION = 1
CURRENT = "CURRENT"


class PersistenceError(RuntimeError):
    """The data directory exists but can't be read. Raised instead of starting empty,
    because the next save would then overwrite the documents that are still on disk."""


def fingerprint(rag: RAGPipeline) -> dict[str, Any]:
    embedder = rag.retriever.embedder
    return {
        "embedder": getattr(embedder, "model_name", type(embedder).__name__),
        "dim": int(embedder.dim),
        "chunk_size": rag.chunk_size,
        "overlap": rag.overlap,
    }


def _write_jsonl(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


def _read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def save(rag: RAGPipeline, data_dir: str | Path) -> Path:
    """Write a new snapshot and make it current. Returns the snapshot directory."""
    data_dir = Path(data_dir)
    data_dir.mkdir(parents=True, exist_ok=True)
    snap = data_dir / f"snap-{time.time_ns()}-{uuid.uuid4().hex[:8]}"
    snap.mkdir()

    retriever = rag.retriever
    docs = [{"doc_id": d, **v} for d, v in sorted(rag.documents.items())]
    chunks = [{"id": c.id, "text": c.text, "metadata": c.metadata} for c in retriever.chunks.values()]
    _write_jsonl(snap / "documents.jsonl", docs)
    _write_jsonl(snap / "chunks.jsonl", chunks)
    retriever.store.save(snap / "vectors")
    manifest = {
        "format_version": FORMAT_VERSION,
        "fingerprint": fingerprint(rag),
        "documents": len(docs),
        "chunks": len(chunks),
        "created": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
    }
    (snap / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")

    pointer = data_dir / f"{CURRENT}.tmp"
    pointer.write_text(snap.name, encoding="utf-8")
    os.replace(pointer, data_dir / CURRENT)  # the commit point

    for old in data_dir.glob("snap-*"):
        if old != snap:
            shutil.rmtree(old, ignore_errors=True)
    return snap


def load(rag: RAGPipeline, data_dir: str | Path) -> Literal["snapshot", "rebuilt"] | None:
    """Fill an empty pipeline from ``data_dir``.

    Returns ``None`` if nothing has been saved yet, ``"snapshot"`` if the saved index was
    loaded as is, or ``"rebuilt"`` if the settings changed and the index was rebuilt from the
    saved documents (call ``save`` afterwards to cache the new index)."""
    data_dir = Path(data_dir)
    pointer = data_dir / CURRENT
    if not pointer.exists():
        return None
    if rag.documents or rag.retriever.chunks:
        raise ValueError("load() expects an empty pipeline")
    try:
        snap = data_dir / pointer.read_text(encoding="utf-8").strip()
        manifest = json.loads((snap / "manifest.json").read_text(encoding="utf-8"))
        if manifest.get("format_version") != FORMAT_VERSION:
            raise PersistenceError(f"unsupported format version {manifest.get('format_version')!r}")
        documents = _read_jsonl(snap / "documents.jsonl")
        if len(documents) != manifest["documents"]:
            raise PersistenceError("documents.jsonl does not match the manifest")
    except PersistenceError:
        raise
    except (OSError, ValueError, KeyError) as exc:
        raise PersistenceError(f"cannot read the index in {data_dir}: {exc}") from exc

    if manifest["fingerprint"] != fingerprint(rag):
        for d in documents:
            rag.ingest_text(d["text"], doc_id=d["doc_id"], **d.get("metadata", {}))
        return "rebuilt"

    try:
        chunk_rows = _read_jsonl(snap / "chunks.jsonl")
        store = VectorStore.load(snap / "vectors")
    except (OSError, ValueError, KeyError) as exc:
        raise PersistenceError(f"cannot read the index in {data_dir}: {exc}") from exc
    if len(chunk_rows) != manifest["chunks"] or len(store) != len(chunk_rows):
        raise PersistenceError("chunks and vectors do not match the manifest")
    chunks = [Chunk(r["id"], r["text"], r["metadata"]) for r in chunk_rows]
    if {c.id for c in chunks} != set(store.ids):
        raise PersistenceError("chunk ids and vector ids differ")

    retriever = rag.retriever
    retriever.store = store
    retriever.bm25 = BM25()  # cheap to rebuild from text, so it isn't stored
    retriever.bm25.add([c.id for c in chunks], [c.text for c in chunks])
    retriever.chunks = {c.id: c for c in chunks}
    rag.documents = {d["doc_id"]: {"text": d["text"], "metadata": d.get("metadata", {})} for d in documents}
    return "snapshot"
