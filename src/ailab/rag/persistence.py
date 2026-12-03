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

``DurableStore`` adds a write-ahead *change log* on top, so a change costs one appended line
instead of a whole snapshot::

      snap-<time>-<id>.log.jsonl   one JSON line per change since that snapshot

Every line is ``{"seq", "op", ..., "crc"}``: a CRC32 of the rest of the line. It is written
and fsync'd *before* the change is applied. On startup the snapshot is loaded and the log
replayed. A torn last line (a crash mid-append) is dropped, since that change was never
applied or acknowledged; a bad line anywhere else is corruption and stops the load. When
the log grows past ``compact_every`` entries a new snapshot is written and its log starts
empty.
"""

from __future__ import annotations

import json
import os
import shutil
import time
import uuid
import zlib
from pathlib import Path
from typing import Any, Literal

from ailab.vectordb import VectorStore

from .chunking import Chunk
from .pipeline import RAGPipeline
from .retriever import BM25

FORMAT_VERSION = 1
CURRENT = "CURRENT"


def log_name(snapshot: str) -> str:
    """Each snapshot has its own change log, so compacting starts a fresh one."""
    return f"{snapshot}.log.jsonl"


def current_snapshot(data_dir: str | Path) -> str | None:
    pointer = Path(data_dir) / CURRENT
    return pointer.read_text(encoding="utf-8").strip() if pointer.exists() else None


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
        if old.is_dir() and old != snap:  # "snap-*" also matches the change-log files
            shutil.rmtree(old, ignore_errors=True)
    for old in data_dir.glob("*.log.jsonl"):  # change logs of snapshots that are gone
        if old.name != log_name(snap.name):
            old.unlink(missing_ok=True)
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
    retriever.reindex_docs()
    rag.documents = {d["doc_id"]: {"text": d["text"], "metadata": d.get("metadata", {})} for d in documents}
    return "snapshot"


# --- write-ahead change log -----------------------------------------------------------


def _encode(entry: dict) -> str:
    body = json.dumps(entry, ensure_ascii=False, sort_keys=True)
    return json.dumps({**entry, "crc": zlib.crc32(body.encode("utf-8"))}, ensure_ascii=False) + "\n"


def _decode(line: str) -> dict | None:
    """The entry, or None if the line is torn or its checksum doesn't match."""
    try:
        entry = json.loads(line)
        crc = entry.pop("crc")
    except (ValueError, KeyError, AttributeError):
        return None
    body = json.dumps(entry, ensure_ascii=False, sort_keys=True)
    return entry if zlib.crc32(body.encode("utf-8")) == crc else None


class DurableStore:
    """A pipeline's documents on disk: a snapshot plus an append-only change log.

    Use ``put`` and ``delete`` instead of ``rag.ingest_text`` / ``rag.delete_doc`` so every
    change is logged before it is applied. Not thread-safe on its own; the API calls it
    under its index lock."""

    def __init__(self, rag: RAGPipeline, data_dir: str | Path, compact_every: int = 200):
        if compact_every < 1:
            raise ValueError("compact_every must be at least 1")
        self.rag = rag
        self.data_dir = Path(data_dir)
        self.compact_every = compact_every
        self.log_entries = 0  # changes in the current log
        self.replayed = 0  # changes replayed from the log at open()
        self._seq = 0
        self._log = None

    # -- opening ------------------------------------------------------------------
    def open(self) -> Literal["snapshot", "rebuilt"] | None:
        """Load the snapshot and replay its log. ``None`` if nothing has been saved yet
        (call ``checkpoint()`` once the pipeline holds its initial documents)."""
        origin = load(self.rag, self.data_dir)
        if origin is None:
            return None
        snap = current_snapshot(self.data_dir)
        self.replayed = self._replay(self.data_dir / log_name(snap))
        if origin == "rebuilt" or self.replayed >= self.compact_every:
            self.checkpoint()  # cache the rebuilt index / fold a long log into a snapshot
        else:
            self._open_log(snap)
        return origin

    def _replay(self, path: Path) -> int:
        if not path.exists():
            return 0
        lines = path.read_text(encoding="utf-8").splitlines()
        applied = 0
        for i, line in enumerate(lines):
            entry = _decode(line)
            if entry is None:
                if i == len(lines) - 1:
                    break  # torn final write: never applied or acknowledged, safe to drop
                raise PersistenceError(f"corrupt change log {path.name}, line {i + 1}")
            self._apply(entry)
            self._seq = entry["seq"]
            applied += 1
        self.log_entries = applied
        return applied

    # -- changes ------------------------------------------------------------------
    def put(self, doc_id: str, text: str, metadata: dict | None = None) -> tuple[int, bool]:
        """Add or replace a document. Returns (chunks indexed, whether it replaced one)."""
        entry = {"op": "put", "doc_id": doc_id, "text": text, "metadata": dict(metadata or {})}
        self._append(entry)
        result = self._apply(entry)
        self.maybe_compact()
        return result

    def delete(self, doc_id: str) -> int:
        """Remove a document. Returns how many chunks were removed (0: nothing logged)."""
        if doc_id not in self.rag.documents:
            return 0
        entry = {"op": "delete", "doc_id": doc_id}
        self._append(entry)
        result = self._apply(entry)
        self.maybe_compact()
        return result

    def _apply(self, entry: dict):
        if entry["op"] == "put":
            replaced = self.rag.delete_doc(entry["doc_id"]) > 0
            n = self.rag.ingest_text(entry["text"], doc_id=entry["doc_id"], **entry["metadata"])
            return n, replaced
        if entry["op"] == "delete":
            return self.rag.delete_doc(entry["doc_id"])
        raise PersistenceError(f"unknown change-log operation {entry['op']!r}")

    def _append(self, entry: dict) -> None:
        if self._log is None:
            self.checkpoint()  # first change ever: write the base snapshot
        self._seq += 1
        self._log.write(_encode({"seq": self._seq, **entry}))
        self._log.flush()
        os.fsync(self._log.fileno())  # durable before the change is applied
        self.log_entries += 1

    # -- snapshots ----------------------------------------------------------------
    def checkpoint(self) -> Path:
        """Write a full snapshot and start an empty log (compaction)."""
        self.close()
        snap = save(self.rag, self.data_dir)
        self.log_entries = 0
        self._open_log(snap.name)
        return snap

    def maybe_compact(self) -> bool:
        """Compact if the log has reached ``compact_every`` entries."""
        if self.log_entries >= self.compact_every:
            self.checkpoint()
            return True
        return False

    def _open_log(self, snapshot: str) -> None:
        self.close()
        self._log = open(self.data_dir / log_name(snapshot), "a", encoding="utf-8")  # noqa: SIM115

    def close(self) -> None:
        if self._log is not None:
            self._log.close()
            self._log = None
