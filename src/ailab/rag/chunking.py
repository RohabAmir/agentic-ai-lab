"""Recursive, structure-aware text chunking with overlap.

Tries to split on the largest natural boundary first (paragraphs, then lines,
then sentences, then words) so chunks stay semantically coherent, and carries
``overlap`` characters between neighbouring chunks so facts that straddle a
boundary are not lost.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any

SEPARATORS = ["\n\n", "\n", r"(?<=[.!?])\s+", " "]


@dataclass
class Chunk:
    id: str
    text: str
    metadata: dict[str, Any] = field(default_factory=dict)


def _split(text: str, size: int, seps: list[str]) -> list[str]:
    if len(text) <= size:
        return [text]
    if not seps:
        return [text[i : i + size] for i in range(0, len(text), size)]
    sep, rest = seps[0], seps[1:]
    parts = [p for p in re.split(sep if sep.startswith("(?") else re.escape(sep), text) if p.strip()]
    if len(parts) == 1:
        return _split(text, size, rest)
    joiner = " " if sep.startswith("(?") else sep
    pieces: list[str] = []
    current = ""
    for part in parts:
        candidate = f"{current}{joiner}{part}" if current else part
        if len(candidate) <= size:
            current = candidate
            continue
        if current:
            pieces.append(current)
        if len(part) > size:
            pieces.extend(_split(part, size, rest))
            current = ""
        else:
            current = part
    if current:
        pieces.append(current)
    return pieces


def chunk_text(
    text: str,
    *,
    size: int = 800,
    overlap: int = 100,
    doc_id: str = "doc",
    metadata: dict[str, Any] | None = None,
) -> list[Chunk]:
    if overlap >= size:
        raise ValueError("overlap must be smaller than size")
    pieces = _split(text.strip(), size - overlap, SEPARATORS)
    chunks = []
    for i, piece in enumerate(pieces):
        if i > 0 and overlap:
            tail = pieces[i - 1][-overlap:]
            # Start the overlap at a word boundary when possible.
            space = tail.find(" ")
            tail = tail[space + 1 :] if 0 <= space < len(tail) - 1 else tail
            piece = f"{tail} {piece}"
        meta = {**(metadata or {}), "doc_id": doc_id, "chunk": i}
        chunks.append(Chunk(id=f"{doc_id}#{i}", text=piece.strip(), metadata=meta))
    return chunks
