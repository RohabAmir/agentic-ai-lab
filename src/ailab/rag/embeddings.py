"""Embedding models.

``HashingEmbedder`` is a dependency-free baseline (feature hashing over word
unigrams, bigrams and character trigrams). It is not semantic like a neural
embedding model, but it is deterministic, fast and good enough to test the whole
pipeline offline.

``SentenceTransformerEmbedder`` wraps any sentence-transformers model (MiniLM,
BGE, E5, GTE, ...) for real semantic search. Any object with ``dim`` and
``embed(texts)`` works; an optional ``embed_query`` lets models that expect a
query instruction (BGE, E5) embed queries differently from documents.
"""

from __future__ import annotations

import hashlib
import re
from collections.abc import Sequence
from typing import Protocol

import numpy as np

TOKEN = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return TOKEN.findall(text.lower())


class Embedder(Protocol):
    dim: int

    def embed(self, texts: Sequence[str]) -> np.ndarray: ...


def embed_query(embedder: Embedder, query: str) -> np.ndarray:
    """Use the embedder's query-specific encoding when it has one."""
    fn = getattr(embedder, "embed_query", None)
    return fn(query) if fn else embedder.embed([query])[0]


class HashingEmbedder:
    def __init__(self, dim: int = 1024):
        self.dim = dim

    def _bucket(self, feature: str) -> tuple[int, float]:
        h = int.from_bytes(hashlib.blake2b(feature.encode(), digest_size=8).digest(), "little")
        return h % self.dim, (1.0 if (h >> 63) & 1 else -1.0)

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for row, text in enumerate(texts):
            tokens = tokenize(text)
            features = tokens + [f"{a}_{b}" for a, b in zip(tokens, tokens[1:], strict=False)]
            features += [f"#{t[i : i + 3]}" for t in tokens if len(t) > 3 for i in range(len(t) - 2)]
            for f in features:
                idx, sign = self._bucket(f)
                out[row, idx] += sign
            norm = np.linalg.norm(out[row])
            if norm:
                out[row] /= norm
        return out


class SentenceTransformerEmbedder:
    """Neural embeddings via sentence-transformers (``pip install -e ".[neural]"``).

    ``query_prefix`` is prepended to queries only; BGE v1.5 models, for example,
    were trained with "Represent this sentence for searching relevant passages: ".
    Pass ``model`` to inject an already-loaded model (or a test double).
    """

    BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(
        self,
        model_name: str = "sentence-transformers/all-MiniLM-L6-v2",
        query_prefix: str = "",
        batch_size: int = 32,
        model=None,
    ):
        if model is None:
            from sentence_transformers import SentenceTransformer

            model = SentenceTransformer(model_name)
        self.model = model
        self.model_name = model_name
        self.query_prefix = query_prefix
        self.batch_size = batch_size
        # Newer sentence-transformers renamed this method; support both.
        get_dim = getattr(self.model, "get_embedding_dimension", None)
        get_dim = get_dim or self.model.get_sentence_embedding_dimension
        self.dim = int(get_dim())

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        vectors = self.model.encode(
            list(texts), batch_size=self.batch_size, normalize_embeddings=True, convert_to_numpy=True
        )
        return np.asarray(vectors, dtype=np.float32)

    def embed_query(self, query: str) -> np.ndarray:
        return self.embed([self.query_prefix + query])[0]
