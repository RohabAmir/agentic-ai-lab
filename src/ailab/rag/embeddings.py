"""Embedding models.

``HashingEmbedder`` is a dependency-free baseline (feature hashing over word
unigrams, bigrams and character trigrams). It is not semantic like a neural
embedding model, but it is deterministic, fast and good enough to test the whole
pipeline offline. Any object with ``dim`` and ``embed(texts)`` can replace it,
for example a sentence-transformers or Voyage AI model.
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
