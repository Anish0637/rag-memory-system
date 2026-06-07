"""OpenAI embedding wrapper with caching."""
from __future__ import annotations

import os
import functools
import hashlib

from openai import OpenAI

_client    = None
_MODEL     = os.getenv("EMBED_MODEL", "text-embedding-3-small")
_DIM       = 1536   # text-embedding-3-small output dimension


def _get_client() -> OpenAI:
    global _client
    if _client is None:
        _client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    return _client


@functools.lru_cache(maxsize=2048)
def embed_cached(text: str) -> tuple[float, ...]:
    """LRU-cached embedding. Returns tuple (hashable for lru_cache)."""
    resp = _get_client().embeddings.create(input=text.strip(), model=_MODEL)
    return tuple(resp.data[0].embedding)


def embed(text: str) -> list[float]:
    return list(embed_cached(text.strip()))


def embed_batch(texts: list[str]) -> list[list[float]]:
    """Embed a list of texts in one API call."""
    resp = _get_client().embeddings.create(
        input=[t.strip() for t in texts],
        model=_MODEL,
    )
    return [item.embedding for item in resp.data]
