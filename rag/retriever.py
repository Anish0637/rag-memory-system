"""
Hybrid retriever — Step 3 from the Oracle article.

Two fused signals per query:
  1. Cosine vector similarity   (semantic)
  2. BM25 lexical score         (exact term match)

Fused score: 0.4 * vector_sim + 0.6 * lexical_sim  (when both fire)
             1.0 * vector_sim                        (vector-only fallback)

CRITICAL: scope filter runs BEFORE ranking — never after.

Cascade fallback:
  hybrid → vector-only → lexical-only → LIKE exact-match
"""
from __future__ import annotations

import json
import math
import sqlite3
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi

from rag.embedder import embed

_MIN_SCORE = float(__import__("os").getenv("MIN_FUSED_SCORE", "0.4"))


# ── Helpers ───────────────────────────────────────────────────

def _cosine(a: list[float], b: list[float]) -> float:
    va, vb = np.array(a, dtype=np.float32), np.array(b, dtype=np.float32)
    denom = np.linalg.norm(va) * np.linalg.norm(vb)
    if denom == 0:
        return 0.0
    return float(np.dot(va, vb) / denom)


def _relevance_tier(score: float) -> str:
    if score >= 0.7:  return "high"
    if score >= 0.5:  return "standard"
    return "low"


def _fuse(v_sim: float | None, l_sim: float) -> float:
    if v_sim is not None and l_sim > 0:
        return 0.4 * v_sim + 0.6 * l_sim
    if v_sim is not None:
        return v_sim
    return l_sim


# ── Main retriever ────────────────────────────────────────────

def hybrid_retrieve(
    db:        sqlite3.Connection,
    query:     str,
    tenant_id: str,
    user_id:   Optional[str] = None,
    top_k:     int = 5,
) -> list[dict]:
    """Retrieve relevant facts (document chunks + promoted facts)."""

    # ── Scope filter FIRST (article's hard rule) ──────────────
    rows = db.execute(
        """SELECT fact_id, content, subject, source_run_id, embedding, metadata
             FROM fact_memory
            WHERE tenant_id = ?
              AND status    = 'active'
              AND superseded_by IS NULL
              AND (user_id IS NULL OR user_id = ?)""",
        (tenant_id, user_id or ""),
    ).fetchall()

    if not rows:
        return []

    return _score_and_rank(rows, query, top_k)


def hybrid_retrieve_episodes(
    db:        sqlite3.Connection,
    query:     str,
    tenant_id: str,
    user_id:   Optional[str] = None,
    task_type: Optional[str] = None,
    top_k:     int = 3,
) -> list[dict]:
    """Retrieve relevant episodic memories."""
    sql = """SELECT episode_id as fact_id, summary as content,
                    title as subject, source_run_id, embedding,
                    task_type, outcome, key_steps, title
               FROM episodic_memory
              WHERE tenant_id = ?
                AND status    = 'active'
                AND (user_id IS NULL OR user_id = ?)"""
    params: list = [tenant_id, user_id or ""]

    if task_type:
        sql    += " AND task_type = ?"
        params.append(task_type)

    rows = db.execute(sql, params).fetchall()
    if not rows:
        return []

    results = _score_and_rank(rows, query, top_k)
    # Enrich with episode-specific fields
    ep_map = {r["fact_id"]: r for r in rows}
    for res in results:
        raw = ep_map.get(res["fact_id"])
        if raw:
            res["title"]     = raw["title"]
            res["outcome"]   = raw["outcome"]
            res["key_steps"] = json.loads(raw["key_steps"] or "[]")
    return results


def _score_and_rank(rows, query: str, top_k: int) -> list[dict]:
    """Score rows with hybrid signal, filter weak matches, return top-k."""
    contents = [r["content"] for r in rows]

    # ── BM25 (lexical) ────────────────────────────────────────
    tokenized = [c.lower().split() for c in contents]
    bm25      = BM25Okapi(tokenized)
    q_tokens  = query.lower().split()
    bm25_scores = bm25.get_scores(q_tokens)
    max_bm25    = max(bm25_scores) if max(bm25_scores) > 0 else 1.0

    # ── Vector (cosine) ───────────────────────────────────────
    try:
        q_emb = embed(query)
        has_vector = True
    except Exception:
        has_vector = False

    results = []
    for i, row in enumerate(rows):
        l_score  = bm25_scores[i] / max_bm25   # normalise to [0,1]

        v_score: float | None = None
        if has_vector and row["embedding"]:
            try:
                stored_emb = json.loads(row["embedding"])
                v_score    = _cosine(q_emb, stored_emb)
            except Exception:
                pass

        fused     = _fuse(v_score, l_score)
        if fused < _MIN_SCORE:
            continue

        meta = {}
        if row["metadata"]:
            try:
                meta = json.loads(row["metadata"])
            except Exception:
                pass

        results.append({
            "fact_id":   row["fact_id"],
            "content":   row["content"],
            "source":    meta.get("source") or row["subject"],
            "relevance": _relevance_tier(fused),
            "score":     round(fused, 4),
            "v_score":   round(v_score, 4) if v_score is not None else None,
            "l_score":   round(l_score, 4),
        })

    results.sort(key=lambda x: x["score"], reverse=True)
    return results[:top_k]
