"""
Memory Manager — the core component from the Oracle article.

Owns two retrieval paths:
  Path A — Known-scope lookup (policy + preferences): exhaustive, exact-match, every turn
  Path B — Semantic discovery (facts + episodes): hybrid lexical + vector, ranked

Also owns:
  - write_trace()   — append to trace_memory
  - store_episode() — promote completed tasks
  - retention sweep — delete expired records
"""
from __future__ import annotations

import json
import sqlite3
import time
import uuid
from typing import Optional

from memory.types import EpisodicMemory, PolicyMemory, PreferenceMemory, TraceEvent
from memory.promotion import promote, PromotionCandidate


class MemoryManager:
    def __init__(self, db: sqlite3.Connection, embedder=None):
        self._db       = db
        self._embedder = embedder   # injected to avoid circular import

    # ── Path A: Known-scope lookup (every turn) ───────────────
    def get_scope_context(self, tenant_id: str, user_id: str) -> dict:
        """
        Exhaustive exact-match fetch of ALL policies + preferences
        that apply to this tenant/user. Runs on every turn.
        No ranking, no top-k cutoff.
        """
        policies = self._db.execute(
            """SELECT policy_key, policy_value FROM policy_memory
                WHERE tenant_id = ?
                  AND (effective_until IS NULL OR effective_until > datetime('now'))
                ORDER BY policy_key""",
            (tenant_id,),
        ).fetchall()

        prefs = self._db.execute(
            """SELECT pref_key, pref_value FROM preference_memory
                WHERE tenant_id = ? AND user_id = ?
                ORDER BY pref_key""",
            (tenant_id, user_id),
        ).fetchall()

        return {
            "policies":    {r["policy_key"]: json.loads(r["policy_value"]) for r in policies},
            "preferences": {r["pref_key"]:   _maybe_json(r["pref_value"]) for r in prefs},
        }

    # ── Path B: Semantic discovery ────────────────────────────
    def retrieve_facts(
        self,
        query: str,
        tenant_id: str,
        user_id:   Optional[str] = None,
        top_k:     int = 5,
    ) -> list[dict]:
        """
        Hybrid retrieval: BM25 lexical + cosine vector, fused.
        Scope filter ALWAYS runs before ranking (article's hard rule).
        """
        from rag.retriever import hybrid_retrieve
        return hybrid_retrieve(self._db, query, tenant_id, user_id, top_k)

    def retrieve_episodes(
        self,
        query: str,
        tenant_id: str,
        user_id:   Optional[str] = None,
        task_type: Optional[str] = None,
        top_k:     int = 3,
    ) -> list[dict]:
        from rag.retriever import hybrid_retrieve_episodes
        return hybrid_retrieve_episodes(self._db, query, tenant_id, user_id, task_type, top_k)

    # ── Trace write ───────────────────────────────────────────
    def write_trace(self, event: TraceEvent) -> None:
        self._db.execute(
            """INSERT INTO trace_memory
                 (run_id,tenant_id,user_id,turn_index,event_type,payload,token_cost,latency_ms)
               VALUES(?,?,?,?,?,?,?,?)""",
            (event.run_id, event.tenant_id, event.user_id, event.turn_index,
             event.event_type, json.dumps(event.payload),
             event.token_cost, event.latency_ms),
        )
        self._db.commit()

    def get_trace(self, run_id: str) -> list[dict]:
        rows = self._db.execute(
            "SELECT * FROM trace_memory WHERE run_id=? ORDER BY turn_index ASC",
            (run_id,),
        ).fetchall()
        return [dict(r) for r in rows]

    # ── Promotion ──────────────────────────────────────────────
    def promote(self, candidate: PromotionCandidate):
        return promote(self._db, candidate)

    # ── Episode store ─────────────────────────────────────────
    def store_episode(self, ep: EpisodicMemory, embedding: list[float] | None = None) -> str:
        emb_json = json.dumps(embedding) if embedding else None
        self._db.execute(
            """INSERT INTO episodic_memory
                 (tenant_id,user_id,task_type,title,summary,outcome,key_steps,
                  embedding,source_run_id)
               VALUES(?,?,?,?,?,?,?,?,?)""",
            (ep.tenant_id, ep.user_id, ep.task_type, ep.title, ep.summary,
             ep.outcome, json.dumps(ep.key_steps), emb_json, ep.source_run_id),
        )
        self._db.commit()
        row = self._db.execute(
            "SELECT episode_id FROM episodic_memory WHERE source_run_id=? ORDER BY completed_at DESC LIMIT 1",
            (ep.source_run_id,),
        ).fetchone()
        return row["episode_id"]

    # ── Policy + Preference helpers ───────────────────────────
    def upsert_policy(self, p: PolicyMemory) -> None:
        self._db.execute(
            """INSERT INTO policy_memory(tenant_id,policy_type,policy_key,policy_value,created_by)
               VALUES(?,?,?,?,?)
               ON CONFLICT(tenant_id,policy_key,version) DO UPDATE SET
                 policy_value=excluded.policy_value,
                 effective_from=datetime('now')""",
            (p.tenant_id, p.policy_type.value, p.policy_key,
             json.dumps(p.policy_value), p.created_by),
        )
        self._db.commit()

    def upsert_preference(self, pref: PreferenceMemory) -> None:
        val = json.dumps(pref.pref_value) if not isinstance(pref.pref_value, str) else pref.pref_value
        self._db.execute(
            """INSERT INTO preference_memory(tenant_id,user_id,pref_key,pref_value,source,confidence)
               VALUES(?,?,?,?,?,?)
               ON CONFLICT(tenant_id,user_id,pref_key) DO UPDATE SET
                 pref_value=excluded.pref_value,
                 confidence=excluded.confidence,
                 updated_at=datetime('now')""",
            (pref.tenant_id, pref.user_id, pref.pref_key, val, pref.source,
             pref.confidence),
        )
        self._db.commit()

    # ── Retention sweep ───────────────────────────────────────
    def sweep_expired(self) -> dict:
        """Delete expired records. Run as a nightly job."""
        c1 = self._db.execute(
            "DELETE FROM fact_memory WHERE expires_at IS NOT NULL AND expires_at < datetime('now')"
        ).rowcount
        c2 = self._db.execute(
            "DELETE FROM episodic_memory WHERE completed_at < datetime('now','-180 days')"
        ).rowcount
        c3 = self._db.execute(
            "DELETE FROM trace_memory WHERE created_at < datetime('now','-90 days')"
        ).rowcount
        self._db.commit()
        return {"facts_expired": c1, "episodes_expired": c2, "traces_expired": c3}


def _maybe_json(val: str):
    try:
        return json.loads(val)
    except Exception:
        return val
