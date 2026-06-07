"""
Promotion Gate — Step 4 from the Oracle article.

Before anything writes to durable memory it passes through here:
  1. Validate type-specific rules
  2. Dedup by content_hash + scope
  3. Assign status from scope + type (never from caller)
  4. Write with provenance attached
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
from datetime import datetime

from memory.types import (
    MemoryStatus,
    PromotionCandidate,
    PromotionResult,
)

# Thresholds from the article
_PREF_CONFIDENCE_FLOOR  = 0.5
_FACT_CONFIDENCE_FLOOR  = 0.7


def _hash(content: str, tenant_id: str, user_id: str | None) -> str:
    key = f"{tenant_id}:{user_id or ''}:{content.strip().lower()}"
    return hashlib.sha256(key.encode()).hexdigest()


def _compute_status(candidate: PromotionCandidate) -> MemoryStatus:
    """
    Status is computed from scope + type — never accepted from the caller.
    Rule from article:
      - User-scoped facts and preferences → active
      - Tenant-scoped facts → provisional (require confirmation)
      - Episodes → active (distilled after task completion)
    """
    if candidate.type == "episodic":
        return MemoryStatus.ACTIVE
    if candidate.type == "preference":
        return MemoryStatus.ACTIVE
    # fact: tenant-scoped → provisional, user-scoped → active
    if candidate.user_id is None:
        return MemoryStatus.PROVISIONAL
    return MemoryStatus.ACTIVE


def promote(db: sqlite3.Connection, candidate: PromotionCandidate) -> PromotionResult:
    """Run the full promotion gate for one candidate."""

    # ── type-specific validation ──────────────────────────────
    if candidate.type == "preference":
        if not candidate.pref_key:
            return PromotionResult(outcome="rejected", reason="pref_key required for preference")
        if candidate.confidence < _PREF_CONFIDENCE_FLOOR:
            return PromotionResult(outcome="rejected",
                                   reason=f"confidence {candidate.confidence} < floor {_PREF_CONFIDENCE_FLOOR}")
        return _promote_preference(db, candidate)

    if candidate.type == "fact":
        if not candidate.source_run_id:
            return PromotionResult(outcome="rejected", reason="source_run_id required for fact")
        if candidate.confidence < _FACT_CONFIDENCE_FLOOR:
            return PromotionResult(outcome="rejected",
                                   reason=f"confidence {candidate.confidence} < floor {_FACT_CONFIDENCE_FLOOR}")
        return _promote_fact(db, candidate)

    if candidate.type == "episodic":
        return _promote_episodic(db, candidate)

    return PromotionResult(outcome="rejected", reason=f"Unknown type: {candidate.type}")


def _promote_preference(db: sqlite3.Connection, c: PromotionCandidate) -> PromotionResult:
    existing = db.execute(
        "SELECT pref_id FROM preference_memory WHERE tenant_id=? AND user_id=? AND pref_key=?",
        (c.tenant_id, c.user_id or "", c.pref_key),
    ).fetchone()

    val = json.dumps(c.pref_value) if not isinstance(c.pref_value, str) else c.pref_value

    if existing:
        db.execute(
            "UPDATE preference_memory SET pref_value=?, confidence=?, updated_at=? "
            "WHERE tenant_id=? AND user_id=? AND pref_key=?",
            (val, c.confidence, datetime.utcnow().isoformat(),
             c.tenant_id, c.user_id or "", c.pref_key),
        )
        db.commit()
        return PromotionResult(outcome="deduplicated", id=existing["pref_id"])

    db.execute(
        "INSERT INTO preference_memory(tenant_id,user_id,pref_key,pref_value,source,confidence) "
        "VALUES(?,?,?,?,?,?)",
        (c.tenant_id, c.user_id or "", c.pref_key, val,
         c.metadata.get("source", "inferred") if c.metadata else "inferred",
         c.confidence),
    )
    db.commit()
    row = db.execute(
        "SELECT pref_id FROM preference_memory WHERE tenant_id=? AND user_id=? AND pref_key=?",
        (c.tenant_id, c.user_id or "", c.pref_key),
    ).fetchone()
    return PromotionResult(outcome="written", id=row["pref_id"] if row else None)


def _promote_fact(db: sqlite3.Connection, c: PromotionCandidate) -> PromotionResult:
    content_hash = _hash(c.content, c.tenant_id, c.user_id)

    # Dedup: same hash + scope → already stored
    existing = db.execute(
        "SELECT fact_id FROM fact_memory WHERE content_hash=? AND tenant_id=? AND (user_id=? OR user_id IS NULL)",
        (content_hash, c.tenant_id, c.user_id),
    ).fetchone()
    if existing:
        return PromotionResult(outcome="deduplicated", id=existing["fact_id"])

    status = _compute_status(c)
    meta   = json.dumps(c.metadata) if c.metadata else None

    db.execute(
        """INSERT INTO fact_memory
             (tenant_id,user_id,subject,predicate,content,content_hash,
              metadata,status,source_run_id,confidence)
           VALUES(?,?,?,?,?,?,?,?,?,?)""",
        (c.tenant_id, c.user_id, c.subject or "general", c.predicate or "extracted",
         c.content, content_hash, meta, status.value, c.source_run_id, c.confidence),
    )
    db.commit()

    row = db.execute(
        "SELECT fact_id FROM fact_memory WHERE content_hash=? AND tenant_id=?",
        (content_hash, c.tenant_id),
    ).fetchone()
    return PromotionResult(outcome="written", id=row["fact_id"] if row else None)


def _promote_episodic(db: sqlite3.Connection, c: PromotionCandidate) -> PromotionResult:
    meta = c.metadata or {}
    db.execute(
        """INSERT INTO episodic_memory
             (tenant_id,user_id,task_type,title,summary,outcome,key_steps,source_run_id)
           VALUES(?,?,?,?,?,?,?,?)""",
        (c.tenant_id, c.user_id,
         meta.get("task_type", "general"),
         meta.get("title", "Untitled"),
         c.content,
         meta.get("outcome", "resolved"),
         json.dumps(meta.get("key_steps", [])),
         c.source_run_id),
    )
    db.commit()
    row = db.execute(
        "SELECT episode_id FROM episodic_memory WHERE source_run_id=? AND tenant_id=? ORDER BY completed_at DESC LIMIT 1",
        (c.source_run_id, c.tenant_id),
    ).fetchone()
    return PromotionResult(outcome="written", id=row["episode_id"] if row else None)


def supersede_fact(db: sqlite3.Connection, old_fact_id: str,
                   new_content: str, source_run_id: str,
                   tenant_id: str, user_id: str | None = None) -> PromotionResult:
    """Replace an existing fact atomically."""
    candidate = PromotionCandidate(
        type="fact", content=new_content,
        source_run_id=source_run_id, tenant_id=tenant_id,
        user_id=user_id, confidence=0.9,
    )
    result = _promote_fact(db, candidate)

    if result.outcome == "written" and result.id:
        db.execute(
            "UPDATE fact_memory SET superseded_by=?, status=? WHERE fact_id=?",
            (result.id, MemoryStatus.REVOKED.value, old_fact_id),
        )
        db.commit()
        return PromotionResult(outcome="superseded", id=result.id,
                               reason=f"superseded:{old_fact_id}")
    return result


def gdpr_erase(db: sqlite3.Connection, tenant_id: str, user_id: str) -> None:
    """
    GDPR right-to-forget: atomic cascade across all stores.
    Tombstones facts + episodes; hard-deletes preferences + traces.
    """
    now = datetime.utcnow().isoformat()
    db.execute(
        "UPDATE fact_memory SET content='[erased]',content_hash='erased',"
        "embedding=NULL,status='revoked' WHERE user_id=? AND tenant_id=?",
        (user_id, tenant_id),
    )
    db.execute(
        "UPDATE episodic_memory SET summary='[erased]',embedding=NULL,"
        "status='revoked' WHERE user_id=? AND tenant_id=?",
        (user_id, tenant_id),
    )
    db.execute("DELETE FROM preference_memory WHERE user_id=? AND tenant_id=?",
               (user_id, tenant_id))
    db.execute("DELETE FROM trace_memory WHERE user_id=? AND tenant_id=?",
               (user_id, tenant_id))
    db.execute(
        "INSERT INTO deletion_events(tenant_id,user_id,scope,reason) VALUES(?,?,?,?)",
        (tenant_id, user_id, "all", "gdpr_erasure"),
    )
    db.commit()
