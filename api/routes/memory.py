"""Memory CRUD endpoints: policy, preference, episode, erase."""
from __future__ import annotations

import sqlite3
from fastapi import APIRouter, Depends, HTTPException

from api.models import (
    MemoryWriteRequest, PolicyUpsertRequest,
    PreferenceUpsertRequest, EpisodeRequest, EraseRequest,
)
from db.connection import get_db
from memory.manager   import MemoryManager
from memory.promotion import gdpr_erase
from memory.types     import (
    PolicyMemory, PolicyType, PreferenceMemory,
    EpisodicMemory, PromotionCandidate,
)

router = APIRouter(prefix="/api/memory")


# ── Policy ────────────────────────────────────────────────────
@router.post("/policy")
def upsert_policy(req: PolicyUpsertRequest, db: sqlite3.Connection = Depends(get_db)):
    mm = MemoryManager(db)
    mm.upsert_policy(PolicyMemory(
        tenant_id=req.tenant_id,
        policy_type=PolicyType(req.policy_type),
        policy_key=req.policy_key,
        policy_value=req.policy_value,
        created_by=req.created_by,
    ))
    return {"ok": True, "policy_key": req.policy_key}


@router.get("/policy/{tenant_id}")
def list_policies(tenant_id: str, db: sqlite3.Connection = Depends(get_db)):
    rows = db.execute(
        "SELECT * FROM policy_memory WHERE tenant_id=? ORDER BY policy_key",
        (tenant_id,),
    ).fetchall()
    return {"policies": [dict(r) for r in rows]}


# ── Preference ────────────────────────────────────────────────
@router.post("/preference")
def upsert_preference(req: PreferenceUpsertRequest, db: sqlite3.Connection = Depends(get_db)):
    mm = MemoryManager(db)
    mm.upsert_preference(PreferenceMemory(
        tenant_id=req.tenant_id, user_id=req.user_id,
        pref_key=req.pref_key, pref_value=req.pref_value,
        source=req.source, confidence=req.confidence,
    ))
    return {"ok": True, "pref_key": req.pref_key}


@router.get("/preference/{tenant_id}/{user_id}")
def list_preferences(tenant_id: str, user_id: str, db: sqlite3.Connection = Depends(get_db)):
    rows = db.execute(
        "SELECT * FROM preference_memory WHERE tenant_id=? AND user_id=? ORDER BY pref_key",
        (tenant_id, user_id),
    ).fetchall()
    return {"preferences": [dict(r) for r in rows]}


# ── Episodes ──────────────────────────────────────────────────
@router.post("/episode")
def create_episode(req: EpisodeRequest, db: sqlite3.Connection = Depends(get_db)):
    mm = MemoryManager(db)
    ep = EpisodicMemory(
        tenant_id=req.tenant_id, user_id=req.user_id,
        task_type=req.task_type, title=req.title,
        summary=req.summary, outcome=req.outcome,
        key_steps=req.key_steps, source_run_id=req.source_run_id,
    )
    ep_id = mm.store_episode(ep)
    return {"ok": True, "episode_id": ep_id}


@router.get("/episodes/{tenant_id}")
def list_episodes(tenant_id: str, task_type: str | None = None,
                  db: sqlite3.Connection = Depends(get_db)):
    sql = "SELECT * FROM episodic_memory WHERE tenant_id=? AND status='active'"
    params = [tenant_id]
    if task_type:
        sql += " AND task_type=?"
        params.append(task_type)
    sql += " ORDER BY completed_at DESC LIMIT 50"
    rows = db.execute(sql, params).fetchall()
    return {"episodes": [dict(r) for r in rows]}


# ── Promote (manual) ─────────────────────────────────────────
@router.post("/promote")
def promote_memory(req: MemoryWriteRequest, db: sqlite3.Connection = Depends(get_db)):
    mm = MemoryManager(db)
    candidate = PromotionCandidate(
        type=req.type, content=req.content,
        confidence=req.confidence, source_run_id=req.source_run_id,
        tenant_id=req.tenant_id, user_id=req.user_id,
        metadata=req.metadata,
        pref_key=req.metadata.get("pref_key") if req.metadata else None,
        pref_value=req.metadata.get("pref_value") if req.metadata else None,
    )
    result = mm.promote(candidate)
    return result.model_dump()


# ── Scope context (what feeds the prompt) ────────────────────
@router.get("/context/{tenant_id}/{user_id}")
def get_scope_context(tenant_id: str, user_id: str,
                      db: sqlite3.Connection = Depends(get_db)):
    """See exactly what will be injected into the prompt for this user."""
    mm = MemoryManager(db)
    return mm.get_scope_context(tenant_id, user_id)


# ── GDPR erasure ──────────────────────────────────────────────
@router.delete("/erase")
def erase_user(req: EraseRequest, db: sqlite3.Connection = Depends(get_db)):
    """GDPR right-to-forget: cascade delete across all memory types."""
    gdpr_erase(db, req.tenant_id, req.user_id)
    return {"ok": True, "erased": req.user_id, "tenant": req.tenant_id}


# ── Retention sweep ───────────────────────────────────────────
@router.post("/sweep")
def sweep(db: sqlite3.Connection = Depends(get_db)):
    mm = MemoryManager(db)
    return mm.sweep_expired()
