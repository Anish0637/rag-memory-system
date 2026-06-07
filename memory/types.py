"""Pydantic models for all 5 memory types."""
from __future__ import annotations

from datetime import datetime
from enum import Enum
from typing import Any, Optional

from pydantic import BaseModel, Field


class MemoryStatus(str, Enum):
    PROVISIONAL = "provisional"
    ACTIVE      = "active"
    REVOKED     = "revoked"


class PolicyType(str, Enum):
    COMPLIANCE = "compliance"
    GUARDRAIL  = "guardrail"
    APPROVAL   = "approval"


# ── Policy ────────────────────────────────────────────────────
class PolicyMemory(BaseModel):
    policy_id:       Optional[str]       = None
    tenant_id:       str
    policy_type:     PolicyType
    policy_key:      str
    policy_value:    dict
    version:         int                 = 1
    effective_from:  datetime            = Field(default_factory=datetime.utcnow)
    effective_until: Optional[datetime]  = None
    created_by:      str                 = "system"


# ── Preference ────────────────────────────────────────────────
class PreferenceMemory(BaseModel):
    pref_id:    Optional[str]   = None
    tenant_id:  str
    user_id:    str
    pref_key:   str
    pref_value: Any
    source:     str             = "user_stated"   # user_stated | inferred | admin_set
    confidence: Optional[float] = None
    updated_at: Optional[str]   = None


# ── Fact ──────────────────────────────────────────────────────
class FactMemory(BaseModel):
    fact_id:        Optional[str]       = None
    tenant_id:      str
    user_id:        Optional[str]       = None
    agent_id:       Optional[str]       = None
    subject:        str
    predicate:      str
    content:        str
    content_hash:   Optional[str]       = None   # computed by promotion gate
    embedding:      Optional[list[float]] = None
    metadata:       Optional[dict]      = None
    status:         MemoryStatus        = MemoryStatus.ACTIVE
    source_run_id:  str
    source_turn_id: Optional[str]       = None
    confidence:     float               = 1.0
    superseded_by:  Optional[str]       = None
    expires_at:     Optional[datetime]  = None
    created_at:     Optional[str]       = None


# ── Episodic ──────────────────────────────────────────────────
class EpisodicMemory(BaseModel):
    episode_id:   Optional[str]       = None
    tenant_id:    str
    user_id:      Optional[str]       = None
    task_type:    str
    title:        str
    summary:      str
    outcome:      str                 # resolved | escalated | abandoned
    key_steps:    list[str]
    artifacts:    Optional[dict]      = None
    embedding:    Optional[list[float]] = None
    status:       MemoryStatus        = MemoryStatus.ACTIVE
    source_run_id: str
    completed_at: Optional[str]       = None


# ── Trace ──────────────────────────────────────────────────────
class TraceEvent(BaseModel):
    trace_id:   Optional[str]   = None
    run_id:     str
    tenant_id:  str
    user_id:    Optional[str]   = None
    turn_index: int             = 0
    event_type: str             # user_msg | tool_call | tool_result | model_msg | rag_retrieval | promotion
    payload:    dict
    token_cost: Optional[int]   = None
    latency_ms: Optional[int]   = None


# ── Promotion candidate ───────────────────────────────────────
class PromotionCandidate(BaseModel):
    type:         str            # fact | preference | episodic
    content:      str
    subject:      Optional[str] = None
    predicate:    Optional[str] = "extracted"
    pref_key:     Optional[str] = None
    pref_value:   Any           = None
    confidence:   float         = 0.8
    source_run_id: str
    tenant_id:    str
    user_id:      Optional[str] = None
    metadata:     Optional[dict] = None


class PromotionResult(BaseModel):
    outcome:    str              # written | deduplicated | rejected | superseded
    id:         Optional[str]   = None
    reason:     Optional[str]   = None
