"""Pydantic request/response models for the API."""
from __future__ import annotations
from typing import Optional, Any
from pydantic import BaseModel


class IngestTextRequest(BaseModel):
    text:        str
    source_name: str     = "manual"
    tenant_id:   str     = "default"
    user_id:     Optional[str] = None


class IngestFileRequest(BaseModel):
    file_path:  str
    tenant_id:  str            = "default"
    user_id:    Optional[str]  = None


class QueryRequest(BaseModel):
    query:       str
    tenant_id:   str            = "default"
    user_id:     str            = "anonymous"
    run_id:      Optional[str]  = None
    history:     list[dict]     = []


class QueryResponse(BaseModel):
    answer:        str
    sources:       list[str]
    facts_used:    int
    episodes_used: int
    run_id:        str
    latency_ms:    int
    tokens_used:   int
    retrieval:     dict


class MemoryWriteRequest(BaseModel):
    tenant_id:  str
    user_id:    Optional[str] = None
    type:       str           # fact | preference | episodic | policy
    content:    str           = ""
    metadata:   Optional[dict] = None
    confidence: float         = 0.8
    source_run_id: str        = "manual"


class PolicyUpsertRequest(BaseModel):
    tenant_id:    str
    policy_type:  str   # compliance | guardrail | approval
    policy_key:   str
    policy_value: dict
    created_by:   str = "admin"


class PreferenceUpsertRequest(BaseModel):
    tenant_id:  str
    user_id:    str
    pref_key:   str
    pref_value: Any
    source:     str   = "admin_set"
    confidence: Optional[float] = None


class EpisodeRequest(BaseModel):
    tenant_id:    str
    user_id:      Optional[str] = None
    task_type:    str
    title:        str
    summary:      str
    outcome:      str
    key_steps:    list[str]
    source_run_id: str


class EraseRequest(BaseModel):
    tenant_id: str
    user_id:   str
