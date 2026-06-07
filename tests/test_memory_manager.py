"""Tests for memory/manager.py — promotion gate, preferences, GDPR erase."""
from __future__ import annotations

import sqlite3
import pytest

from db.connection import get_connection
from memory.manager import MemoryManager
from memory.promotion import gdpr_erase
from memory.types import (
    PromotionCandidate, PolicyMemory, PolicyType, PreferenceMemory,
)


@pytest.fixture
def db():
    conn = get_connection(":memory:")
    yield conn
    conn.close()


def test_promote_preference_above_floor(db):
    mm = MemoryManager(db)
    result = mm.promote(PromotionCandidate(
        type="preference", pref_key="response_format", pref_value="json",
        content="", confidence=0.8, source_run_id="run-1",
        tenant_id="t1", user_id="u1",
    ))
    assert result.outcome == "written"
    row = db.execute(
        "SELECT pref_value FROM preference_memory WHERE tenant_id='t1' AND user_id='u1' AND pref_key='response_format'"
    ).fetchone()
    assert row is not None


def test_promote_preference_below_floor_rejected(db):
    mm = MemoryManager(db)
    result = mm.promote(PromotionCandidate(
        type="preference", pref_key="color", pref_value="blue",
        content="", confidence=0.2,   # below 0.5 floor
        source_run_id="run-1", tenant_id="t1", user_id="u1",
    ))
    assert result.outcome == "rejected"


def test_promote_fact_above_floor(db):
    mm = MemoryManager(db)
    result = mm.promote(PromotionCandidate(
        type="fact", content="Lyft requires annual background checks.",
        confidence=0.85, source_run_id="run-1",
        tenant_id="t1", user_id="u1",
    ))
    assert result.outcome == "written"


def test_promote_fact_dedup(db):
    mm = MemoryManager(db)
    cand = PromotionCandidate(
        type="fact", content="Dedup test fact.",
        confidence=0.9, source_run_id="run-1",
        tenant_id="t1", user_id="u1",
    )
    r1 = mm.promote(cand)
    r2 = mm.promote(cand)   # same content + scope → duplicate
    assert r1.outcome == "written"
    assert r2.outcome == "deduplicated"


def test_upsert_policy(db):
    mm = MemoryManager(db)
    mm.upsert_policy(PolicyMemory(
        tenant_id="t1",
        policy_type=PolicyType.GUARDRAIL,
        policy_key="max_tokens",
        policy_value={"max": 200},
        created_by="admin",
    ))
    row = db.execute(
        "SELECT policy_key FROM policy_memory WHERE tenant_id='t1' AND policy_key='max_tokens'"
    ).fetchone()
    assert row is not None


def test_upsert_preference(db):
    mm = MemoryManager(db)
    mm.upsert_preference(PreferenceMemory(
        tenant_id="t1", user_id="u1",
        pref_key="language", pref_value="es",
        source="admin_set",
    ))
    row = db.execute(
        "SELECT pref_value FROM preference_memory WHERE pref_key='language'"
    ).fetchone()
    assert row is not None


def test_get_scope_context(db):
    mm = MemoryManager(db)
    mm.upsert_policy(PolicyMemory(
        tenant_id="t1", policy_type=PolicyType.COMPLIANCE,
        policy_key="data_retention", policy_value={"days": 90},
        created_by="admin",
    ))
    mm.upsert_preference(PreferenceMemory(
        tenant_id="t1", user_id="u1",
        pref_key="format", pref_value="concise",
        source="admin_set",
    ))
    ctx = mm.get_scope_context("t1", "u1")
    assert "data_retention" in ctx["policies"]
    assert "format" in ctx["preferences"]


def test_gdpr_erase(db):
    mm = MemoryManager(db)
    mm.upsert_preference(PreferenceMemory(
        tenant_id="t1", user_id="victim",
        pref_key="x", pref_value="y", source="admin_set",
    ))
    gdpr_erase(db, "t1", "victim")
    row = db.execute(
        "SELECT * FROM preference_memory WHERE tenant_id='t1' AND user_id='victim'"
    ).fetchone()
    assert row is None
    # Deletion event logged
    event = db.execute(
        "SELECT * FROM deletion_events WHERE tenant_id='t1' AND user_id='victim'"
    ).fetchone()
    assert event is not None
