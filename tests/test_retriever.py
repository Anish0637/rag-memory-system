"""Tests for rag/retriever.py — scope filter, hybrid scoring, fallback."""
from __future__ import annotations

import json
import sqlite3
import pytest
from unittest.mock import patch

from db.connection import get_connection
from rag.retriever import hybrid_retrieve


@pytest.fixture
def db():
    conn = get_connection(":memory:")
    yield conn
    conn.close()


def _insert_fact(db, content, tenant_id="t1", user_id="u1",
                 subject="test", source="src"):
    import hashlib, uuid, json
    h = hashlib.sha256(f"{tenant_id}:{user_id}:{content}".encode()).hexdigest()
    emb = json.dumps([0.1] * 1536)
    db.execute(
        """INSERT INTO fact_memory
           (fact_id, tenant_id, user_id, subject, predicate, content,
            embedding, source_run_id, confidence, status, content_hash)
           VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
        (str(uuid.uuid4()), tenant_id, user_id, subject, "is", content,
         emb, source, 0.9, "active", h),
    )
    db.commit()


def _fake_embed(text):
    return [0.1] * 1536


@patch("rag.retriever.embed", side_effect=_fake_embed)
def test_retrieve_returns_results(mock_embed, db):
    _insert_fact(db, "Lyft drivers must pass a background check annually.")
    results = hybrid_retrieve(db, "background check", "t1", "u1", top_k=5)
    assert len(results) >= 1


@patch("rag.retriever.embed", side_effect=_fake_embed)
def test_scope_filter_tenant(mock_embed, db):
    """Facts from a different tenant must NOT appear in results."""
    _insert_fact(db, "Secret policy only for t2.", tenant_id="t2", user_id="u1")
    _insert_fact(db, "Lyft driver info for t1.", tenant_id="t1", user_id="u1")
    results = hybrid_retrieve(db, "driver info", "t1", "u1", top_k=5)
    contents = [r["content"] for r in results]
    assert all("t2" not in c for c in contents)


@patch("rag.retriever.embed", side_effect=_fake_embed)
def test_scope_filter_user(mock_embed, db):
    """Facts belonging to a different user under same tenant must not appear."""
    _insert_fact(db, "User A private note.", tenant_id="t1", user_id="user_a")
    _insert_fact(db, "User B driver info.", tenant_id="t1", user_id="user_b")
    results = hybrid_retrieve(db, "driver info", "t1", "user_b", top_k=5)
    contents = [r["content"] for r in results]
    assert not any("User A private" in c for c in contents)


@patch("rag.retriever.embed", side_effect=_fake_embed)
def test_empty_db_returns_empty(mock_embed, db):
    results = hybrid_retrieve(db, "anything", "t_none", "u_none", top_k=5)
    assert results == []


@patch("rag.retriever.embed", side_effect=_fake_embed)
def test_top_k_limit(mock_embed, db):
    for i in range(10):
        _insert_fact(db, f"Fact number {i} about Lyft policies.", tenant_id="t1", user_id="u1")
    results = hybrid_retrieve(db, "Lyft policies", "t1", "u1", top_k=3)
    assert len(results) <= 3
