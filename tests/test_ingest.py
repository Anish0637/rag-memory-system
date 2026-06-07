"""Tests for rag/ingest.py — chunk loading, batch embed, dedup."""
from __future__ import annotations

import os
import sqlite3
import tempfile
import pytest
from unittest.mock import patch

from db.connection import get_connection
from rag.ingest import ingest_text, ingest_file


@pytest.fixture
def db():
    """In-memory SQLite DB bootstrapped with schema."""
    conn = get_connection(":memory:")
    yield conn
    conn.close()


def _fake_embed_batch(texts):
    """Return zero-vectors so we never hit the OpenAI API."""
    return [[0.0] * 1536 for _ in texts]


@patch("rag.ingest.embed_batch", side_effect=_fake_embed_batch)
def test_ingest_text_basic(mock_embed, db):
    result = ingest_text(db, "Hello world, this is a test document.", "test_source",
                         tenant_id="t1", user_id="u1")
    assert result["stored"] >= 1
    assert result["deduped"] == 0
    assert result["file"] == "test_source"


@patch("rag.ingest.embed_batch", side_effect=_fake_embed_batch)
def test_ingest_text_dedup(mock_embed, db):
    text = "Unique content for dedup test."
    r1 = ingest_text(db, text, "src", tenant_id="t1", user_id="u1")
    r2 = ingest_text(db, text, "src", tenant_id="t1", user_id="u1")
    assert r1["stored"] == 1
    assert r2["stored"] == 0
    assert r2["deduped"] == 1


@patch("rag.ingest.embed_batch", side_effect=_fake_embed_batch)
def test_ingest_text_scope_isolation(mock_embed, db):
    """Same text for different tenants should both be stored (different scopes)."""
    text = "Same content across tenants."
    r1 = ingest_text(db, text, "src", tenant_id="t1", user_id="u1")
    r2 = ingest_text(db, text, "src", tenant_id="t2", user_id="u1")
    assert r1["stored"] == 1
    assert r2["stored"] == 1  # different tenant → different hash → stored


@patch("rag.ingest.embed_batch", side_effect=_fake_embed_batch)
def test_ingest_txt_file(mock_embed, db):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write("Line one of test file.\n" * 20)  # enough for 1+ chunk
        path = f.name
    try:
        result = ingest_file(db, path, tenant_id="t1", user_id="u1")
        assert result["stored"] >= 1
        assert "chunks" in result
    finally:
        os.unlink(path)


@patch("rag.ingest.embed_batch", side_effect=_fake_embed_batch)
def test_ingest_md_file(mock_embed, db):
    with tempfile.NamedTemporaryFile(mode="w", suffix=".md", delete=False) as f:
        f.write("# Title\n\nThis is a markdown test document.\n" * 10)
        path = f.name
    try:
        result = ingest_file(db, path, tenant_id="t1")
        assert result["stored"] >= 1
    finally:
        os.unlink(path)
