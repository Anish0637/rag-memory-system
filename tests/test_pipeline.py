"""Tests for rag/pipeline.py — full run_rag_turn with mocked LLM + embedder."""
from __future__ import annotations

import sqlite3
import pytest
from unittest.mock import patch, MagicMock

from db.connection import get_connection
from rag.pipeline import run_rag_turn


@pytest.fixture
def db():
    conn = get_connection(":memory:")
    yield conn
    conn.close()


def _fake_embed(text):
    return [0.0] * 1536


def _make_completion(content="This is a test answer."):
    mock = MagicMock()
    mock.choices[0].message.content = content
    mock.usage.prompt_tokens = 100
    mock.usage.completion_tokens = 50
    return mock


@patch("rag.pipeline._client")
@patch("rag.retriever.embed", side_effect=_fake_embed)
def test_run_rag_turn_basic(mock_embed, mock_client, db):
    mock_client.return_value.chat.completions.create.return_value = \
        _make_completion("Lyft drivers need annual background checks.")

    result = run_rag_turn(db, "What do drivers need?", "t1", "u1")

    assert "answer" in result
    assert result["answer"] == "Lyft drivers need annual background checks."
    assert "run_id" in result
    assert result["latency_ms"] >= 0
    assert result["tokens_used"] == 150


@patch("rag.pipeline._client")
@patch("rag.retriever.embed", side_effect=_fake_embed)
def test_run_rag_turn_returns_run_id(mock_embed, mock_client, db):
    mock_client.return_value.chat.completions.create.return_value = \
        _make_completion()

    r1 = run_rag_turn(db, "Query 1", "t1", run_id="fixed-id")
    assert r1["run_id"] == "fixed-id"


@patch("rag.pipeline._client")
@patch("rag.retriever.embed", side_effect=_fake_embed)
def test_run_rag_turn_traces_written(mock_embed, mock_client, db):
    mock_client.return_value.chat.completions.create.return_value = \
        _make_completion()

    result = run_rag_turn(db, "Test query", "t1", "u1")
    run_id = result["run_id"]

    from memory.manager import MemoryManager
    mm = MemoryManager(db)
    events = mm.get_trace(run_id)
    event_types = [e["event_type"] for e in events]
    assert "user_msg" in event_types
    assert "rag_retrieval" in event_types
    assert "model_msg" in event_types


@patch("rag.pipeline._client")
@patch("rag.retriever.embed", side_effect=_fake_embed)
def test_run_rag_turn_with_history(mock_embed, mock_client, db):
    mock_client.return_value.chat.completions.create.return_value = \
        _make_completion("Follow-up answer.")

    history = [
        {"role": "user",      "content": "What is Lyft?"},
        {"role": "assistant", "content": "A rideshare platform."},
    ]
    result = run_rag_turn(db, "Tell me more.", "t1", "u1", conversation_history=history)
    assert result["answer"] == "Follow-up answer."

    # Check the LLM was called with the history messages
    call_args = mock_client.return_value.chat.completions.create.call_args
    messages  = call_args.kwargs.get("messages") or call_args.args[1]
    roles     = [m["role"] for m in messages]
    assert "user" in roles
    assert "assistant" in roles
