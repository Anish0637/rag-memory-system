"""
RAG Pipeline — the full per-turn loop.

Each turn:
  1. Write user message to trace
  2. Path A: load scope context (policies + preferences)
  3. Path B: semantic discovery (facts + episodes)
  4. Assemble prompt from typed memory (NOT accumulated transcript)
  5. Call LLM
  6. Write model response + trace envelope
  7. Background: extract promotion candidates
"""
from __future__ import annotations

import os
import time
import uuid
import json
import sqlite3
from typing import Optional

from openai import OpenAI

from memory.manager  import MemoryManager
from memory.assembler import assemble_system_prompt, format_sources
from memory.types    import TraceEvent, PromotionCandidate
from rag.retriever   import hybrid_retrieve, hybrid_retrieve_episodes

_CHAT_MODEL = os.getenv("CHAT_MODEL", "gpt-4o")
_TOP_K      = int(os.getenv("TOP_K", "5"))

_openai_client: OpenAI | None = None


def _client() -> OpenAI:
    global _openai_client
    if _openai_client is None:
        _openai_client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    return _openai_client


def run_rag_turn(
    db:         sqlite3.Connection,
    query:      str,
    tenant_id:  str,
    user_id:    str     = "anonymous",
    run_id:     str | None = None,
    turn_index: int     = 0,
    conversation_history: list[dict] | None = None,
) -> dict:
    """
    Full RAG turn. Returns:
      answer, sources, facts_used, episodes_used, run_id, trace_id
    """
    run_id = run_id or f"run-{uuid.uuid4().hex[:12]}"
    mm     = MemoryManager(db)
    t0     = time.time()

    # ── 1. Trace: user message ─────────────────────────────────
    mm.write_trace(TraceEvent(
        run_id=run_id, tenant_id=tenant_id, user_id=user_id,
        turn_index=turn_index, event_type="user_msg",
        payload={"content": query},
    ))

    # ── 2. Path A: Known-scope (policies + prefs) ──────────────
    scope = mm.get_scope_context(tenant_id, user_id)

    # ── 3. Path B: Semantic discovery ─────────────────────────
    retrieval_t0 = time.time()
    facts    = hybrid_retrieve(db, query, tenant_id, user_id, _TOP_K)
    episodes = hybrid_retrieve_episodes(db, query, tenant_id, user_id, top_k=3)

    mm.write_trace(TraceEvent(
        run_id=run_id, tenant_id=tenant_id, user_id=user_id,
        turn_index=turn_index, event_type="rag_retrieval",
        payload={
            "query":             query,
            "facts_returned":    [f["fact_id"] for f in facts],
            "episodes_returned": [e["fact_id"] for e in episodes],
            "retrieval_ms":      int((time.time() - retrieval_t0) * 1000),
            "policies_count":    len(scope["policies"]),
            "prefs_count":       len(scope["preferences"]),
        },
    ))

    # ── 4. Assemble prompt from typed memory ───────────────────
    system_prompt = assemble_system_prompt(
        policies=scope["policies"],
        preferences=scope["preferences"],
        facts=facts,
        episodes=episodes,
    )

    # ── 5. Build messages (short recent history, NOT full transcript) ──
    messages: list[dict] = [{"role": "system", "content": system_prompt}]
    if conversation_history:
        # Only last 6 turns to keep context bounded
        for h in conversation_history[-6:]:
            messages.append({"role": h["role"], "content": h["content"]})
    messages.append({"role": "user", "content": query})

    # ── 6. Call LLM ────────────────────────────────────────────
    llm_t0 = time.time()
    resp   = _client().chat.completions.create(
        model=_CHAT_MODEL,
        messages=messages,
        temperature=0.2,
    )
    llm_ms     = int((time.time() - llm_t0) * 1000)
    answer     = resp.choices[0].message.content
    in_tokens  = resp.usage.prompt_tokens
    out_tokens = resp.usage.completion_tokens

    # ── 7. Trace: model response ───────────────────────────────
    mm.write_trace(TraceEvent(
        run_id=run_id, tenant_id=tenant_id, user_id=user_id,
        turn_index=turn_index, event_type="model_msg",
        payload={"content": answer, "model": _CHAT_MODEL},
        token_cost=in_tokens + out_tokens,
        latency_ms=llm_ms,
    ))

    # ── 8. Background extraction (non-blocking) ────────────────
    _extract_and_promote(db, mm, query, answer, run_id, tenant_id, user_id)

    total_ms = int((time.time() - t0) * 1000)
    return {
        "answer":       answer,
        "sources":      format_sources(facts),
        "facts_used":   len(facts),
        "episodes_used": len(episodes),
        "run_id":       run_id,
        "latency_ms":   total_ms,
        "tokens_used":  in_tokens + out_tokens,
        "retrieval": {
            "facts":    facts,
            "episodes": episodes,
        },
    }


def _extract_and_promote(
    db: sqlite3.Connection,
    mm: MemoryManager,
    query: str,
    answer: str,
    run_id: str,
    tenant_id: str,
    user_id: str,
) -> None:
    """
    Light extraction: look for preference signals in the conversation.
    In production this would run as a background task / queue worker.
    """
    text = f"{query} {answer}".lower()

    # Detect format preferences
    if "json" in text and ("prefer" in text or "always" in text or "format" in text):
        mm.promote(PromotionCandidate(
            type="preference", pref_key="response_format", pref_value="json",
            confidence=0.75, source_run_id=run_id,
            tenant_id=tenant_id, user_id=user_id,
            metadata={"source": "inferred"},
        ))

    if "bullet" in text or "bullet point" in text:
        mm.promote(PromotionCandidate(
            type="preference", pref_key="response_style", pref_value="bullet_points",
            confidence=0.70, source_run_id=run_id,
            tenant_id=tenant_id, user_id=user_id,
            metadata={"source": "inferred"},
        ))
