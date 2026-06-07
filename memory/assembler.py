"""
Prompt Assembler — reassembles the prompt from typed memory on EVERY turn.

Article rule: never accumulate context across turns.
Build it fresh each time from:
  1. Policy (always included — reserved slot)
  2. Preferences (always included — reserved slot)
  3. Retrieved facts (ranked, token-budgeted)
  4. Retrieved episodes (ranked, token-budgeted)
  5. Recent activity summary (tail)
"""
from __future__ import annotations

import os

_MAX_TOKENS = int(os.getenv("MAX_CONTEXT_TOKENS", "6000"))
_CHARS_PER_TOKEN = 4   # rough approximation


def _token_estimate(text: str) -> int:
    return len(text) // _CHARS_PER_TOKEN


def assemble_system_prompt(
    policies:       dict,
    preferences:    dict,
    facts:          list[dict],
    episodes:       list[dict],
    recent_summary: str = "",
    max_tokens:     int = _MAX_TOKENS,
) -> str:
    """
    Build the system prompt from typed memory.
    Reserved slots: policies + preferences (always included).
    Ranked slots: facts → episodes → recent summary (fill until budget exhausted).
    """
    parts: list[str] = []
    budget = max_tokens

    # ── Reserved slot 1: Policies (always in, never dropped) ──
    if policies:
        policy_lines = "\n".join(f"  • {k}: {v}" for k, v in policies.items())
        block = f"## Policies (MUST follow)\n{policy_lines}"
        parts.append(block)
        budget -= _token_estimate(block)

    # ── Reserved slot 2: Preferences (always in) ──────────────
    if preferences:
        pref_lines = "\n".join(f"  • {k}: {v}" for k, v in preferences.items())
        block = f"## User Preferences\n{pref_lines}"
        parts.append(block)
        budget -= _token_estimate(block)

    # ── Ranked slot: Facts ────────────────────────────────────
    if facts:
        fact_parts = []
        for f in facts:
            line = f"[{f.get('relevance','standard').upper()}] {f['content']}"
            if _token_estimate(line) <= budget:
                fact_parts.append(line)
                budget -= _token_estimate(line)
        if fact_parts:
            parts.append("## Relevant Knowledge\n" + "\n\n".join(fact_parts))

    # ── Ranked slot: Episodes ─────────────────────────────────
    if episodes:
        ep_parts = []
        for ep in episodes:
            block = f"**{ep.get('title','Prior task')}** ({ep.get('outcome','?')})\n{ep.get('summary','')}"
            if _token_estimate(block) <= budget:
                ep_parts.append(block)
                budget -= _token_estimate(block)
        if ep_parts:
            parts.append("## Similar Past Tasks\n" + "\n\n".join(ep_parts))

    # ── Recent activity tail ──────────────────────────────────
    if recent_summary and _token_estimate(recent_summary) <= budget:
        parts.append(f"## Recent Activity\n{recent_summary}")

    # ── Base instruction ──────────────────────────────────────
    base = (
        "You are a helpful AI assistant with access to a memory system.\n"
        "Answer using the provided knowledge. "
        "If the answer is not in the context, say so clearly.\n"
        "Be concise and accurate."
    )
    parts.insert(0, base)

    return "\n\n---\n\n".join(parts)


def format_sources(facts: list[dict]) -> list[str]:
    """Return deduplicated source references for citations."""
    seen: set[str] = set()
    sources: list[str] = []
    for f in facts:
        src = f.get("source") or f.get("subject") or "unknown"
        if src not in seen:
            seen.add(src)
            sources.append(src)
    return sources
