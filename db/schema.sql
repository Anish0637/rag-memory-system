-- ============================================================
-- RAG Memory System — SQLite Schema
-- Implements all 5 memory types from the Oracle article:
--   policy | preference | fact | episodic | trace
-- ============================================================

PRAGMA journal_mode = WAL;
PRAGMA foreign_keys = ON;

-- ── 1. Policy Memory ─────────────────────────────────────────
-- Procedural rules and constraints. Exact-match retrieval only.
-- Never retrieved by similarity — that would be a bug.
CREATE TABLE IF NOT EXISTS policy_memory (
    policy_id       TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(8)))),
    tenant_id       TEXT NOT NULL,
    policy_type     TEXT NOT NULL CHECK(policy_type IN ('compliance','guardrail','approval')),
    policy_key      TEXT NOT NULL,
    policy_value    TEXT NOT NULL,          -- JSON object
    version         INTEGER NOT NULL DEFAULT 1,
    effective_from  TEXT NOT NULL DEFAULT (datetime('now')),
    effective_until TEXT,                   -- NULL = still active
    created_by      TEXT NOT NULL DEFAULT 'system',
    UNIQUE(tenant_id, policy_key, version)
);
CREATE INDEX IF NOT EXISTS idx_policy_lookup ON policy_memory(tenant_id, policy_key);

-- ── 2. Preference Memory ─────────────────────────────────────
-- Stable personalization parameters. Exact-match every turn.
CREATE TABLE IF NOT EXISTS preference_memory (
    pref_id     TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(8)))),
    tenant_id   TEXT NOT NULL,
    user_id     TEXT NOT NULL,
    pref_key    TEXT NOT NULL,
    pref_value  TEXT NOT NULL,              -- JSON scalar or object
    source      TEXT NOT NULL DEFAULT 'user_stated'
                    CHECK(source IN ('user_stated','inferred','admin_set')),
    confidence  REAL,
    updated_at  TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(tenant_id, user_id, pref_key)
);
CREATE INDEX IF NOT EXISTS idx_pref_lookup ON preference_memory(tenant_id, user_id);

-- ── 3. Fact Memory ───────────────────────────────────────────
-- Durable assertions + document chunks. Hybrid retrieval.
-- embedding stored as JSON float array (swap for pgvector in prod).
CREATE TABLE IF NOT EXISTS fact_memory (
    fact_id         TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(8)))),
    tenant_id       TEXT NOT NULL,
    user_id         TEXT,                   -- NULL = tenant-scoped
    agent_id        TEXT,                   -- NULL = shared
    subject         TEXT NOT NULL,          -- entity this fact is about
    predicate       TEXT NOT NULL,          -- kind of fact (e.g. document_chunk)
    content         TEXT NOT NULL,
    content_hash    TEXT NOT NULL,          -- SHA-256 for dedup
    embedding       TEXT,                   -- JSON float array; nullable, rebuildable
    metadata        TEXT,                   -- JSON tags for filtering
    status          TEXT NOT NULL DEFAULT 'active'
                        CHECK(status IN ('provisional','active','revoked')),
    source_run_id   TEXT NOT NULL,
    source_turn_id  TEXT,
    confidence      REAL NOT NULL DEFAULT 1.0,
    superseded_by   TEXT,                   -- fact_id of replacement
    expires_at      TEXT,
    created_at      TEXT NOT NULL DEFAULT (datetime('now')),
    UNIQUE(content_hash, tenant_id, user_id)
);
CREATE INDEX IF NOT EXISTS idx_fact_scope  ON fact_memory(tenant_id, user_id, agent_id);
CREATE INDEX IF NOT EXISTS idx_fact_status ON fact_memory(tenant_id, status);
CREATE INDEX IF NOT EXISTS idx_fact_dedup  ON fact_memory(content_hash, tenant_id);
CREATE INDEX IF NOT EXISTS idx_fact_subj   ON fact_memory(tenant_id, subject);

-- ── 4. Episodic Memory ───────────────────────────────────────
-- Structured summaries of completed tasks. Hybrid retrieval over summary.
CREATE TABLE IF NOT EXISTS episodic_memory (
    episode_id      TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(8)))),
    tenant_id       TEXT NOT NULL,
    user_id         TEXT,
    task_type       TEXT NOT NULL,
    title           TEXT NOT NULL,
    summary         TEXT NOT NULL,
    outcome         TEXT NOT NULL,          -- resolved | escalated | abandoned
    key_steps       TEXT NOT NULL,          -- JSON array of strings
    artifacts       TEXT,                   -- JSON object
    embedding       TEXT,                   -- JSON float array
    status          TEXT NOT NULL DEFAULT 'active'
                        CHECK(status IN ('provisional','active','revoked')),
    source_run_id   TEXT NOT NULL,
    completed_at    TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_ep_scope ON episodic_memory(tenant_id, task_type, completed_at);

-- ── 5. Trace Memory ──────────────────────────────────────────
-- Append-only execution log. Replay by run_id. High volume.
CREATE TABLE IF NOT EXISTS trace_memory (
    trace_id    TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(8)))),
    run_id      TEXT NOT NULL,
    tenant_id   TEXT NOT NULL,
    user_id     TEXT,
    turn_index  INTEGER NOT NULL DEFAULT 0,
    event_type  TEXT NOT NULL
                    CHECK(event_type IN ('user_msg','tool_call','tool_result',
                                         'model_msg','rag_retrieval','promotion')),
    payload     TEXT NOT NULL,              -- JSON
    token_cost  INTEGER,
    latency_ms  INTEGER,
    created_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
CREATE INDEX IF NOT EXISTS idx_trace_run    ON trace_memory(run_id, turn_index);
CREATE INDEX IF NOT EXISTS idx_trace_tenant ON trace_memory(tenant_id, created_at);

-- ── 6. Deletion audit log ─────────────────────────────────────
CREATE TABLE IF NOT EXISTS deletion_events (
    event_id    TEXT PRIMARY KEY DEFAULT (lower(hex(randomblob(8)))),
    tenant_id   TEXT NOT NULL,
    user_id     TEXT,
    scope       TEXT NOT NULL,
    reason      TEXT NOT NULL,
    deleted_at  TEXT NOT NULL DEFAULT (datetime('now'))
);
