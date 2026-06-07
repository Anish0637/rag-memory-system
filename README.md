# RAG Memory System

An end-to-end Retrieval-Augmented Generation system with **typed memory stores**, implementing the architecture described in Oracle's *"From RAG to Memory Systems"* article.

## Architecture

```
┌─────────────────────────────────────────────────────────────────┐
│                       Per-Turn RAG Loop                         │
│                                                                 │
│  User Query                                                     │
│      │                                                          │
│      ├─── Path A: Known-Scope (exact SQL) ──────────────────►  │
│      │         policies + preferences (every turn)             │
│      │                                                          │
│      └─── Path B: Semantic Discovery ───────────────────────►  │
│                BM25 (lexical) + cosine (vector)                 │
│                fused score → facts + episodes                   │
│                                                                 │
│  Assembler: policies → preferences → facts → episodes          │
│             (fill token budget, never accumulate transcript)    │
│                                                                 │
│  LLM call → answer → trace log → promotion gate               │
└─────────────────────────────────────────────────────────────────┘
```

### Five Memory Types (Oracle Architecture)

| Type | Table | Scope | Retrieval |
|------|-------|-------|-----------|
| **Policy** | `policy_memory` | Tenant | Path A (exact) |
| **Preference** | `preference_memory` | User | Path A (exact) |
| **Fact** | `fact_memory` | Tenant + User | Path B (hybrid) |
| **Episodic** | `episodic_memory` | Tenant + User | Path B (hybrid) |
| **Trace** | `trace_memory` | Run | Append-only |

## Quickstart

```bash
# Clone + install
git clone https://github.com/Anish0637/rag-memory-system
cd rag-memory-system

python3.11 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# Configure
cp .env.example .env
# edit .env and set OPENAI_API_KEY=sk-...

# Run tests
pytest tests/ -v

# Start server
uvicorn api.server:app --host 0.0.0.0 --port 8001 --reload

# Open browser
open http://localhost:8001
```

## API Reference

### RAG

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/rag/ingest/text` | Ingest raw text |
| `POST` | `/api/rag/ingest/file` | Upload file (txt/pdf/md) |
| `POST` | `/api/rag/query` | RAG query + answer |
| `GET`  | `/api/rag/facts` | List stored facts |
| `GET`  | `/api/rag/trace/{run_id}` | Replay trace |

### Memory

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/api/memory/policy` | Upsert policy |
| `GET`  | `/api/memory/policy/{tenant_id}` | List policies |
| `POST` | `/api/memory/preference` | Upsert preference |
| `GET`  | `/api/memory/preference/{tenant_id}/{user_id}` | List preferences |
| `POST` | `/api/memory/episode` | Store episode |
| `GET`  | `/api/memory/episodes/{tenant_id}` | List episodes |
| `POST` | `/api/memory/promote` | Manually promote memory |
| `GET`  | `/api/memory/context/{tenant_id}/{user_id}` | Inspect prompt context |
| `DELETE`| `/api/memory/erase` | GDPR erasure |
| `POST` | `/api/memory/sweep` | Retention sweep |

## Example: Ingest + Query

```bash
# Ingest
curl -X POST http://localhost:8001/api/rag/ingest/text \
  -H "Content-Type: application/json" \
  -d '{"text":"Lyft drivers must pass an annual background check.","source_name":"policy","tenant_id":"acme"}'

# Query
curl -X POST http://localhost:8001/api/rag/query \
  -H "Content-Type: application/json" \
  -d '{"query":"What are driver requirements?","tenant_id":"acme","user_id":"alice"}'
```

## Key Design Decisions

- **Hybrid retrieval**: BM25Okapi (0.6 weight) + cosine similarity (0.4 weight). Lexical-heavy because policy documents use precise terminology.
- **Scope isolation**: `WHERE tenant_id=? AND user_id=?` applied before any ranking — users never see each other's data.
- **Deduplication**: SHA-256 of `tenant:user:content` prevents re-ingesting identical chunks.
- **Promotion gate**: Confidence thresholds (0.5 for preferences, 0.7 for facts) prevent noisy LLM extractions from polluting memory.
- **Per-turn reassembly**: The system prompt is rebuilt fresh every turn from typed memory — never from an accumulated transcript.
- **Bounded context**: Only last 6 conversation turns sent to the LLM.
- **GDPR erasure**: Single atomic SQLite transaction across all 5 tables + deletion event log.
- **SQLite**: Adequate for demos; swap `db/connection.py` for pgvector + asyncpg in production.

## Project Structure

```
rag-memory-system/
├── api/
│   ├── models.py            # Pydantic request/response types
│   ├── server.py            # FastAPI app factory
│   └── routes/
│       ├── health.py
│       ├── memory.py        # Policy, preference, episode, erase
│       └── rag.py           # Ingest + query
├── db/
│   ├── connection.py        # SQLite connection + schema bootstrap
│   └── schema.sql           # 5 typed memory tables
├── memory/
│   ├── assembler.py         # Per-turn prompt assembly
│   ├── manager.py           # High-level memory operations
│   ├── promotion.py         # Promotion gate + GDPR erase
│   └── types.py             # Pydantic models for all memory types
├── rag/
│   ├── embedder.py          # OpenAI embeddings with LRU cache
│   ├── ingest.py            # File/text loading, chunking, storing
│   ├── pipeline.py          # Full per-turn RAG loop
│   └── retriever.py         # Hybrid BM25 + cosine retrieval
├── data/sample_docs/        # Sample documents for demo
├── tests/                   # pytest test suite
├── ui/index.html            # Single-page chat + memory inspector UI
├── .env.example
└── requirements.txt
```

## References

- [From RAG to Memory Systems — Oracle Architecture](https://blogs.oracle.com/ai-and-datascience/post/from-rag-to-memory-systems)
- [rank-bm25](https://github.com/dorianbrown/rank_bm25)
- [OpenAI text-embedding-3-small](https://platform.openai.com/docs/guides/embeddings)
