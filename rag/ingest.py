"""
Document ingestion and chunking — Step 1 from the article.

Supports: .txt, .pdf, .md  (extensible via LangChain loaders)
Chunks by meaning (recursive splitter with semantic separators).
"""
from __future__ import annotations

import hashlib
import json
import sqlite3
import uuid
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader

# UnstructuredMarkdownLoader requires the 'unstructured' package.
# Fall back to TextLoader when it's not installed.
try:
    import importlib.util as _ilu
    if _ilu.find_spec("unstructured") is not None:
        from langchain_community.document_loaders import UnstructuredMarkdownLoader as _MdLoader
    else:
        _MdLoader = None  # type: ignore
except Exception:
    _MdLoader = None  # type: ignore

from rag.embedder import embed_batch

_SPLITTER = RecursiveCharacterTextSplitter(
    chunk_size=512,
    chunk_overlap=64,
    separators=["\n\n", "\n", ". ", "! ", "? ", " "],
)

_LOADERS = {
    ".pdf": PyPDFLoader,
    ".txt": TextLoader,
    ".md":  _MdLoader if _MdLoader is not None else TextLoader,
}


def load_file(file_path: str) -> list[dict]:
    """Load a file and return raw chunks (no embeddings yet)."""
    path = Path(file_path)
    ext  = path.suffix.lower()
    loader_cls = _LOADERS.get(ext, TextLoader)

    loader = loader_cls(str(path))
    docs   = loader.load()
    chunks = _SPLITTER.split_documents(docs)

    return [
        {
            "content":   c.page_content.strip(),
            "source":    str(path.name),
            "file_path": str(path),
            "page":      c.metadata.get("page", 0),
            "chunk_idx": i,
        }
        for i, c in enumerate(chunks)
        if c.page_content.strip()
    ]


def ingest_file(
    db: sqlite3.Connection,
    file_path: str,
    tenant_id: str,
    user_id:   str | None = None,
    run_id:    str | None = None,
) -> dict:
    """
    Full ingest pipeline for one file:
      load → chunk → embed (batch) → store with dedup
    Returns stats.
    """
    run_id  = run_id or f"ingest-{uuid.uuid4().hex[:8]}"
    chunks  = load_file(file_path)
    if not chunks:
        return {"file": file_path, "chunks": 0, "stored": 0, "deduped": 0}

    # Batch embed — one API call for the whole file
    texts      = [c["content"] for c in chunks]
    embeddings = embed_batch(texts)

    stored = deduped = 0
    for chunk, embedding in zip(chunks, embeddings):
        content_hash = hashlib.sha256(
            f"{tenant_id}:{user_id or ''}:{chunk['content'].strip().lower()}".encode()
        ).hexdigest()

        existing = db.execute(
            "SELECT fact_id FROM fact_memory WHERE content_hash=? AND tenant_id=?",
            (content_hash, tenant_id),
        ).fetchone()

        if existing:
            deduped += 1
            continue

        db.execute(
            """INSERT INTO fact_memory
                 (tenant_id,user_id,subject,predicate,content,content_hash,
                  embedding,metadata,status,source_run_id,confidence)
               VALUES(?,?,?,?,?,?,?,?,?,?,?)""",
            (
                tenant_id,
                user_id,
                chunk["source"],          # subject = filename
                "document_chunk",
                chunk["content"],
                content_hash,
                json.dumps(embedding),
                json.dumps({"source": chunk["source"], "page": chunk["page"],
                            "chunk_idx": chunk["chunk_idx"]}),
                "active",
                run_id,
                1.0,
            ),
        )
        stored += 1

    db.commit()
    return {
        "file":    file_path,
        "chunks":  len(chunks),
        "stored":  stored,
        "deduped": deduped,
        "run_id":  run_id,
    }


def ingest_text(
    db: sqlite3.Connection,
    text: str,
    source_name: str,
    tenant_id: str,
    user_id: str | None = None,
    run_id: str | None  = None,
) -> dict:
    """Ingest raw text directly (no file needed)."""
    import tempfile, os
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt",
                                     delete=False, encoding="utf-8") as f:
        f.write(text)
        tmp = f.name
    try:
        result = ingest_file(db, tmp, tenant_id, user_id, run_id)
        result["file"] = source_name
        return result
    finally:
        os.unlink(tmp)
