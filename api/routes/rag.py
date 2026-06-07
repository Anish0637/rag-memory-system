"""RAG endpoints: ingest + query."""
from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, UploadFile, File
from fastapi.responses import JSONResponse
import sqlite3
import os
import tempfile

from api.models import IngestTextRequest, IngestFileRequest, QueryRequest, QueryResponse
from db.connection import get_db
from rag.ingest import ingest_file, ingest_text
from rag.pipeline import run_rag_turn

router = APIRouter(prefix="/api/rag")


@router.post("/ingest/text")
def ingest_text_endpoint(req: IngestTextRequest, db: sqlite3.Connection = Depends(get_db)):
    """Ingest raw text into fact memory."""
    result = ingest_text(db, req.text, req.source_name, req.tenant_id, req.user_id)
    return result


@router.post("/ingest/file")
async def ingest_file_upload(
    file: UploadFile = File(...),
    tenant_id: str = "default",
    user_id: str | None = None,
    db: sqlite3.Connection = Depends(get_db),
):
    """Upload a file (.txt, .pdf, .md) and ingest it."""
    suffix = os.path.splitext(file.filename or "")[1] or ".txt"
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        tmp.write(await file.read())
        tmp_path = tmp.name
    try:
        result = ingest_file(db, tmp_path, tenant_id, user_id)
        result["file"] = file.filename
        return result
    finally:
        os.unlink(tmp_path)


@router.post("/query", response_model=QueryResponse)
def query_endpoint(req: QueryRequest, db: sqlite3.Connection = Depends(get_db)):
    """RAG query: retrieves relevant facts + episodes, assembles prompt, returns answer."""
    try:
        result = run_rag_turn(
            db=db,
            query=req.query,
            tenant_id=req.tenant_id,
            user_id=req.user_id,
            run_id=req.run_id,
            conversation_history=req.history,
        )
        return result
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))


@router.get("/trace/{run_id}")
def get_trace(run_id: str, db: sqlite3.Connection = Depends(get_db)):
    """Replay full trace for a run."""
    from memory.manager import MemoryManager
    mm = MemoryManager(db)
    return {"run_id": run_id, "events": mm.get_trace(run_id)}


@router.get("/facts")
def list_facts(
    tenant_id: str = "default",
    user_id:   str | None = None,
    limit:     int = 50,
    db: sqlite3.Connection = Depends(get_db),
):
    """List stored facts for a tenant."""
    rows = db.execute(
        """SELECT fact_id, subject, predicate, content, status, confidence, created_at
             FROM fact_memory
            WHERE tenant_id=? AND (user_id IS NULL OR user_id=?)
            ORDER BY created_at DESC LIMIT ?""",
        (tenant_id, user_id or "", limit),
    ).fetchall()
    return {"facts": [dict(r) for r in rows]}
