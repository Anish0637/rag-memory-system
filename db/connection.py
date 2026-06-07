"""SQLite connection + schema bootstrap."""
from __future__ import annotations

import os
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

_DB_PATH = Path(os.getenv("DB_PATH", "data/rag_memory.db"))
_SCHEMA   = Path(__file__).parent / "schema.sql"


def _bootstrap(conn: sqlite3.Connection) -> None:
    conn.executescript(_SCHEMA.read_text())
    conn.commit()


def get_connection(db_path: str | None = None) -> sqlite3.Connection:
    path = db_path or str(_DB_PATH)
    if path != ":memory:":
        Path(path).parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(path, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    _bootstrap(conn)
    return conn


@contextmanager
def db_conn():
    conn = get_connection()
    try:
        yield conn
    finally:
        conn.close()


# Module-level singleton for the API server (FastAPI lifespan manages this)
_conn: sqlite3.Connection | None = None


def get_db() -> sqlite3.Connection:
    global _conn
    if _conn is None:
        _conn = get_connection()
    return _conn


def close_db() -> None:
    global _conn
    if _conn:
        _conn.close()
        _conn = None
