import sqlite3
import uuid
from datetime import datetime, timezone
from app.config import settings


def get_conn() -> sqlite3.Connection:
    conn = sqlite3.connect(settings.SQLITE_PATH, timeout=10.0)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL;")
    conn.execute("PRAGMA foreign_keys=ON;")
    return conn


def init_db() -> None:
    with get_conn() as conn:
        conn.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
            doc_id TEXT PRIMARY KEY,
            filename TEXT NOT NULL,
            file_hash TEXT UNIQUE NOT NULL,
            source_type TEXT NOT NULL,
            ingested_at TEXT NOT NULL
        );

        CREATE TABLE IF NOT EXISTS parent_chunks (
            parent_id TEXT PRIMARY KEY,
            doc_id TEXT NOT NULL,
            content TEXT NOT NULL,
            FOREIGN KEY(doc_id) REFERENCES documents(doc_id) ON DELETE CASCADE
        );

        CREATE TABLE IF NOT EXISTS prune_queue (
            review_id TEXT PRIMARY KEY,
            old_point_id TEXT NOT NULL,
            old_text TEXT NOT NULL,
            old_source TEXT NOT NULL,
            new_point_id TEXT NOT NULL,
            new_text TEXT NOT NULL,
            new_source TEXT NOT NULL,
            similarity_score REAL NOT NULL,
            relation_type TEXT NOT NULL,
            ai_reason TEXT NOT NULL,
            status TEXT DEFAULT 'pending',
            created_at TEXT NOT NULL
        );

        CREATE INDEX IF NOT EXISTS idx_prune_status ON prune_queue(status);
        """)


def is_duplicate_file(file_hash: str) -> bool:
    with get_conn() as conn:
        row = conn.execute(
            "SELECT 1 FROM documents WHERE file_hash = ?", (file_hash,)
        ).fetchone()
        return row is not None


def register_document(filename: str, file_hash: str, source_type: str) -> str:
    doc_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO documents (doc_id, filename, file_hash, source_type, ingested_at)
               VALUES (?, ?, ?, ?, ?)""",
            (doc_id, filename, file_hash, source_type, now),
        )
    return doc_id


def save_parent_chunk(doc_id: str, content: str) -> str:
    parent_id = str(uuid.uuid4())
    with get_conn() as conn:
        conn.execute(
            "INSERT INTO parent_chunks (parent_id, doc_id, content) VALUES (?, ?, ?)",
            (parent_id, doc_id, content),
        )
    return parent_id


def get_parent_texts(parent_ids: list[str]) -> dict[str, str]:
    if not parent_ids:
        return {}
    placeholders = ",".join("?" for _ in parent_ids)
    with get_conn() as conn:
        rows = conn.execute(
            f"SELECT parent_id, content FROM parent_chunks WHERE parent_id IN ({placeholders})",
            parent_ids,
        ).fetchall()
    return {row["parent_id"]: row["content"] for row in rows}


def add_to_prune_queue(
    old_point_id: str,
    old_text: str,
    old_source: str,
    new_point_id: str,
    new_text: str,
    new_source: str,
    similarity: float,
    relation: str,
    reason: str,
) -> str:
    review_id = str(uuid.uuid4())
    now = datetime.now(timezone.utc).isoformat()
    with get_conn() as conn:
        conn.execute(
            """INSERT INTO prune_queue
               (review_id, old_point_id, old_text, old_source,
                new_point_id, new_text, new_source,
                similarity_score, relation_type, ai_reason, created_at)
               VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)""",
            (
                review_id,
                old_point_id,
                old_text,
                old_source,
                new_point_id,
                new_text,
                new_source,
                similarity,
                relation,
                reason,
                now,
            ),
        )
    return review_id


def get_pending_prunes() -> list[dict]:
    with get_conn() as conn:
        rows = conn.execute(
            "SELECT * FROM prune_queue WHERE status = 'pending' ORDER BY created_at DESC"
        ).fetchall()
    return [dict(row) for row in rows]


def resolve_prune_item(review_id: str, decision: str) -> dict | None:
    """decision: 'approved_delete' or 'rejected_keep'"""
    with get_conn() as conn:
        row = conn.execute(
            "SELECT * FROM prune_queue WHERE review_id = ?", (review_id,)
        ).fetchone()
        if not row:
            return None
        conn.execute(
            "UPDATE prune_queue SET status = ? WHERE review_id = ?",
            (decision, review_id),
        )
    return dict(row)