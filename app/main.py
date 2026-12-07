import os
import shutil
import tempfile
from contextlib import asynccontextmanager
from fastapi import FastAPI, UploadFile, File, HTTPException
from pydantic import BaseModel
from fastapi.staticfiles import StaticFiles
from fastapi.responses import FileResponse

from app.database import (
    init_db,
    is_duplicate_file,
    register_document,
    save_parent_chunk,
    get_pending_prunes,
    resolve_prune_item,
    get_conn,
)
from app.vector_store import init_qdrant, delete_point, update_point_status, client
from app.config import settings
from app.ingester import compute_file_hash, parse_to_markdown, create_parent_child_chunks
from app.gatekeeper import process_and_upsert_child
from app.rag_engine import query_knowledge_base


@asynccontextmanager
async def lifespan(app: FastAPI):
    os.makedirs("./data", exist_ok=True)
    init_db()
    init_qdrant()
    yield


app = FastAPI(title="R^2 RAG API", version="1.0.0", lifespan=lifespan)


class QueryRequest(BaseModel):
    question: str
    top_k: int = 5
    source_type: str | None = None


class PruneDecisionRequest(BaseModel):
    decision: str  # "approved_delete" or "rejected_keep"


@app.post("/ingest")
async def ingest_file(file: UploadFile = File(...)):
    suffix = os.path.splitext(file.filename or "upload.txt")[1]
    with tempfile.NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    try:
        # 1. File-level SHA-256 deduplication check
        file_hash = compute_file_hash(tmp_path)
        if is_duplicate_file(file_hash):
            return {
                "status": "skipped_exact_file",
                "filename": file.filename,
                "message": "Identical file already exists in R^2 RAG.",
            }

        # 2. Parse any format -> Normalized Markdown
        markdown_text, source_type = parse_to_markdown(tmp_path)
        if not markdown_text.strip():
            raise HTTPException(status_code=400, detail="Could not extract readable text from file.")

        # 3. Create Parent-Child chunk hierarchy
        hierarchy = create_parent_child_chunks(markdown_text)
        if not hierarchy:
            raise HTTPException(status_code=400, detail="File content too short to index.")

        doc_id = register_document(file.filename or "unknown", file_hash, source_type)

        stats = {
            "inserted_clean": 0,
            "inserted_with_prune_flag": 0,
            "skipped_duplicate": 0,
        }

        # 4. Store Parents in SQLite & evaluate Children through Gatekeeper
        for block in hierarchy:
            parent_id = save_parent_chunk(doc_id, block["parent_text"])
            for child_text in block["children"]:
                outcome = process_and_upsert_child(
                    child_text=child_text,
                    parent_id=parent_id,
                    doc_id=doc_id,
                    filename=file.filename or "unknown",
                    source_type=source_type,
                )
                stats[outcome] += 1

        return {
            "status": "processed",
            "doc_id": doc_id,
            "filename": file.filename,
            "source_type": source_type,
            "metrics": stats,
        }
    finally:
        if os.path.exists(tmp_path):
            os.remove(tmp_path)


@app.post("/query")
def query_rag(req: QueryRequest):
    if not req.question.strip():
        raise HTTPException(status_code=400, detail="Question cannot be empty.")
    return query_knowledge_base(
        question=req.question,
        top_k=req.top_k,
        source_type=req.source_type or None,
    )


@app.get("/prune-queue")
def list_prune_queue():
    return {"items": get_pending_prunes()}


@app.post("/prune-queue/{review_id}/resolve")
def resolve_prune(review_id: str, req: PruneDecisionRequest):
    if req.decision not in ("approved_delete", "rejected_keep"):
        raise HTTPException(status_code=400, detail="Invalid decision value.")

    item = resolve_prune_item(review_id, req.decision)
    if not item:
        raise HTTPException(status_code=404, detail="Review item not found.")

    if req.decision == "approved_delete":
        # User verified data is outdated -> Permanently delete old vector from Qdrant
        delete_point(item["old_point_id"])
    else:
        # User chose to keep both -> Restore old chunk back to active search
        update_point_status(item["old_point_id"], "active")

    return {"status": "resolved", "review_id": review_id, "decision": req.decision}


@app.get("/stats")
def get_system_stats():
    with get_conn() as conn:
        doc_count = conn.execute("SELECT COUNT(*) FROM documents").fetchone()[0]
        parent_count = conn.execute("SELECT COUNT(*) FROM parent_chunks").fetchone()[0]
        pending_prunes = conn.execute(
            "SELECT COUNT(*) FROM prune_queue WHERE status = 'pending'"
        ).fetchone()[0]

    vector_count = client.count(collection_name=settings.COLLECTION_NAME).count
    return {
        "documents": doc_count,
        "parent_chunks": parent_count,
        "vector_chunks": vector_count,
        "pending_prunes": pending_prunes,
    }

app.mount("/static", StaticFiles(directory="ui"), name="static")


@app.get("/")
def serve_ui():
    return FileResponse("ui/index.html")