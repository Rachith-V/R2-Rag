import json
import uuid
from datetime import datetime, timezone
import ollama
from app.config import settings
from app.vector_store import (
    embed_text,
    search_vectors,
    upsert_vector,
    update_point_status,
)
from app.database import add_to_prune_queue

NLI_PROMPT = """You are a strict Knowledge Base Gatekeeper. Compare an EXISTING chunk and a NEW incoming chunk.
Determine if the NEW chunk updates/replaces the EXISTING chunk, directly contradicts it, or merely adds complementary details without invalidating the old text.

EXISTING CHUNK (from {old_source}):
{old_text}

NEW CHUNK (from {new_source}):
{new_text}

Respond ONLY with valid JSON:
{{
  "relation": "SUPERSEDES" | "CONTRADICTS" | "COMPLEMENTS",
  "reason": "One concise sentence explaining what changed or conflicts."
}}"""


def classify_chunk_relationship(
    old_text: str, old_source: str, new_text: str, new_source: str
) -> dict:
    prompt = NLI_PROMPT.format(
        old_source=old_source,
        old_text=old_text,
        new_source=new_source,
        new_text=new_text,
    )
    try:
        resp = ollama.chat(
            model=settings.LLM_MODEL,
            messages=[{"role": "user", "content": prompt}],
            format="json",
            options={"temperature": 0.0},
        )
        data = json.loads(resp["message"]["content"])
        if data.get("relation") in ("SUPERSEDES", "CONTRADICTS", "COMPLEMENTS"):
            return data
    except Exception:
        pass
    return {"relation": "COMPLEMENTS", "reason": "No conflict detected."}


def process_and_upsert_child(
    child_text: str,
    parent_id: str,
    doc_id: str,
    filename: str,
    source_type: str,
) -> str:
    """
    Evaluates a child chunk against existing active chunks and returns:
    'skipped_duplicate' | 'inserted_with_prune_flag' | 'inserted_clean'
    """
    vec = embed_text(child_text, is_query=False)
    matches = search_vectors(vec, limit=1, status_filter=["active"])

    base_payload = {
        "parent_id": parent_id,
        "doc_id": doc_id,
        "filename": filename,
        "source_type": source_type,
        "child_text": child_text,
        "status": "active",
        "created_at": datetime.now(timezone.utc).isoformat(),
    }

    if matches:
        top = matches[0]
        score = float(top.score)

        # Tier 1: Near-identical duplicate -> Auto-prune before storage
        if score >= settings.EXACT_DUP_THRESHOLD:
            return "skipped_duplicate"

        # Tier 2: High topical overlap -> Check for outdated/conflicting facts
        if score >= settings.CONFLICT_CHECK_THRESHOLD:
            old_text = top.payload.get("child_text", "")
            old_source = top.payload.get("filename", "unknown")

            verdict = classify_chunk_relationship(
                old_text=old_text,
                old_source=old_source,
                new_text=child_text,
                new_source=filename,
            )

            if verdict["relation"] in ("SUPERSEDES", "CONTRADICTS"):
                new_point_id = str(uuid.uuid4())
                upsert_vector(new_point_id, vec, base_payload)

                # Hide old chunk from active search until user approves or rejects deletion
                update_point_status(str(top.id), "pending_prune")

                add_to_prune_queue(
                    old_point_id=str(top.id),
                    old_text=old_text,
                    old_source=old_source,
                    new_point_id=new_point_id,
                    new_text=child_text,
                    new_source=filename,
                    similarity=round(score, 4),
                    relation=verdict["relation"],
                    reason=verdict.get("reason", "Outdated or conflicting data detected."),
                )
                return "inserted_with_prune_flag"

    # Tier 3: Clean new knowledge -> Insert directly
    upsert_vector(str(uuid.uuid4()), vec, base_payload)
    return "inserted_clean"