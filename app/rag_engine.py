import time
import ollama
from flashrank import Ranker, RerankRequest
from app.config import settings
from app.vector_store import embed_text, search_vectors
from app.database import get_parent_texts

# Lightweight (~40MB) CPU Cross-Encoder for ultra-fast local reranking
reranker = Ranker(model_name="ms-marco-MiniLM-L-12-v2", cache_dir="./data/flashrank_cache")

SYSTEM_PROMPT = """You are R^2 RAG, a high-precision knowledge assistant.
Answer the user's question using ONLY the verified context blocks provided below.
- Cite your sources inline using.
- If the context does not contain enough information to answer, clearly state what is missing—never guess or fabricate facts.
- Keep your answer clear, structured, and direct."""


def query_knowledge_base(
    question: str,
    top_k: int = 5,
    source_type: str | None = None,
) -> dict:
    t_start = time.perf_counter()

    # 1. Embed query & run pre-filtered vector search (only 'active' chunks)
    q_vec = embed_text(question, is_query=True)
    candidates = search_vectors(
        query_vec=q_vec,
        limit=15,
        status_filter=["active"],
        source_type=source_type,
    )

    if not candidates:
        return {
            "answer": "No active documents in the knowledge base match your query yet.",
            "sources": [],
            "latency_ms": round((time.perf_counter() - t_start) * 1000, 2),
        }

    # 2. Rerank child chunks with FlashRank Cross-Encoder
    passages = [
        {
            "id": str(pt.id),
            "text": pt.payload.get("child_text", ""),
            "meta": pt.payload,
        }
        for pt in candidates
    ]
    reranked = reranker.rerank(RerankRequest(query=question, passages=passages))
    top_hits = reranked[:top_k]

    # 3. Small-to-Big Expansion: Fetch full Parent contexts from SQLite
    unique_parent_ids = list(
        dict.fromkeys(hit["meta"]["parent_id"] for hit in top_hits if "parent_id" in hit["meta"])
    )
    parent_map = get_parent_texts(unique_parent_ids)

    context_blocks = []
    sources_used = []
    seen_parents = set()

    for hit in top_hits:
        meta = hit["meta"]
        pid = meta.get("parent_id")
        fname = meta.get("filename", "unknown")
        full_text = parent_map.get(pid, hit["text"])

        if pid not in seen_parents:
            seen_parents.add(pid)
            context_blocks.append(f"--- ---\n{full_text}")
            sources_used.append(
                {
                    "filename": fname,
                    "source_type": meta.get("source_type", "unknown"),
                    "rerank_score": round(float(hit["score"]), 4),
                    "matched_snippet": hit["text"],
                }
            )

    t_retrieval_ms = round((time.perf_counter() - t_start) * 1000, 2)

    # 4. Generate grounded answer via Ollama
    user_prompt = (
        f"VERIFIED CONTEXT:\n\n"
        + "\n\n".join(context_blocks)
        + f"\n\nUSER QUESTION:\n{question}"
    )

    resp = ollama.chat(
        model=settings.LLM_MODEL,
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_prompt},
        ],
        options={"temperature": 0.1},
    )

    return {
        "answer": resp["message"]["content"],
        "sources": sources_used,
        "retrieval_latency_ms": t_retrieval_ms,
        "total_latency_ms": round((time.perf_counter() - t_start) * 1000, 2),
    }