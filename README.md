# R² RAG — Robust & Refined Self-Maintaining Knowledge Engine

![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![FastAPI](https://img.shields.io/badge/FastAPI-0.115+-009688.svg)
![Qdrant](https://img.shields.io/badge/Qdrant-Embedded%20%7C%20Quantized-dc244c.svg)
![Ollama](https://img.shields.io/badge/Ollama-Local%20Inference-black.svg)

**R² RAG** is a local-first, self-maintaining Retrieval-Augmented Generation (RAG) engine built to solve three major failure modes of production RAG systems: **index bloat from duplicate uploads**, **hallucinations caused by outdated or conflicting documents**, and **high vector memory overhead**.

Instead of acting as a passive "write-only" vector store, R² RAG runs every incoming document through an **Ingestion Gatekeeper** that deduplicates files, detects superseded or contradictory facts using Natural Language Inference (NLI), quarantines stale chunks automatically, and surfaces side-by-side diffs in a **Human-in-the-Loop (HITL) Knowledge Hygiene UI** before permanent deletion.

---

## Key Architectural Innovations

1. **Universal Multi-Format Ingestion Router**
   - Routes complex layouts (`PDF`, `DOCX`, `PPTX`, `XLSX`, images) through **Docling** to preserve table structures and reading order.
   - Parses lightweight, web, and media files (`HTML`, `CSV`, `JSON`, `EML`, `EPUB`, audio) via **MarkItDown**, while preserving syntax fencing for source code (`Python`, `Java`, `C++`, `JS/TS`, `SQL`).
2. **Three-Tier Gatekeeper & Human-in-the-Loop (HITL) Pruning**
   - **Tier 1 (File-Level):** Streaming `SHA-256` hashing rejects identical re-uploads in `<2ms` with zero embedding or LLM compute.
   - **Tier 2 (Chunk-Level Semantic Dedup):** Near-identical chunks ($\ge 0.96$ cosine similarity) are pruned before storage.
   - **Tier 3 (NLI Conflict & Obsolescence Detection):** Chunks landing in the `0.82–0.96` topical overlap band are evaluated by a local LLM (`qwen2.5:7b`) to classify `SUPERSEDES`, `CONTRADICTS`, or `COMPLEMENTS`. Outdated chunks are immediately quarantined (`status="pending_prune"`) from active retrieval and queued for human approval.
3. **Compressed Storage & Small-to-Big Retrieval**
   - **Matryoshka Embeddings (MRL):** Truncates 768-dim `nomic-embed-text` vectors to **256 dimensions** (with L2 re-normalization) for a **3x reduction** in vector memory and compute, paired with `INT8` scalar quantization support.
   - **Parent-Child Decoupling:** Embeds compact 350-character child chunks in Qdrant for sharp semantic matching while storing full 1,600-character parent blocks in SQLite (`WAL` mode) for rich LLM context.
4. **Two-Stage Funnel Retrieval + CPU Reranking**
   - Retrieves top-15 `active` child candidates via metadata-filtered vector search, reranks them locally on CPU with **FlashRank (`ms-marco-MiniLM-L-12-v2`)**, expands to parent context blocks, and synthesizes cited answers.

---

## System Architecture

```text
[Any File: PDF, DOCX, PPTX, XLSX, Code, CSV, HTML, Audio]
                          │
                          ▼
         1. SHA-256 Hash Check + Format Router
         (Docling / MarkItDown -> Normalized Markdown)
                          │
                          ▼
         2. Three-Tier Ingestion Gatekeeper
         ├── Exact File / >=0.96 Similarity ──► Auto-Skip (0 Bloat)
         ├── 0.82–0.96 Overlap + NLI Conflict ──► Quarantine Old + HITL Queue
         └── Brand New Fact ──► Active Index
                          │
                          ▼
         3. Hybrid Storage Layer (Zero-Docker)
         ├── Qdrant Local Disk (256d MRL Child Vectors + Metadata)
         └── SQLite WAL Ledger (1600-char Parent Chunks + Prune Queue)
                          │
                          ▼
         4. Query & Synthesis Pipeline
         (Active Filter -> Top-15 ANN -> FlashRank Rerank -> Parent Expansion -> Cited LLM)
         