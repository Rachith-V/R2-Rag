import hashlib
from pathlib import Path
from docling.document_converter import DocumentConverter
from markitdown import MarkItDown
from app.config import settings

docling_converter = DocumentConverter()
md_converter = MarkItDown()

DOCLING_EXTS = {".pdf", ".docx", ".pptx", ".xlsx", ".png", ".jpg", ".jpeg"}
CODE_EXTS = {".py", ".js", ".ts", ".java", ".cpp", ".c", ".go", ".rs", ".sql", ".sh"}


def compute_file_hash(file_path: str) -> str:
    """Computes a streaming SHA-256 hash so identical files are rejected instantly."""
    hasher = hashlib.sha256()
    with open(file_path, "rb") as f:
        for block in iter(lambda: f.read(65536), b""):
            hasher.update(block)
    return hasher.hexdigest()


def parse_to_markdown(file_path: str) -> tuple[str, str]:
    """
    Routes any supported file format to its optimal parser and returns:
    (normalized_markdown, source_type)
    """
    ext = Path(file_path).suffix.lower()

    if ext in DOCLING_EXTS:
        result = docling_converter.convert(file_path)
        return result.document.export_to_markdown(), ext.lstrip(".")

    if ext in CODE_EXTS:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            code = f.read()
        lang = ext.lstrip(".")
        return f"```{lang}\n{code}\n```", "code"

    if ext in {".md", ".txt"}:
        with open(file_path, "r", encoding="utf-8", errors="ignore") as f:
            return f.read(), ext.lstrip(".")

    # Fallback for HTML, CSV, JSON, EML, EPUB, Audio, etc.
    result = md_converter.convert(file_path)
    return result.text_content or "", ext.lstrip(".") or "other"


def _split_with_boundary(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Splits text while trying to snap to paragraph or sentence boundaries."""
    chunks = []
    start = 0
    text_len = len(text)

    while start < text_len:
        end = min(start + chunk_size, text_len)
        if end < text_len:
            # Prefer breaking on double newline, single newline, or period
            for sep in ("\n\n", "\n", ". ", " "):
                split_idx = text.rfind(sep, start + int(chunk_size * 0.5), end)
                if split_idx != -1:
                    end = split_idx + len(sep)
                    break

        piece = text[start:end].strip()
        if piece:
            chunks.append(piece)

        if end >= text_len:
            break
        start = max(end - overlap, start + 1)

    return chunks


def create_parent_child_chunks(markdown_text: str) -> list[dict]:
    """
    Creates two-tier chunks:
    - Parent chunks (~1600 chars) stored in SQLite for full LLM context.
    - Child chunks (~350 chars) embedded in Qdrant for high-precision retrieval.
    """
    clean_text = markdown_text.strip()
    if not clean_text:
        return []

    parent_texts = _split_with_boundary(
        clean_text, settings.PARENT_CHUNK_SIZE, settings.CHUNK_OVERLAP
    )

    hierarchy = []
    for p_text in parent_texts:
        raw_children = _split_with_boundary(
            p_text, settings.CHILD_CHUNK_SIZE, settings.CHUNK_OVERLAP
        )
        # Filter out tiny noise fragments (< 40 chars)
        valid_children = [c for c in raw_children if len(c) >= 40]
        if valid_children:
            hierarchy.append({"parent_text": p_text, "children": valid_children})

    return hierarchy