from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    # Storage Mode: "local" (zero-Docker embedded disk) or "server" (remote/Docker Qdrant)
    QDRANT_MODE: str = "local"
    QDRANT_LOCAL_PATH: str = "./data/qdrant_db"
    QDRANT_URL: str = "http://localhost:6333"
    COLLECTION_NAME: str = "r2_rag_chunks"
    SQLITE_PATH: str = "./data/r2_rag.db"

    # Models
    EMBED_MODEL: str = "nomic-embed-text"
    EMBED_DIM: int = 256  # Matryoshka truncated dimension (3x smaller than 768d)
    LLM_MODEL: str = "qwen2.5:7b"

    # Gatekeeper Thresholds
    EXACT_DUP_THRESHOLD: float = 0.96       # >= 0.96: Exact duplicate -> auto-skip
    CONFLICT_CHECK_THRESHOLD: float = 0.82  # 0.82 - 0.96: Same topic -> run NLI conflict/outdated check

    # Parent-Child Chunking Sizes (in characters)
    PARENT_CHUNK_SIZE: int = 1600
    CHILD_CHUNK_SIZE: int = 350
    CHUNK_OVERLAP: int = 50

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")


settings = Settings()