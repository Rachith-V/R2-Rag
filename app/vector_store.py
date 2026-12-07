import math
import ollama
from qdrant_client import QdrantClient, models
from app.config import settings


def _create_qdrant_client() -> QdrantClient:
    if settings.QDRANT_MODE == "server":
        return QdrantClient(url=settings.QDRANT_URL)
    return QdrantClient(path=settings.QDRANT_LOCAL_PATH)


client = _create_qdrant_client()


def init_qdrant() -> None:
    if client.collection_exists(settings.COLLECTION_NAME):
        return

    client.create_collection(
        collection_name=settings.COLLECTION_NAME,
        vectors_config=models.VectorParams(
            size=settings.EMBED_DIM,
            distance=models.Distance.COSINE,
            on_disk=True,
        ),
        # 4x RAM compression via INT8 quantization (active automatically in server mode)
        quantization_config=models.ScalarQuantization(
            scalar=models.ScalarQuantizationConfig(
                type=models.ScalarType.INT8,
                quantile=0.99,
                always_ram=True,
            )
        ),
    )

    # Payload indexes for instant metadata pre-filtering at scale
    client.create_payload_index(
        collection_name=settings.COLLECTION_NAME,
        field_name="status",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )
    client.create_payload_index(
        collection_name=settings.COLLECTION_NAME,
        field_name="source_type",
        field_schema=models.PayloadSchemaType.KEYWORD,
    )


def embed_text(text: str, is_query: bool = False) -> list[float]:
    """Generates a Matryoshka-truncated (256d), L2-normalized embedding via Ollama."""
    prefix = "search_query: " if is_query else "search_document: "
    resp = ollama.embed(model=settings.EMBED_MODEL, input=f"{prefix}{text}")
    vec = resp["embeddings"][0][: settings.EMBED_DIM]

    norm = math.sqrt(sum(x * x for x in vec))
    return [x / norm for x in vec] if norm > 0 else vec


def search_vectors(
    query_vec: list[float],
    limit: int = 10,
    status_filter: list[str] | None = None,
    source_type: str | None = None,
):
    must_conditions = []
    if status_filter:
        must_conditions.append(
            models.FieldCondition(
                key="status", match=models.MatchAny(any=status_filter)
            )
        )
    if source_type:
        must_conditions.append(
            models.FieldCondition(
                key="source_type", match=models.MatchValue(value=source_type)
            )
        )

    query_filter = models.Filter(must=must_conditions) if must_conditions else None

    return client.query_points(
        collection_name=settings.COLLECTION_NAME,
        query=query_vec,
        query_filter=query_filter,
        limit=limit,
        search_params=models.SearchParams(
            quantization=models.QuantizationSearchParams(
                ignore=False,
                rescore=True,
                oversampling=2.5,
            )
        ),
    ).points


def upsert_vector(point_id: str, vector: list[float], payload: dict) -> None:
    client.upsert(
        collection_name=settings.COLLECTION_NAME,
        points=[
            models.PointStruct(
                id=point_id,
                vector=vector,
                payload=payload,
            )
        ],
    )


def update_point_status(point_id: str, new_status: str) -> None:
    client.set_payload(
        collection_name=settings.COLLECTION_NAME,
        payload={"status": new_status},
        points=[point_id],
    )


def delete_point(point_id: str) -> None:
    client.delete(
        collection_name=settings.COLLECTION_NAME,
        points_selector=models.PointIdsList(points=[point_id]),
    )