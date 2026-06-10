"""Ingestion: embed each KB document and upsert into Qdrant.

Chunking strategy: one chunk per document. Each doc is 1-3 atomic sentences,
so splitting would fracture facts like "500 calls ... $0.004 per call" across
chunks and break both retrieval and conflict resolution. Only the content text
is embedded; id / last_updated / topic live in the payload for ranking and
citation, not similarity.
"""
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

from app import config
from app.kb import DOCUMENTS, Document


def embed(texts: list[str]) -> list[list[float]]:
    """Embed a batch of texts with the configured OpenAI model."""
    resp = config.openai_client().embeddings.create(
        model=config.EMBEDDING_MODEL, input=texts
    )
    return [item.embedding for item in resp.data]


def build_client() -> QdrantClient:
    """Create a Qdrant client. ':memory:' = in-process, else a server URL."""
    if config.QDRANT_URL == ":memory:":
        return QdrantClient(":memory:")
    return QdrantClient(url=config.QDRANT_URL)


def ingest(client: QdrantClient, documents: list[Document] | None = None) -> None:
    """(Re)create the collection and upsert all documents with their payload."""
    documents = documents if documents is not None else DOCUMENTS

    # delete + create instead of deprecated recreate_collection (qdrant-client >= 1.9)
    if client.collection_exists(config.COLLECTION_NAME):
        client.delete_collection(config.COLLECTION_NAME)
    client.create_collection(
        collection_name=config.COLLECTION_NAME,
        vectors_config=VectorParams(
            size=config.EMBEDDING_DIM, distance=Distance.COSINE
        ),
    )

    vectors = embed([doc.text for doc in documents])
    points = [
        PointStruct(
            id=idx,
            vector=vector,
            payload={
                "id": doc.id,
                "last_updated": doc.last_updated,
                "topic": doc.topic,
                "text": doc.text,
            },
        )
        for idx, (doc, vector) in enumerate(zip(documents, vectors))
    ]
    client.upsert(collection_name=config.COLLECTION_NAME, points=points)
