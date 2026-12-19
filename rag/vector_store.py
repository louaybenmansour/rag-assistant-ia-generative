"""Étape 5 : indexation et stockage des vecteurs dans ChromaDB (persistant, index HNSW cosinus)."""
import chromadb

from .config import CHROMA_DIR, COLLECTION_NAME
from .embeddings import embed_texts


def get_client() -> chromadb.ClientAPI:
    return chromadb.PersistentClient(path=str(CHROMA_DIR))


def get_collection(client: chromadb.ClientAPI | None = None):
    client = client or get_client()
    return client.get_or_create_collection(
        name=COLLECTION_NAME, metadata={"hnsw:space": "cosine"}
    )


def build_index(chunks: list[dict]):
    """(Re)construit la collection Chroma à partir des chunks : embeddings + stockage."""
    client = get_client()
    try:
        client.delete_collection(COLLECTION_NAME)
    except Exception:
        pass  # collection inexistante
    collection = get_collection(client)
    embeddings = embed_texts([c["text"] for c in chunks])
    collection.add(
        ids=[c["id"] for c in chunks],
        documents=[c["text"] for c in chunks],
        metadatas=[c["metadata"] for c in chunks],
        embeddings=embeddings,
    )
    return collection


def index_stats() -> dict:
    """Nombre de vecteurs indexés et dimension (pour diagnostic)."""
    collection = get_collection()
    count = collection.count()
    dim = None
    if count:
        sample = collection.get(limit=1, include=["embeddings"])
        dim = len(sample["embeddings"][0])
    return {"collection": COLLECTION_NAME, "count": count, "dimension": dim,
            "index": "HNSW (distance cosinus)"}
