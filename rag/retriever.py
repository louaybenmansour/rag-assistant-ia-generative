"""Étape 6 : vectorisation de la question et recherche des Top-k chunks."""
from .config import MAX_DISTANCE, TOP_K
from .embeddings import embed_query
from .vector_store import get_collection


def retrieve(question: str, k: int = TOP_K) -> list[dict]:
    """Renvoie les k chunks les plus proches (similarité cosinus) avec leur score.

    Chaque résultat : {"id", "text", "metadata", "distance", "score", "relevant"}.
    """
    collection = get_collection()
    res = collection.query(
        query_embeddings=[embed_query(question)],
        n_results=k,
        include=["documents", "metadatas", "distances"],
    )
    results = []
    for cid, doc, meta, dist in zip(
        res["ids"][0], res["documents"][0], res["metadatas"][0], res["distances"][0]
    ):
        results.append(
            {
                "id": cid,
                "text": doc,
                "metadata": meta,
                "distance": round(dist, 4),
                "score": round(1 - dist, 4),  # similarité cosinus
                "relevant": dist <= MAX_DISTANCE,
            }
        )
    return results
