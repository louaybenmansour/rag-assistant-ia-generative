"""Étape 4 : calcul des embeddings (Sentence Transformers, modèle multilingual-e5).

Les modèles E5 attendent un préfixe : « passage: » pour les documents, « query: » pour les questions.
"""
from functools import lru_cache

from sentence_transformers import SentenceTransformer

from .config import EMBEDDING_MODEL

PASSAGE_PREFIX = "passage: " if "e5" in EMBEDDING_MODEL else ""
QUERY_PREFIX = "query: " if "e5" in EMBEDDING_MODEL else ""


@lru_cache(maxsize=1)
def get_embedding_model(model_name: str = EMBEDDING_MODEL) -> SentenceTransformer:
    """Charge (une seule fois) le modèle d'embedding."""
    return SentenceTransformer(model_name)


def _encode(texts: list[str]) -> list[list[float]]:
    vectors = get_embedding_model().encode(
        texts, batch_size=16, normalize_embeddings=True, show_progress_bar=False
    )
    return vectors.tolist()


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Calcule les embeddings normalisés (L2) des chunks."""
    return _encode([PASSAGE_PREFIX + t for t in texts])


def embed_query(question: str) -> list[float]:
    """Vectorise une question avec le même modèle que les chunks."""
    return _encode([QUERY_PREFIX + question])[0]


def embedding_dimension() -> int:
    return get_embedding_model().get_sentence_embedding_dimension()
