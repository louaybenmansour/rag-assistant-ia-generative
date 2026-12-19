"""Configuration centrale du pipeline RAG (valeurs surchargeables via .env)."""
import os
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

ROOT_DIR = Path(__file__).resolve().parent.parent
CORPUS_DIR = ROOT_DIR / "data" / "corpus"
CHROMA_DIR = ROOT_DIR / "data" / "chroma_db"
COLLECTION_NAME = "corpus_ia_generative"

# Chunking (unité : caractères)
CHUNK_SIZE = int(os.getenv("CHUNK_SIZE", 800))
CHUNK_OVERLAP = int(os.getenv("CHUNK_OVERLAP", 150))

# Embeddings (multilingue, adapté au français, dimension 768)
EMBEDDING_MODEL = os.getenv(
    "EMBEDDING_MODEL", "intfloat/multilingual-e5-base"
)

# Retrieval
TOP_K = int(os.getenv("TOP_K", 4))
# Distance cosinus maximale (1 - similarité) au-delà de laquelle un chunk est jugé non pertinent
MAX_DISTANCE = float(os.getenv("MAX_DISTANCE", 0.20))

# LLM : "groq" (API, clé requise) ou "ollama" (local)
LLM_PROVIDER = os.getenv("LLM_PROVIDER", "groq").lower()
GROQ_MODEL = os.getenv("GROQ_MODEL", "openai/gpt-oss-120b")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "gemma3:4b")
LLM_TEMPERATURE = float(os.getenv("LLM_TEMPERATURE", 0.1))

# Message standard en cas d'information insuffisante
NO_ANSWER_MESSAGE = (
    "Je ne dispose pas d'informations suffisantes dans le corpus pour répondre à cette question."
)

# Références des documents du corpus (fichier -> titre, URL d'origine)
SOURCES = {
    "01_generation_augmentee_recuperation.pdf": (
        "Génération augmentée de récupération (Wikipédia)",
        "https://fr.wikipedia.org/wiki/G%C3%A9n%C3%A9ration_augment%C3%A9e_de_r%C3%A9cup%C3%A9ration",
    ),
    "02_grand_modele_de_langage.pdf": (
        "Grand modèle de langage (Wikipédia)",
        "https://fr.wikipedia.org/wiki/Grand_mod%C3%A8le_de_langage",
    ),
    "03_transformeur.pdf": (
        "Transformeur (Wikipédia)",
        "https://fr.wikipedia.org/wiki/Transformeur",
    ),
    "04_plongement_lexical.pdf": (
        "Plongement lexical (Wikipédia)",
        "https://fr.wikipedia.org/wiki/Plongement_lexical",
    ),
}
