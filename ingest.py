"""Construit l'index vectoriel et affiche les résultats intermédiaires du pipeline.

Usage : python ingest.py
"""
import sys
from collections import Counter

from rag.config import CHUNK_OVERLAP, CHUNK_SIZE, CORPUS_DIR, EMBEDDING_MODEL
from rag.loader import load_raw_text
from rag.pipeline import ingest

sys.stdout.reconfigure(encoding="utf-8")


def section(title: str) -> None:
    print(f"\n{'=' * 80}\n{title}\n{'=' * 80}")


def main() -> None:
    result = ingest(verbose=False)
    raw_pages, pages, chunks, stats = (result[k] for k in ("raw_pages", "pages", "chunks", "stats"))

    section("1. LOADING — documents chargés")
    per_doc = Counter(p.metadata["source"] for p in raw_pages)
    for src, n in per_doc.items():
        title = next(p.metadata["title"] for p in raw_pages if p.metadata["source"] == src)
        print(f"- {src:45s} {n:2d} pages  | {title}")
    print(f"Total : {len(per_doc)} documents, {len(raw_pages)} pages")

    section("2. PARSING & PREPROCESSING — exemple (document 1, page 2)")
    first = raw_pages[1]
    print("--- Texte brut (get_text par défaut), page 2 : fin de page ---")
    print(load_raw_text(CORPUS_DIR / first.metadata["source"], 2)[-400:])
    print("--- Texte après parsing structuré + nettoyage, page 2 : fin de page ---")
    page2 = next(p for p in pages if p.metadata == first.metadata)
    print(page2.text[-400:])
    print(f"\nPages conservées après nettoyage : {len(pages)} / {len(raw_pages)} "
          f"(sections Références/Bibliographie retirées)")

    section("3. CHUNKING & METADATA")
    print(f"RecursiveCharacterTextSplitter | chunk_size={CHUNK_SIZE} | "
          f"chunk_overlap={CHUNK_OVERLAP} | unité=caractères")
    print(f"Nombre total de chunks : {len(chunks)}")
    for c in (chunks[0], chunks[len(chunks) // 2]):
        print(f"\n[{c['id']}] métadonnées = {c['metadata']}")
        print(c["text"])

    section("4-5. EMBEDDINGS & INDEXING")
    print(f"Modèle d'embedding : {EMBEDDING_MODEL}")
    print(f"Vector store : ChromaDB, collection '{stats['collection']}', index {stats['index']}")
    print(f"Vecteurs indexés : {stats['count']} | dimension : {stats['dimension']}")


if __name__ == "__main__":
    main()
