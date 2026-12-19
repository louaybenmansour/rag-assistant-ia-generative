"""Orchestration : ingestion (étapes 1-5) et question-réponse (étapes 6-8)."""
import time

from .chunking import chunk_documents
from .config import NO_ANSWER_MESSAGE, TOP_K
from .generator import call_llm, extract_sources, is_no_answer
from .loader import load_documents, preprocess_documents
from .prompt import build_prompt
from .retriever import retrieve
from .vector_store import build_index, index_stats


def ingest(verbose: bool = True) -> dict:
    """Loading -> Parsing -> Chunking -> Embeddings -> Indexing."""
    raw_pages = load_documents()
    pages = preprocess_documents(raw_pages)
    chunks = chunk_documents(pages)
    build_index(chunks)
    stats = index_stats()
    if verbose:
        print(f"Pages chargées : {len(raw_pages)} | pages après nettoyage : {len(pages)} | "
              f"chunks : {len(chunks)} | vecteurs indexés : {stats['count']} "
              f"(dimension {stats['dimension']})")
    return {"raw_pages": raw_pages, "pages": pages, "chunks": chunks, "stats": stats}


def answer_question(question: str, k: int = TOP_K, provider: str | None = None) -> dict:
    """Retrieval -> Context augmentation -> Answer generation."""
    t0 = time.time()
    chunks = retrieve(question, k=k)
    relevant = [c for c in chunks if c["relevant"]]

    if not relevant:  # garde-fou : aucun chunk suffisamment proche -> pas d'appel au LLM
        return {"question": question, "answer": NO_ANSWER_MESSAGE, "sources": [],
                "chunks": chunks, "model": None, "insufficient": True,
                "elapsed": round(time.time() - t0, 2)}

    messages = build_prompt(question, relevant)
    answer, model = call_llm(messages, provider) if provider else call_llm(messages)
    sources = extract_sources(answer, relevant)
    return {"question": question, "answer": answer, "sources": sources, "chunks": chunks,
            "used_chunks": relevant, "prompt": messages, "model": model,
            "insufficient": is_no_answer(answer), "elapsed": round(time.time() - t0, 2)}
