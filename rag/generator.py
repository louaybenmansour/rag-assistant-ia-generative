"""Étape 8 : génération de la réponse avec un LLM (Groq ou Ollama) et extraction des sources."""
import os
import re

from .config import (GROQ_MODEL, LLM_PROVIDER, LLM_TEMPERATURE, NO_ANSWER_MESSAGE,
                     OLLAMA_MODEL)


def call_llm(messages: list[dict], provider: str = LLM_PROVIDER) -> tuple[str, str]:
    """Envoie les messages au LLM choisi. Renvoie (texte, identifiant du modèle)."""
    if provider == "groq":
        from groq import Groq

        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise RuntimeError("GROQ_API_KEY absente : renseignez-la dans .env ou utilisez "
                               "LLM_PROVIDER=ollama.")
        client = Groq(api_key=api_key)
        resp = client.chat.completions.create(
            model=GROQ_MODEL, messages=messages, temperature=LLM_TEMPERATURE
        )
        return normalize_citations(resp.choices[0].message.content), f"groq/{GROQ_MODEL}"

    if provider == "ollama":
        import ollama

        resp = ollama.chat(model=OLLAMA_MODEL, messages=messages,
                           options={"temperature": LLM_TEMPERATURE})
        return normalize_citations(resp["message"]["content"]), f"ollama/{OLLAMA_MODEL}"

    raise ValueError(f"Fournisseur LLM inconnu : {provider}")


def normalize_citations(text: str) -> str:
    """Uniformise les citations : certains modèles écrivent 【1】 au lieu de [1]."""
    return text.replace("【", "[").replace("】", "]").strip()


def is_no_answer(answer: str) -> bool:
    return NO_ANSWER_MESSAGE.lower()[:60] in answer.lower()


def extract_sources(answer: str, chunks: list[dict]) -> list[dict]:
    """Associe les citations [n] présentes dans la réponse aux chunks correspondants."""
    if is_no_answer(answer):
        return []
    # Accepte [1], [1, 3], [1][3]
    cited = sorted({int(n) for group in re.findall(r"\[([\d,;\s]+)\]", answer)
                    for n in re.findall(r"\d+", group)})
    sources = []
    for n in cited:
        if 1 <= n <= len(chunks):
            m = chunks[n - 1]["metadata"]
            sources.append({"ref": n, "title": m["title"], "source": m["source"],
                            "page": m["page"], "pages": m["pages"], "url": m["url"], "chunk_id": m["chunk_id"]})
    return sources
