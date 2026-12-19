"""Étape 7 : augmentation du contexte — construction du prompt à partir des chunks récupérés."""
from .config import NO_ANSWER_MESSAGE

SYSTEM_PROMPT = f"""Tu es un assistant documentaire spécialisé en intelligence artificielle générative.
Règles strictes :
1. Réponds UNIQUEMENT à partir des extraits fournis dans le CONTEXTE ; n'utilise aucune connaissance externe.
2. Cite tes sources après chaque information sous la forme [n] (numéro de l'extrait).
3. Si le contexte ne contient pas l'information nécessaire, réponds exactement :
   "{NO_ANSWER_MESSAGE}" et ne cite aucune source.
4. Réponds en français, de manière claire et concise."""

USER_TEMPLATE = """CONTEXTE :
{context}

QUESTION : {question}

RÉPONSE (avec citations [n]) :"""


def format_context(chunks: list[dict]) -> str:
    """Numérote chaque chunk et indique sa source (document + page)."""
    blocks = []
    for i, c in enumerate(chunks, start=1):
        m = c["metadata"]
        blocks.append(f"[{i}] (source : {m['title']}, page(s) {m['pages']})\n{c['text']}")
    return "\n\n".join(blocks)


def build_prompt(question: str, chunks: list[dict]) -> list[dict]:
    """Construit les messages (system + user) envoyés au LLM."""
    return [
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": USER_TEMPLATE.format(context=format_context(chunks),
                                                         question=question)},
    ]
