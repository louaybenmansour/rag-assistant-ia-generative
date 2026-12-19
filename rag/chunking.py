"""Étape 3 : découpage en chunks avec conservation des métadonnées (document, page(s), id)."""
import bisect
from itertools import groupby

from langchain_text_splitters import RecursiveCharacterTextSplitter

from .config import CHUNK_OVERLAP, CHUNK_SIZE
from .loader import Page

MIN_CHUNK_CHARS = 120  # en dessous (ex. un titre seul), le morceau est fusionné avec le suivant


def _join_pages(pages: list[Page]) -> tuple[str, list[int], list[int]]:
    """Concatène les pages d'un document ; renvoie le texte, les offsets de début et les n° de page.

    Une phrase coupée par un saut de page est recollée (espace) ; sinon on sépare par un paragraphe.
    """
    text, starts, numbers = "", [], []
    for p in pages:
        if text:
            text += "\n\n" if text.rstrip().endswith((".", "!", "?", ":", "»")) else " "
        starts.append(len(text))
        numbers.append(p.metadata["page"])
        text += p.text
    return text, starts, numbers


def chunk_documents(
    pages: list[Page], chunk_size: int = CHUNK_SIZE, chunk_overlap: int = CHUNK_OVERLAP
) -> list[dict]:
    """Découpe chaque document en chunks (taille en caractères) et attache les métadonnées.

    Renvoie une liste de dicts : {"id", "text", "metadata"}.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        length_function=len,
        separators=["\n\n", "\n", ". ", "; ", ", ", " ", ""],
        keep_separator="end",
        add_start_index=True,
    )
    chunks: list[dict] = []
    for src, doc_pages in groupby(pages, key=lambda p: p.metadata["source"]):
        doc_pages = list(doc_pages)
        text, starts, numbers = _join_pages(doc_pages)
        base_meta = {k: v for k, v in doc_pages[0].metadata.items() if k != "page"}

        pieces, carry, carry_start = [], "", None
        for d in splitter.create_documents([text]):
            start = d.metadata["start_index"] if carry_start is None else carry_start
            content = (carry + "\n" + d.page_content).strip() if carry else d.page_content.strip()
            if len(content) < MIN_CHUNK_CHARS:
                carry, carry_start = content, start  # titre isolé -> préfixe du chunk suivant
                continue
            pieces.append((start, content))
            carry, carry_start = "", None
        if carry:
            pieces.append((carry_start, carry))

        for j, (start, content) in enumerate(pieces):
            end = start + len(content)
            p_start = numbers[bisect.bisect_right(starts, start) - 1]
            p_end = numbers[bisect.bisect_right(starts, max(start, end - 1)) - 1]
            chunk_id = f"{src.removesuffix('.pdf')}_c{j:03d}"
            chunks.append(
                {
                    "id": chunk_id,
                    "text": content,
                    "metadata": {
                        **base_meta,
                        "page": p_start,
                        "pages": str(p_start) if p_start == p_end else f"{p_start}-{p_end}",
                        "chunk_index": j,
                        "chunk_id": chunk_id,
                        "n_chars": len(content),
                    },
                }
            )
    return chunks
