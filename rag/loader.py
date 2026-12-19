"""Étapes 1 et 2 : chargement des fichiers et parsing / prétraitement du texte."""
import re
import unicodedata
from dataclasses import dataclass, field
from pathlib import Path

import pymupdf  # PyMuPDF

from .config import CORPUS_DIR, SOURCES

BODY_MIN_SIZE = 11.5  # en dessous : exposants (appels de note, 9.6 pt) et légendes d'images (10 pt)
HEADING_MIN_SIZE = 13.5  # au-dessus : titres de sections


@dataclass
class Page:
    """Texte d'une page avec ses métadonnées."""

    text: str
    metadata: dict = field(default_factory=dict)


# ---------------------------------------------------------------- 1. Loading
def load_documents(corpus_dir: Path = CORPUS_DIR) -> list[Page]:
    """Charge tous les PDF du corpus et renvoie une liste de pages (texte extrait + métadonnées)."""
    pages: list[Page] = []
    for path in sorted(Path(corpus_dir).glob("*.pdf")):
        title, url = SOURCES.get(path.name, (path.stem, ""))
        with pymupdf.open(path) as doc:
            for i, page in enumerate(doc, start=1):
                pages.append(
                    Page(
                        text=extract_page_text(page),
                        metadata={
                            "source": path.name,
                            "title": title,
                            "url": url,
                            "page": i,
                            "total_pages": doc.page_count,
                        },
                    )
                )
    return pages


def load_raw_text(path: Path, page_number: int) -> str:
    """Texte brut d'une page (get_text par défaut), pour comparaison avant/après parsing."""
    with pymupdf.open(path) as doc:
        return doc[page_number - 1].get_text("text")


# ------------------------------------------------- 2. Parsing & Preprocessing
def extract_page_text(page: "pymupdf.Page") -> str:
    """Parsing structuré : lit les spans dans l'ordre de lecture et filtre selon la taille de police.

    - corps du texte (≥ 11.5 pt) conservé ;
    - titres (≥ 13.5 pt) isolés dans leur propre paragraphe ;
    - exposants d'appels de note et légendes d'images (< 11.5 pt) supprimés.
    """
    out: list[str] = []
    for block in page.get_text("dict", sort=True)["blocks"]:
        for line in block.get("lines", []):
            spans = [s for s in line["spans"] if s["size"] >= BODY_MIN_SIZE]
            text = "".join(s["text"] for s in spans)
            if not text.strip():
                continue
            if max(s["size"] for s in spans) >= HEADING_MIN_SIZE:
                out.append(f"\n\n{text.strip()}\n\n")
            else:
                out.append(text + "\n")
    return "".join(out)


_REFERENCES_HEADINGS = re.compile(
    r"^\s*(Notes et références|Notes|Références|Bibliographie|Liens externes|Voir aussi)\s*$",
    re.MULTILINE,
)


def clean_text(text: str) -> str:
    """Nettoie le texte extrait d'une page PDF."""
    text = unicodedata.normalize("NFC", text)
    text = text.replace("­", "")  # tirets conditionnels
    text = text.replace(" ", " ").replace(" ", " ")  # espaces insécables
    text = text.replace("’", "'")
    text = re.sub(r"\[\s*(\d+|[a-z]|note \d+|réf\. nécessaire)\s*\]", "", text)  # appels [12]
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # césure en fin de ligne
    text = re.sub(r"[ \t]+", " ", text)
    text = re.sub(r" *\n *", "\n", text)
    # Recolle les lignes d'un même paragraphe (un \n isolé = simple retour à la ligne du PDF)
    text = re.sub(r"(?<!\n)\n(?!\n)", " ", text)
    text = re.sub(r" +([.,)])", r"\1", text)  # espace laissé avant la ponctuation par un exposant
    text = re.sub(r" {2,}", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def preprocess_documents(pages: list[Page]) -> list[Page]:
    """Nettoie chaque page et supprime les sections de fin (références, liens externes...)."""
    cleaned: list[Page] = []
    in_references: dict[str, bool] = {}
    for p in pages:
        src = p.metadata["source"]
        if in_references.get(src):
            continue  # tout ce qui suit la section « Notes et références » est ignoré
        raw = p.text
        m = _REFERENCES_HEADINGS.search(raw)
        if m:
            raw = raw[: m.start()]
            in_references[src] = True
        text = clean_text(raw)
        if len(text) > 50:
            cleaned.append(Page(text=text, metadata=dict(p.metadata)))
    return cleaned
