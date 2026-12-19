"""Exécute les 5 cas de test de la fiche-réponse et enregistre les résultats.

Usage : python evaluate.py   (résultats dans results/evaluation.md)
"""
import sys
from pathlib import Path

from rag.pipeline import answer_question

sys.stdout.reconfigure(encoding="utf-8")

TESTS = [
    ("T1 : explicite", "En quelle année l'architecture transformeur a-t-elle été introduite et dans quel article ?"),
    ("T2 : explicite", "Qu'est-ce que la génération augmentée de récupération (RAG) ?"),
    ("T3 : multi-passages", "Quel est le lien entre les plongements lexicaux, les transformeurs et les grands modèles de langage ?"),
    ("T4 : reformulation", "Comment fait-on pour qu'un modèle de langage s'appuie sur des documents externes au lieu de sa seule mémoire ?"),
    ("T5 : absente", "Quelle est la recette traditionnelle du couscous tunisien ?"),
]


def main() -> None:
    out = ["# Résultats d'évaluation\n"]
    for name, q in TESTS:
        r = answer_question(q)
        srcs = "; ".join(f"[{s['ref']}] {s['source']} p.{s['pages']}" for s in r["sources"]) or "aucune"
        top = "\n".join(f"  - {c['id']} (sim={c['score']:.3f}{'' if c['relevant'] else ', hors seuil'})"
                        for c in r["chunks"])
        block = (f"## {name}\n**Question :** {q}\n\n**Réponse générée ({r['model']}) :**\n\n"
                 f"{r['answer']}\n\n**Sources citées :** {srcs}\n\n**Top-k récupérés :**\n{top}\n")
        print(block)
        out.append(block)
    Path("results").mkdir(exist_ok=True)
    Path("results/evaluation.md").write_text("\n".join(out), encoding="utf-8")
    print("-> results/evaluation.md")


if __name__ == "__main__":
    main()
