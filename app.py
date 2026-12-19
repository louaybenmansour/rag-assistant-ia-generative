"""Interface Streamlit de l'assistant documentaire RAG.

Usage : streamlit run app.py
"""
from collections import Counter

import pandas as pd
import streamlit as st

from rag import config
from rag.pipeline import answer_question, ingest
from rag.vector_store import index_stats

st.set_page_config(page_title="Assistant RAG — IA générative", page_icon="📚", layout="wide")

# ------------------------------------------------------------------ Sidebar
with st.sidebar:
    st.header("⚙️ Paramètres")
    provider = st.selectbox("Fournisseur LLM", ["groq", "ollama"],
                            index=0 if config.LLM_PROVIDER == "groq" else 1)
    top_k = st.slider("Top-k chunks", 1, 10, config.TOP_K)
    diagnostic = st.toggle("Mode diagnostic (chunks récupérés)", value=True)

    st.divider()
    st.subheader("📚 Corpus")
    stats = index_stats()
    if stats["count"] == 0:
        st.warning("Index vide : cliquez sur « Indexer le corpus ».")
    else:
        st.caption(f"{stats['count']} vecteurs · dimension {stats['dimension']} · {stats['index']}")
    for fname, (title, url) in config.SOURCES.items():
        st.markdown(f"- [{title}]({url})")
    if st.button("🔄 Indexer le corpus"):
        with st.spinner("Chargement, chunking, embeddings, indexation…"):
            res = ingest(verbose=False)
        per_doc = Counter(c["metadata"]["source"] for c in res["chunks"])
        st.success(f"{len(res['raw_pages'])} pages → {len(res['chunks'])} chunks indexés")
        st.dataframe(pd.DataFrame(per_doc.items(), columns=["document", "chunks"]),
                     hide_index=True)
        st.rerun()

    if st.button("🗑️ Effacer l'historique"):
        st.session_state.history = []
        st.rerun()

# ------------------------------------------------------------------ Main
st.title("📚 Assistant documentaire — IA générative")
st.caption("Questions sur le RAG, les grands modèles de langage, les transformeurs et les "
           "plongements lexicaux. Réponses fondées uniquement sur le corpus, avec sources.")

if "history" not in st.session_state:
    st.session_state.history = []


def render_turn(turn: dict, show_chunks: bool) -> None:
    with st.chat_message("user"):
        st.markdown(turn["question"])
    with st.chat_message("assistant"):
        if turn.get("error"):
            st.error(turn["error"])
            return
        if turn["insufficient"]:
            st.warning(turn["answer"])
        else:
            st.markdown(turn["answer"])
        if turn["sources"]:
            st.markdown("**Sources :**")
            for s in turn["sources"]:
                st.markdown(f"- [{s['ref']}] {s['title']} — page(s) {s['pages']} "
                            f"([lien]({s['url']}))")
        st.caption(f"Modèle : {turn['model'] or 'aucun (pas de contexte pertinent)'} · "
                   f"{turn['elapsed']} s")
        if show_chunks:
            with st.expander(f"🔍 Diagnostic : {len(turn['chunks'])} chunks récupérés (Top-k)"):
                for i, c in enumerate(turn["chunks"], start=1):
                    m = c["metadata"]
                    flag = "✅" if c["relevant"] else "⛔ hors seuil"
                    st.markdown(f"**#{i} — {m['title']}, page(s) {m['pages']}** · "
                                f"`{c['id']}` · similarité = {c['score']:.3f} {flag}")
                    st.text(c["text"])


for turn in st.session_state.history:
    render_turn(turn, diagnostic)

question = st.chat_input("Posez votre question sur le corpus…")
if question:
    try:
        with st.spinner("Recherche et génération…"):
            turn = answer_question(question, k=top_k, provider=provider)
    except Exception as e:  # erreur LLM (clé absente, Ollama arrêté…)
        turn = {"question": question, "error": f"Erreur : {e}"}
    st.session_state.history.append(turn)
    render_turn(turn, diagnostic)
