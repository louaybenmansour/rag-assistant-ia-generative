"""Interface Streamlit de l'assistant documentaire RAG.

Usage : streamlit run app.py
"""
import html
from collections import Counter

import pandas as pd
import streamlit as st

from rag import config
from rag.chunking import chunk_documents
from rag.loader import load_documents, load_raw_text, preprocess_documents
from rag.pipeline import answer_question, ingest
from rag.vector_store import index_stats

st.set_page_config(page_title="Assistant RAG · IA générative", page_icon="🧠", layout="wide")

EXAMPLES = [
    "Qu'est-ce que la génération augmentée de récupération (RAG) ?",
    "En quelle année l'architecture transformeur a-t-elle été introduite ?",
    "Qu'est-ce que le word embedding ?",
    "Quel est le lien entre les plongements lexicaux et les grands modèles de langage ?",
]

CSS = """
<style>
.block-container {padding-top: 2rem; padding-bottom: 2rem; max-width: 1250px;}
.hero {background: linear-gradient(120deg, #4F46E5 0%, #7C3AED 55%, #DB2777 100%);
  border-radius: 18px; padding: 26px 32px; color: #fff; margin-bottom: 18px;
  box-shadow: 0 10px 30px rgba(79,70,229,.25);}
.hero h1 {color: #fff; font-size: 2rem; margin: 0 0 6px 0; padding: 0;}
.hero p {margin: 0; opacity: .92; font-size: 1.02rem;}
.hero .tags {margin-top: 14px;}
.hero .tag {display: inline-block; background: rgba(255,255,255,.18); border: 1px solid rgba(255,255,255,.3);
  border-radius: 999px; padding: 3px 12px; margin: 0 6px 6px 0; font-size: .82rem;}
.kpi {background: #fff; border: 1px solid #E2E8F0; border-radius: 14px; padding: 14px 18px;
  box-shadow: 0 1px 3px rgba(15,23,42,.05);}
.kpi .v {font-size: 1.6rem; font-weight: 700; color: #4F46E5; line-height: 1.2;}
.kpi .l {font-size: .82rem; color: #64748B; text-transform: uppercase; letter-spacing: .04em;}
.src {display: flex; align-items: center; gap: 10px; background: #F1F5F9; border: 1px solid #E2E8F0;
  border-left: 4px solid #4F46E5; border-radius: 10px; padding: 8px 12px; margin: 6px 0; font-size: .93rem;}
.src .n {background: #4F46E5; color: #fff; border-radius: 6px; padding: 1px 8px; font-weight: 700; font-size: .8rem;}
.src a {margin-left: auto; font-size: .85rem;}
.chunk {background: #fff; border: 1px solid #E2E8F0; border-radius: 12px; padding: 12px 14px; margin: 10px 0;}
.chunk .head {display: flex; flex-wrap: wrap; align-items: center; gap: 8px; font-size: .9rem; margin-bottom: 6px;}
.chunk .rank {background: #EEF2FF; color: #4F46E5; border-radius: 6px; padding: 1px 8px; font-weight: 700;}
.chunk code {font-size: .78rem;}
.chunk .bar {height: 6px; border-radius: 999px; background: #E2E8F0; overflow: hidden; margin: 4px 0 8px 0;}
.chunk .bar span {display: block; height: 100%; background: linear-gradient(90deg, #4F46E5, #7C3AED);}
.chunk .txt {font-size: .86rem; color: #334155; white-space: pre-wrap; line-height: 1.45;}
.ok {color: #059669; font-weight: 600;} .ko {color: #DC2626; font-weight: 600;}
.muted {color: #64748B; font-size: .85rem;}
.step {font-weight: 700; color: #4F46E5; font-size: .8rem; text-transform: uppercase; letter-spacing: .05em;}
</style>
"""
st.markdown(CSS, unsafe_allow_html=True)


# ------------------------------------------------------------------ Données
@st.cache_data(show_spinner=False)
def pipeline_snapshot() -> dict:
    """Résultats intermédiaires des étapes 1 à 3 (pour l'onglet Pipeline)."""
    raw = load_documents()
    pages = preprocess_documents(raw)
    chunks = chunk_documents(pages)
    return {"raw": raw, "pages": pages, "chunks": chunks}


def kpi(col, value, label: str) -> None:
    col.markdown(f'<div class="kpi"><div class="v">{value}</div><div class="l">{label}</div></div>',
                 unsafe_allow_html=True)


def esc(text: str) -> str:
    return html.escape(str(text))


# ------------------------------------------------------------------ Barre latérale
stats = index_stats()
with st.sidebar:
    st.markdown("### 🧠 Assistant RAG")
    st.caption("IA générative · corpus Wikipédia FR")
    st.divider()
    st.markdown("**⚙️ Paramètres**")
    provider = st.selectbox("Fournisseur LLM", ["groq", "ollama"],
                            index=0 if config.LLM_PROVIDER == "groq" else 1,
                            format_func=lambda p: {"groq": f"Groq · {config.GROQ_MODEL}",
                                                   "ollama": f"Ollama · {config.OLLAMA_MODEL}"}[p])
    top_k = st.slider("Nombre de chunks récupérés (Top-k)", 1, 10, config.TOP_K)
    diagnostic = st.toggle("Mode diagnostic", value=True, help="Affiche les chunks récupérés et leur score")
    st.divider()
    st.markdown("**🗂️ Index vectoriel**")
    if stats["count"]:
        st.success(f"{stats['count']} vecteurs · dim. {stats['dimension']}", icon="✅")
    else:
        st.warning("Index vide : lancez l'indexation.", icon="⚠️")
    c1, c2 = st.columns(2)
    if c1.button("🔄 Indexer", width="stretch"):
        with st.spinner("Indexation…"):
            ingest(verbose=False)
        pipeline_snapshot.clear()
        st.rerun()
    if c2.button("🗑️ Historique", width="stretch", help="Effacer l'historique"):
        st.session_state.history = []
        st.rerun()
    st.divider()
    st.caption(f"Embeddings : {config.EMBEDDING_MODEL.split('/')[-1]}  \n"
               f"Vector store : ChromaDB (HNSW, cosinus)  \n"
               f"Seuil de similarité : {1 - config.MAX_DISTANCE:.2f}")

# ------------------------------------------------------------------ En-tête
snap = pipeline_snapshot()
st.markdown(
    '<div class="hero"><h1>🧠 Assistant documentaire · IA générative</h1>'
    "<p>Posez une question sur le RAG, les grands modèles de langage, les transformeurs ou les "
    "plongements lexicaux. Les réponses viennent uniquement du corpus et citent leurs sources.</p>"
    '<div class="tags"><span class="tag">📄 PyMuPDF</span><span class="tag">✂️ LangChain splitter</span>'
    '<span class="tag">🔢 multilingual-e5</span><span class="tag">🗄️ ChromaDB</span>'
    f'<span class="tag">🤖 {esc(config.GROQ_MODEL)}</span></div></div>',
    unsafe_allow_html=True,
)
k = st.columns(4)
kpi(k[0], len({p.metadata["source"] for p in snap["raw"]}), "Documents")
kpi(k[1], len(snap["raw"]), "Pages")
kpi(k[2], stats["count"] or len(snap["chunks"]), "Chunks indexés")
kpi(k[3], stats["dimension"] or "-", "Dimension")
st.write("")

tab_chat, tab_pipe, tab_about = st.tabs(["💬 Assistant", "🔬 Pipeline", "ℹ️ À propos"])

# ------------------------------------------------------------------ Onglet Assistant
if "history" not in st.session_state:
    st.session_state.history = []


def render_sources(sources: list[dict]) -> None:
    rows = "".join(
        f'<div class="src"><span class="n">{s["ref"]}</span><span><b>{esc(s["title"])}</b> · '
        f'page(s) {esc(s["pages"])}</span><a href="{esc(s["url"])}" target="_blank">ouvrir ↗</a></div>'
        for s in sources)
    st.markdown(f"**📎 Sources**{rows}", unsafe_allow_html=True)


def render_chunks(chunks: list[dict]) -> None:
    for i, c in enumerate(chunks, start=1):
        m = c["metadata"]
        state = ('<span class="ok">✓ retenu</span>' if c["relevant"]
                 else '<span class="ko">✗ sous le seuil</span>')
        st.markdown(
            f'<div class="chunk"><div class="head"><span class="rank">#{i}</span>'
            f'<b>{esc(m["title"])}</b><span class="muted">page(s) {esc(m["pages"])}</span>'
            f'<code>{esc(c["id"])}</code><span style="margin-left:auto">similarité '
            f'<b>{c["score"]:.3f}</b> · {state}</span></div>'
            f'<div class="bar"><span style="width:{max(0, min(1, c["score"])) * 100:.0f}%"></span></div>'
            f'<div class="txt">{esc(c["text"])}</div></div>',
            unsafe_allow_html=True)


def render_turn(turn: dict) -> None:
    with st.chat_message("user", avatar="🧑‍🎓"):
        st.markdown(turn["question"])
    with st.chat_message("assistant", avatar="🧠"):
        if turn.get("error"):
            st.error(turn["error"])
            return
        if turn["insufficient"]:
            st.warning(turn["answer"], icon="🚫")
        else:
            st.markdown(turn["answer"])
        if turn["sources"]:
            render_sources(turn["sources"])
        st.caption(f"⚡ {turn['model'] or 'LLM non appelé (aucun chunk au-dessus du seuil)'} · "
                   f"{turn['elapsed']} s")
        if diagnostic:
            with st.expander(f"🔍 Diagnostic · {len(turn['chunks'])} chunks récupérés (Top-k)"):
                render_chunks(turn["chunks"])


def ask(question: str) -> None:
    try:
        with st.spinner("Recherche des passages et génération de la réponse…"):
            turn = answer_question(question, k=top_k, provider=provider)
    except Exception as e:  # clé absente, Ollama arrêté, quota…
        turn = {"question": question, "error": f"Erreur : {e}"}
    st.session_state.history.append(turn)


with tab_chat:
    if not st.session_state.history:
        st.markdown("##### 💡 Exemples de questions")
        cols = st.columns(2)
        for i, q in enumerate(EXAMPLES):
            if cols[i % 2].button(q, key=f"ex{i}", width="stretch"):
                st.session_state.pending = q
                st.rerun()
    for turn in st.session_state.history:
        render_turn(turn)
    if pending := st.session_state.pop("pending", None):
        ask(pending)
        st.rerun()
    if question := st.chat_input("Posez votre question sur le corpus…"):
        ask(question)
        st.rerun()

# ------------------------------------------------------------------ Onglet Pipeline
with tab_pipe:
    raw, pages, chunks = snap["raw"], snap["pages"], snap["chunks"]

    st.markdown('<div class="step">Étape 1 · Loading</div>', unsafe_allow_html=True)
    st.markdown("#### 📄 Documents chargés")
    per_doc = Counter(p.metadata["source"] for p in raw)
    per_chunk = Counter(c["metadata"]["source"] for c in chunks)
    docs = pd.DataFrame([
        {"Fichier": src, "Titre": title.replace(" (Wikipédia)", ""), "Pages": per_doc.get(src, 0),
         "Chunks": per_chunk.get(src, 0), "Source": url}
        for src, (title, url) in config.SOURCES.items()])
    st.dataframe(docs, hide_index=True, width="stretch",
                 column_config={"Source": st.column_config.LinkColumn("Source", display_text="Wikipédia ↗")})
    st.caption(f"Total : {len(per_doc)} documents PDF · {len(raw)} pages")

    st.divider()
    st.markdown('<div class="step">Étape 2 · Parsing & preprocessing</div>', unsafe_allow_html=True)
    st.markdown("#### 🧹 Texte extrait : avant / après nettoyage")
    labels = {f"{t.replace(' (Wikipédia)', '')}": s for s, (t, _) in config.SOURCES.items()}
    c1, c2 = st.columns([3, 1])
    doc_label = c1.selectbox("Document", list(labels), index=0)
    src = labels[doc_label]
    page_no = c2.number_input("Page", 1, per_doc[src], 2 if per_doc[src] > 1 else 1)
    left, right = st.columns(2)
    with left:
        st.markdown("**Brut** · `page.get_text()`")
        st.code(load_raw_text(config.CORPUS_DIR / src, page_no)[-900:], language=None, wrap_lines=True)
    with right:
        st.markdown("**Nettoyé** · `extract_page_text()` + `clean_text()`")
        clean = next((p.text for p in pages
                      if p.metadata["source"] == src and p.metadata["page"] == page_no),
                     "(page retirée : section Références / Liens externes)")
        st.code(clean[-900:], language=None, wrap_lines=True)
    st.caption(f"Pages conservées après nettoyage : {len(pages)} / {len(raw)}")

    st.divider()
    st.markdown('<div class="step">Étape 3 · Chunking & metadata</div>', unsafe_allow_html=True)
    st.markdown("#### ✂️ Chunks et métadonnées")
    st.caption(f"RecursiveCharacterTextSplitter · chunk_size = {config.CHUNK_SIZE} · "
               f"chunk_overlap = {config.CHUNK_OVERLAP} · unité = caractères · "
               f"**{len(chunks)} chunks**")
    for c in (chunks[0], chunks[len(chunks) // 2]):
        with st.container(border=True):
            st.markdown(f"**`{c['id']}`**")
            st.json(c["metadata"], expanded=True)
            st.markdown(f'<div class="txt" style="font-size:.88rem">{esc(c["text"])}</div>',
                        unsafe_allow_html=True)

    st.divider()
    st.markdown('<div class="step">Étapes 4-5 · Embeddings & indexing</div>', unsafe_allow_html=True)
    st.markdown("#### 🗄️ Index vectoriel")
    s = st.columns(4)
    kpi(s[0], stats["count"], "Vecteurs indexés")
    kpi(s[1], stats["dimension"] or "-", "Dimension")
    kpi(s[2], "HNSW", "Type d'index")
    kpi(s[3], "cosinus", "Distance")
    st.caption(f"Modèle d'embedding : {config.EMBEDDING_MODEL} · ChromaDB, collection "
               f"« {stats['collection']} » (dossier data/chroma_db)")

# ------------------------------------------------------------------ Onglet À propos
with tab_about:
    st.markdown("#### 🏗️ Architecture du pipeline")
    st.markdown("""
| # | Étape | Module | Outil |
|---|---|---|---|
| 1 | Loading | `rag/loader.py` · `load_documents()` | PyMuPDF |
| 2 | Parsing & preprocessing | `rag/loader.py` · `extract_page_text()`, `clean_text()` | regex, filtrage par police |
| 3 | Chunking & metadata | `rag/chunking.py` · `chunk_documents()` | LangChain |
| 4 | Embeddings | `rag/embeddings.py` · `embed_texts()` | multilingual-e5-base |
| 5 | Indexing & storage | `rag/vector_store.py` · `build_index()` | ChromaDB |
| 6 | Retrieval | `rag/retriever.py` · `retrieve()` | similarité cosinus, Top-k |
| 7 | Context augmentation | `rag/prompt.py` · `build_prompt()` | prompt à extraits numérotés |
| 8 | Answer generation | `rag/generator.py` · `call_llm()` | Groq / Ollama |
""")
    st.markdown("#### 🛡️ Questions hors corpus")
    st.markdown(f"- Si aucun chunk n'atteint une similarité de **{1 - config.MAX_DISTANCE:.2f}**, "
                "le LLM n'est pas appelé.\n"
                "- Sinon, le prompt impose de répondre uniquement avec le contexte, et de renvoyer "
                f"« *{config.NO_ANSWER_MESSAGE}* » sans source si l'information manque.")
