# 📚 Assistant documentaire RAG — IA générative

Mini-projet *Prompt Engineering & Agentic IA* (5ème année Génie Informatique DS, AU 2026/2027).

Cette application de question-réponse s'appuie sur le **Retrieval-Augmented Generation (RAG)**.
Elle répond à des questions sur l'IA générative (RAG, grands modèles de langage, transformeurs,
plongements lexicaux) **uniquement à partir d'un corpus documentaire**, et cite ses sources
(document et page).

## Corpus

4 articles de Wikipédia en français au format PDF (39 pages, licence CC BY-SA), dans `data/corpus/`.
Les URL d'origine sont listées dans [data/sources.md](data/sources.md).

## Pipeline et traçabilité

| Étape | Fichier | Fonction(s) | Technologie |
|---|---|---|---|
| 1. Loading | `rag/loader.py` | `load_documents()` | PyMuPDF |
| 2. Parsing & Preprocessing | `rag/loader.py` | `clean_text()`, `preprocess_documents()` | regex, unicodedata |
| 3. Chunking & Metadata | `rag/chunking.py` | `chunk_documents()` | LangChain `RecursiveCharacterTextSplitter` (800 / 150 caractères, 125 chunks) |
| 4. Embeddings | `rag/embeddings.py` | `embed_texts()`, `embed_query()` | Sentence Transformers `intfloat/multilingual-e5-base` (dimension 768) |
| 5. Indexing & Storage | `rag/vector_store.py` | `build_index()`, `index_stats()` | ChromaDB persistant (HNSW, cosinus) |
| 6. Retrieval | `rag/retriever.py` | `retrieve()` | Top-k = 4 + seuil de similarité (0,80) |
| 7. Context Augmentation | `rag/prompt.py` | `format_context()`, `build_prompt()` | prompt système + extraits numérotés |
| 8. Answer Generation | `rag/generator.py` | `call_llm()`, `extract_sources()` | Groq `openai/gpt-oss-120b` ou Ollama `gemma3:4b` |
| Orchestration | `rag/pipeline.py` | `ingest()`, `answer_question()` | Python |
| Interface | `app.py` | — | Streamlit |

**Justification des choix**
- **PyMuPDF** : extraction rapide et fidèle du texte des PDF, numéro de page inclus.
- **RecursiveCharacterTextSplitter** : découpe en priorité sur les paragraphes puis les phrases, ce qui préserve la cohérence sémantique des chunks.
- **multilingual-e5-base** : modèle multilingue performant en français, exécutable sur CPU, gratuit et sans clé. Comparé à MiniLM multilingue, il retrouve mieux les passages pertinents pour les questions reformulées.
- **ChromaDB** : persistance locale sur disque, stockage des métadonnées avec les vecteurs, aucune infrastructure à installer.
- **Groq** : LLM `gpt-oss-120b` (open-weight, 120B) rapide et gratuit (clé API requise) ; **Ollama** sert d'alternative 100 % locale.

**Gestion des questions hors corpus** (deux garde-fous) :
1. Si aucun chunk ne dépasse le seuil de similarité (`MAX_DISTANCE`), le LLM n'est pas appelé et l'application répond « informations insuffisantes ».
2. Le prompt système impose de répondre uniquement à partir du contexte et de renvoyer un message standard si l'information est absente, sans citer de source.

## Installation

Prérequis : Python 3.10+ (testé avec 3.13).

```bash
git clone https://github.com/louaybenmansour/rag-assistant-ia-generative.git
cd rag-assistant-ia-generative
python -m venv .venv
# Windows : .venv\Scripts\activate    |    Linux/macOS : source .venv/bin/activate
pip install -r requirements.txt
```

Configuration du LLM :

```bash
cp .env.example .env     # Windows : copy .env.example .env
```

- **Groq** (par défaut) : créez une clé gratuite sur https://console.groq.com, puis renseignez `GROQ_API_KEY` dans `.env`.
- **Ollama** (local) : installez https://ollama.com, exécutez `ollama pull gemma3:4b`, puis mettez `LLM_PROVIDER=ollama` dans `.env`.

## Lancement

```bash
python ingest.py          # 1. construit l'index et affiche les étapes intermédiaires
streamlit run app.py      # 2. lance l'interface (http://localhost:8501)
python evaluate.py        # (optionnel) exécute les 5 tests -> results/evaluation.md
```

Le premier lancement télécharge le modèle d'embedding (environ 1,1 Go).

## Fonctionnalités

L'interface Streamlit est organisée en trois onglets :

- **💬 Assistant**
  - saisie d'une question (ou clic sur une question d'exemple) ;
  - réponse avec ses sources (document, page(s), lien vers l'article) ;
  - mode diagnostic : les Top-k chunks récupérés, avec leur score de similarité et une indication « retenu » ou « sous le seuil » ;
  - signalement explicite de l'insuffisance d'information ;
  - historique des échanges conservé pendant la session (`st.session_state`).
- **🔬 Pipeline** : résultats intermédiaires des étapes 1 à 5 (documents chargés, texte brut et nettoyé, chunks avec leurs métadonnées, statistiques de l'index).
- **ℹ️ À propos** : architecture du pipeline et gestion des questions hors corpus.

La barre latérale permet de choisir le LLM (Groq / Ollama) et la valeur de Top-k, d'activer le mode diagnostic, de ré-indexer le corpus et d'effacer l'historique. Le thème est défini dans `.streamlit/config.toml`.

## Captures

**Interface : question, réponse et sources**

![Interface](docs/captures/7_interface.png)

**Mode diagnostic : Top-k chunks récupérés avec leur score**

![Top-k chunks](docs/captures/5_topk_chunks.png)

**Onglet Pipeline : résultats intermédiaires** (également affichés dans le terminal par `python ingest.py`)

| Étape | Capture |
|---|---|
| Documents chargés | ![Documents](docs/captures/1_documents.png) |
| Parsing et prétraitement | ![Texte](docs/captures/2_texte.png) |
| Chunks et métadonnées | ![Chunks](docs/captures/3_chunks.png) |
| Indexation (125 vecteurs, dimension 768) | ![Index](docs/captures/4_index.png) |

Les résultats des 5 tests (T1 à T5) sont dans [results/evaluation.md](results/evaluation.md).

## Structure

```
├── app.py               # interface Streamlit (Assistant, Pipeline, À propos)
├── .streamlit/          # thème de l'interface
├── ingest.py            # script d'indexation + diagnostic
├── evaluate.py          # tests T1–T5
├── rag/                 # pipeline (une étape par module)
├── data/corpus/         # PDF du corpus
├── data/sources.md      # références des documents
├── docs/captures/       # captures d'écran de l'exécution
├── results/             # résultats des tests T1–T5
├── requirements.txt
└── .env.example         # modèle de configuration (aucune clé dans le dépôt)
```
