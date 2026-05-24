import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import streamlit as st
from rag.pipeline import RAGPipeline

# ── Page config ───────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="ESKAPE RAG",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
  .main { padding-top: 1rem; }
  .stTabs [data-baseweb="tab-list"] { gap: 8px; }
  .stTabs [data-baseweb="tab"] { padding: 8px 20px; border-radius: 8px; }
  .entity-drug     { background:#fef9c3; color:#854d0e; padding:2px 6px; border-radius:4px; font-weight:500; font-size:0.9em; }
  .entity-pathogen { background:#fee2e2; color:#991b1b; padding:2px 6px; border-radius:4px; font-weight:500; font-size:0.9em; }
  .entity-gene     { background:#dbeafe; color:#1e40af; padding:2px 6px; border-radius:4px; font-weight:500; font-size:0.9em; }
  .source-card { background:#f8fafc; border:1px solid #e2e8f0; border-radius:8px; padding:10px 14px; margin:6px 0; font-size:0.88em; color:#475569; }
  .entity-legend { display:flex; gap:12px; flex-wrap:wrap; margin:8px 0 16px; }
  .answer-box { background:#f8fafc; border-left:4px solid #6366f1; border-radius:0 8px 8px 0; padding:16px 20px; margin:12px 0; line-height:1.7; }
  .stat-card { background:#f1f5f9; border-radius:10px; padding:18px; text-align:center; }
  .stat-num  { font-size:2rem; font-weight:700; color:#4f46e5; }
  .stat-label{ font-size:0.85rem; color:#64748b; margin-top:4px; }
</style>
""", unsafe_allow_html=True)


# ── Load pipeline once ────────────────────────────────────────────────────────
@st.cache_resource(show_spinner="Loading RAG pipeline...")
def load_pipeline():
    return RAGPipeline(top_k=5)


# ── Entity highlighting ───────────────────────────────────────────────────────
def highlight_entities(text: str, entities: dict) -> str:
    import re
    replacements = []
    for drug in sorted(entities.get("drugs", []), key=len, reverse=True):
        if len(drug) > 2:
            replacements.append((drug, "drug"))
    for pathogen in sorted(entities.get("pathogens", []), key=len, reverse=True):
        if len(pathogen) > 2:
            replacements.append((pathogen, "pathogen"))
    for gene in sorted(entities.get("genes", []), key=len, reverse=True):
        if len(gene) > 2:
            replacements.append((gene, "gene"))
    highlighted = text
    for entity, etype in replacements:
        pattern = re.compile(re.escape(entity), re.IGNORECASE)
        highlighted = pattern.sub(
            f'<span class="entity-{etype}">{entity}</span>',
            highlighted, count=1,
        )
    return highlighted


SAMPLE_QUESTIONS = [
    "Which drugs still work against carbapenem-resistant Klebsiella pneumoniae?",
    "What resistance mechanisms does Pseudomonas aeruginosa use against fluoroquinolones?",
    "How does the KPC enzyme confer carbapenem resistance?",
    "What is the role of mcr-1 in colistin resistance?",
    "How does MRSA resist beta-lactam antibiotics?",
    "What treatment options exist for Acinetobacter baumannii infections?",
]


# ── Tab 1: Chat ───────────────────────────────────────────────────────────────
def render_chat_tab(pipeline):
    st.markdown("### 🔬 Ask a question about ESKAPE pathogens")
    st.caption("Answers are grounded in 5,000+ PubMed abstracts on antibiotic resistance.")

    st.markdown("""
    <div class="entity-legend">
      <span class="entity-drug">🟡 Drug</span>
      <span class="entity-pathogen">🔴 Pathogen</span>
      <span class="entity-gene">🔵 Gene / Protein</span>
    </div>
    """, unsafe_allow_html=True)

    st.markdown("**Try a sample question:**")
    cols = st.columns(3)
    for i, q in enumerate(SAMPLE_QUESTIONS):
        if cols[i % 3].button(q[:55] + "..." if len(q) > 55 else q,
                              key=f"sample_{i}", use_container_width=True):
            st.session_state["current_question"] = q

    st.divider()

    question = st.text_input(
        "Or type your own question:",
        value=st.session_state.get("current_question", ""),
        placeholder="e.g. What resistance genes are most common in ESKAPE pathogens?",
        key="question_input",
    )

    ask_col, clear_col = st.columns([1, 5])
    ask_clicked   = ask_col.button("🔍 Ask", type="primary", use_container_width=True)
    clear_clicked = clear_col.button("Clear")

    if clear_clicked:
        st.session_state.pop("current_question", None)
        st.session_state.pop("last_result", None)
        st.rerun()

    if ask_clicked and question.strip():
        st.session_state["current_question"] = question
        with st.spinner("Retrieving abstracts and generating answer... (1-3 min on CPU)"):
            start  = time.time()
            result = pipeline.ask(question)
            elapsed = time.time() - start
        st.session_state["last_result"] = result
        st.session_state["elapsed"]     = elapsed

    if "last_result" in st.session_state:
        result  = st.session_state["last_result"]
        elapsed = st.session_state.get("elapsed", 0)

        st.markdown(f"**Answer** <span style='color:#94a3b8;font-size:0.8em'>({elapsed:.1f}s)</span>",
                    unsafe_allow_html=True)

        highlighted = highlight_entities(result["answer"], result["entities"])
        st.markdown(f'<div class="answer-box">{highlighted}</div>', unsafe_allow_html=True)

        entities = result["entities"]
        if any(entities.values()):
            with st.expander("🏷️ Entities found in retrieved chunks", expanded=False):
                e1, e2, e3 = st.columns(3)
                with e1:
                    st.markdown("**💊 Drugs**")
                    for d in entities["drugs"][:10]:
                        st.markdown(f'<span class="entity-drug">{d}</span>', unsafe_allow_html=True)
                with e2:
                    st.markdown("**🦠 Pathogens**")
                    for p in entities["pathogens"][:10]:
                        st.markdown(f'<span class="entity-pathogen">{p}</span>', unsafe_allow_html=True)
                with e3:
                    st.markdown("**🧬 Genes / Proteins**")
                    for g in entities["genes"][:10]:
                        st.markdown(f'<span class="entity-gene">{g}</span>', unsafe_allow_html=True)

        if result["sources"]:
            with st.expander(f"📄 Sources used ({len(result['sources'])} papers)", expanded=True):
                for i, src in enumerate(result["sources"], 1):
                    st.markdown(f'<div class="source-card">[{i}] {src}</div>', unsafe_allow_html=True)

        with st.expander("🔎 Retrieved chunks (raw)", expanded=False):
            for i, chunk in enumerate(result["chunks"], 1):
                st.markdown(f"**Chunk {i}** | score: `{chunk.score:.4f}` | source: `{chunk.source}`")
                st.markdown(f"*{chunk.title}*")
                st.text(chunk.text[:400] + "..." if len(chunk.text) > 400 else chunk.text)
                st.divider()


# ── Tab 2: About ─────────────────────────────────────────────────────────────
def render_about_tab():
    st.markdown("### 🧬 ESKAPE RAG — Literature-Grounded QA System")
    st.markdown("""
This tool answers research questions about **ESKAPE pathogens** and **antibiotic resistance**
using a Retrieval-Augmented Generation (RAG) pipeline built on 5,000+ PubMed abstracts.

#### Architecture
| Phase | Component | Technology |
|-------|-----------|------------|
| 1 | Data collection | PubMed API, pymed |
| 2 | Named Entity Recognition | scispaCy (BC5CDR) + BioBERT |
| 3 | Embeddings + Vector Store | MiniLM + ChromaDB + BM25 |
| 4 | Retrieval | Hybrid (Dense + BM25 + RRF) |
| 5 | Generation | Mistral 7B via Ollama |
| 6 | UI | Streamlit |

#### What are ESKAPE pathogens?
- **E** — *Enterococcus faecium*
- **S** — *Staphylococcus aureus* (MRSA)
- **K** — *Klebsiella pneumoniae*
- **A** — *Acinetobacter baumannii*
- **P** — *Pseudomonas aeruginosa*
- **E** — *Enterobacter cloacae*

#### How it works
1. You type a question
2. Hybrid retriever finds the 5 most relevant abstract chunks (Dense + BM25 + RRF)
3. Chunks are injected into a prompt sent to Mistral 7B
4. Mistral generates a grounded answer citing only the provided abstracts
5. Entities (drugs, pathogens, genes) are highlighted in colour
    """)


# ── Tab 3: Stats ──────────────────────────────────────────────────────────────
def render_stats_tab():
    st.markdown("### 📊 Dataset Statistics")
    try:
        import json
        from collections import Counter
        chunks_path = Path("ner/entities_per_chunk.json")

        if not chunks_path.exists():
            st.warning("entities_per_chunk.json not found. Run Phase 2 first.")
            return

        with open(chunks_path, encoding="utf-8", errors="ignore") as f:
            chunks = json.load(f)

        total_chunks    = len(chunks)
        total_drugs     = sum(len(c.get("drugs", [])) for c in chunks)
        total_pathogens = sum(len(c.get("pathogens", [])) for c in chunks)
        total_genes     = sum(len(c.get("genes", [])) for c in chunks)
        unique_docs     = len(set(c.get("doc_id", "") for c in chunks))

        c1, c2, c3, c4, c5 = st.columns(5)
        for col, num, label in [
            (c1, unique_docs,     "Papers"),
            (c2, total_chunks,    "Chunks"),
            (c3, total_drugs,     "Drug tags"),
            (c4, total_pathogens, "Pathogen tags"),
            (c5, total_genes,     "Gene tags"),
        ]:
            col.markdown(
                f'<div class="stat-card"><div class="stat-num">{num:,}</div>'
                f'<div class="stat-label">{label}</div></div>',
                unsafe_allow_html=True,
            )

        st.divider()

        all_drugs = [d for c in chunks for d in c.get("drugs", []) if d]
        top_drugs = Counter(all_drugs).most_common(10)
        if top_drugs:
            st.markdown("#### 💊 Top 10 most mentioned drugs")
            st.bar_chart(dict(top_drugs))

        all_pathogens = [p for c in chunks for p in c.get("pathogens", []) if p]
        top_pathogens = Counter(all_pathogens).most_common(10)
        if top_pathogens:
            st.markdown("#### 🦠 Top 10 most mentioned pathogens")
            st.bar_chart(dict(top_pathogens))

    except Exception as e:
        st.error(f"Could not load stats: {e}")


# ── Main ──────────────────────────────────────────────────────────────────────
def main():
    st.markdown("# 🧬 ESKAPE Pathogen Research Assistant")
    st.markdown("*Literature-grounded answers from 5,000+ PubMed abstracts*")
    st.divider()

    try:
        pipeline = load_pipeline()
    except Exception as e:
        st.error(f"Failed to load pipeline: {e}")
        st.info("Make sure Ollama is running (`ollama serve`) and all phases are complete.")
        st.stop()

    tab1, tab2, tab3 = st.tabs(["💬 Chat", "ℹ️ About", "📊 Stats"])

    with tab1:
        render_chat_tab(pipeline)
    with tab2:
        render_about_tab()
    with tab3:
        render_stats_tab()


if __name__ == "__main__":
    main()