"""
app.py — Streamlit UI for DocSeek.

Run with:
    streamlit run app.py
"""

import os
import sys
import tempfile
from pathlib import Path
from typing import List

import streamlit as st
from dotenv import load_dotenv

load_dotenv()

# ─────────────────────────────────────────────────────────────────────────────
# Page config (must be first Streamlit call)
# ─────────────────────────────────────────────────────────────────────────────

st.set_page_config(
    page_title="DocSeek — AI Document Q&A",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ─────────────────────────────────────────────────────────────────────────────
# Custom CSS — premium dark theme
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<style>
/* ── Global ── */
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@300;400;500;600;700&display=swap');

html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Dark background */
.stApp {
    background: linear-gradient(135deg, #0f0c29 0%, #302b63 50%, #24243e 100%);
    min-height: 100vh;
}

/* Main content card */
.main-card {
    background: rgba(255,255,255,0.05);
    border: 1px solid rgba(255,255,255,0.1);
    border-radius: 20px;
    padding: 2rem;
    backdrop-filter: blur(10px);
    margin-bottom: 1.5rem;
}

/* Header */
.hero-title {
    font-size: 2.8rem;
    font-weight: 700;
    background: linear-gradient(90deg, #a78bfa, #60a5fa, #34d399);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
    margin-bottom: 0.3rem;
}

.hero-subtitle {
    color: rgba(255,255,255,0.55);
    font-size: 1.1rem;
    margin-bottom: 2rem;
}

/* Sidebar */
section[data-testid="stSidebar"] {
    background: rgba(15,12,41,0.7);
    border-right: 1px solid rgba(255,255,255,0.08);
}

/* Answer box */
.answer-box {
    background: rgba(96,165,250,0.08);
    border-left: 4px solid #60a5fa;
    border-radius: 12px;
    padding: 1.4rem 1.6rem;
    margin: 1rem 0;
    color: #e2e8f0;
    font-size: 1.02rem;
    line-height: 1.7;
}

/* Source chip */
.source-chip {
    display: inline-block;
    background: rgba(167,139,250,0.15);
    border: 1px solid rgba(167,139,250,0.4);
    border-radius: 999px;
    padding: 0.2rem 0.8rem;
    margin: 0.2rem 0.3rem 0.2rem 0;
    font-size: 0.82rem;
    color: #c4b5fd;
}

/* Score badge */
.score-badge {
    background: rgba(52,211,153,0.12);
    border: 1px solid rgba(52,211,153,0.35);
    border-radius: 6px;
    padding: 0.12rem 0.5rem;
    font-size: 0.78rem;
    color: #6ee7b7;
    margin-left: 0.4rem;
}

/* Metric cards */
.metric-row {
    display: flex;
    gap: 1rem;
    margin-bottom: 1rem;
}

.metric-card {
    flex: 1;
    background: rgba(255,255,255,0.04);
    border: 1px solid rgba(255,255,255,0.08);
    border-radius: 14px;
    padding: 1rem 1.2rem;
    text-align: center;
}

.metric-value {
    font-size: 1.6rem;
    font-weight: 700;
    color: #a78bfa;
}

.metric-label {
    font-size: 0.8rem;
    color: rgba(255,255,255,0.45);
    margin-top: 0.15rem;
}

/* Upload area */
.upload-hint {
    color: rgba(255,255,255,0.4);
    font-size: 0.88rem;
    margin-top: 0.5rem;
}

.stButton > button {
    background: linear-gradient(135deg, #6d28d9, #2563eb);
    color: white;
    border: none;
    border-radius: 10px;
    padding: 0.6rem 1.5rem;
    font-weight: 600;
    font-size: 0.95rem;
    transition: all 0.2s ease;
    width: 100%;
}

.stButton > button:hover {
    transform: translateY(-1px);
    box-shadow: 0 8px 25px rgba(109,40,217,0.4);
}

/* Text input */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: rgba(255,255,255,0.07);
    border: 1px solid rgba(255,255,255,0.12);
    border-radius: 10px;
    color: #e2e8f0;
    font-size: 1rem;
}

/* Spinner */
.stSpinner {
    color: #a78bfa;
}

/* Expander */
.streamlit-expanderHeader {
    color: rgba(255,255,255,0.7);
    font-weight: 500;
}

/* Divider */
hr {
    border-color: rgba(255,255,255,0.08);
}
</style>
""", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Session state
# ─────────────────────────────────────────────────────────────────────────────

if "indexed_files" not in st.session_state:
    st.session_state.indexed_files = []
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "store_ready" not in st.session_state:
    st.session_state.store_ready = False

# ─────────────────────────────────────────────────────────────────────────────
# Sidebar
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("### ⚙️ Configuration")

    # LLM selection
    llm_choice = st.selectbox(
        "LLM Provider",
        ["Gemini Flash (free)", "OpenAI GPT-4o-mini"],
        help="Choose which LLM generates answers",
    )
    os.environ["LLM_PROVIDER"] = "gemini" if "Gemini" in llm_choice else "openai"

    if "Gemini" in llm_choice:
        gemini_key = st.text_input("Gemini API Key", type="password",
                                   value=os.getenv("GEMINI_API_KEY", ""),
                                   placeholder="AIza…")
        if gemini_key:
            os.environ["GEMINI_API_KEY"] = gemini_key
    else:
        openai_key = st.text_input("OpenAI API Key", type="password",
                                   value=os.getenv("OPENAI_API_KEY", ""),
                                   placeholder="sk-…")
        if openai_key:
            os.environ["OPENAI_API_KEY"] = openai_key

    st.markdown("---")

    # Endee connection
    st.markdown("### 🔗 Endee Connection")
    endee_mode = st.radio("Mode", ["Local (Docker)", "Serverless"])
    if endee_mode == "Local (Docker)":
        endee_url = st.text_input(
            "Endee URL", value=os.getenv("ENDEE_BASE_URL", "http://127.0.0.1:8080/api/v1")
        )
        os.environ["ENDEE_BASE_URL"] = endee_url
        endee_token = st.text_input("Auth Token (optional)", type="password",
                                    value=os.getenv("ENDEE_AUTH_TOKEN", ""))
        os.environ["ENDEE_AUTH_TOKEN"] = endee_token
    else:
        serverless_token = st.text_input("Serverless Token", type="password",
                                         value=os.getenv("ENDEE_SERVERLESS_TOKEN", ""),
                                         placeholder="from app.endee.io")
        os.environ["ENDEE_SERVERLESS_TOKEN"] = serverless_token

    st.markdown("---")

    # Retrieval settings
    st.markdown("### 🔍 Retrieval Settings")
    hybrid_mode = st.toggle(
        "Hybrid Search (dense + BM25)", value=True,
        help="Combines semantic embeddings with BM25 keyword matching"
    )
    top_k = st.slider("Top-K chunks", min_value=1, max_value=10, value=5)

    st.markdown("---")

    # Filter
    st.markdown("### 🗂️ Filters (optional)")
    filter_source = st.selectbox(
        "Filter by document",
        ["All documents"] + st.session_state.indexed_files,
    )
    filter_source_val = None if filter_source == "All documents" else filter_source

    st.markdown("---")

    if st.session_state.indexed_files:
        st.markdown("### 📚 Indexed Documents")
        for f in st.session_state.indexed_files:
            st.markdown(f"  ✅ `{f}`")

# ─────────────────────────────────────────────────────────────────────────────
# Main layout
# ─────────────────────────────────────────────────────────────────────────────

st.markdown('<h1 class="hero-title">🔍 DocSeek</h1>', unsafe_allow_html=True)
st.markdown(
    '<p class="hero-subtitle">Intelligent Document Q&A · Hybrid Semantic + Keyword Search · Powered by Endee</p>',
    unsafe_allow_html=True
)

tab_upload, tab_chat, tab_benchmark = st.tabs(
    ["📂 Upload & Index", "💬 Ask Questions", "📊 Benchmark"]
)

# ── Tab 1: Upload & Index ──────────────────────────────────────────────────

with tab_upload:
    st.markdown('<div class="main-card">', unsafe_allow_html=True)
    st.markdown("#### Upload Documents")
    st.markdown("Drop your PDF or TXT files below. They'll be chunked and indexed into Endee for instant retrieval.")

    uploaded = st.file_uploader(
        "Drag & drop files",
        type=["pdf", "txt", "md"],
        accept_multiple_files=True,
        label_visibility="collapsed",
    )
    st.markdown('<p class="upload-hint">Supported: PDF, TXT, Markdown</p>', unsafe_allow_html=True)

    if uploaded:
        col1, col2 = st.columns([3, 1])
        with col2:
            do_ingest = st.button("⬆️  Index Documents", type="primary")

        if do_ingest:
            from src.ingestion import chunk_documents, _build_vector_store

            tmp_dir = tempfile.mkdtemp()
            saved_paths = []
            for f in uploaded:
                p = Path(tmp_dir) / f.name
                p.write_bytes(f.read())
                saved_paths.append(p)

            with st.spinner("Loading and chunking documents…"):
                from langchain_community.document_loaders import PyPDFLoader, TextLoader
                from langchain_core.documents import Document

                all_docs: List[Document] = []
                for p in saved_paths:
                    ext = p.suffix.lower()
                    if ext == ".pdf":
                        loader = PyPDFLoader(str(p))
                    else:
                        loader = TextLoader(str(p), encoding="utf-8")
                    docs = loader.load()
                    for doc in docs:
                        doc.metadata["source"] = p.name
                        doc.metadata.setdefault("topic", "general")
                    all_docs.extend(docs)

                chunks = chunk_documents(all_docs)

            with st.spinner(f"Upserting {len(chunks)} chunks into Endee ({('Hybrid' if hybrid_mode else 'Dense-only')})…"):
                store = _build_vector_store(hybrid=hybrid_mode)
                store.add_documents(chunks)

            new_files = [f.name for f in uploaded]
            st.session_state.indexed_files = list(
                set(st.session_state.indexed_files + new_files)
            )
            st.session_state.store_ready = True

            st.success(f"✅ Indexed {len(chunks)} chunks from {len(uploaded)} file(s)!")
            st.markdown(
                f"**Total chunks** in Endee: **{len(chunks)}** &nbsp;|&nbsp; "
                f"**Mode**: {'Hybrid (BM25 + Dense)' if hybrid_mode else 'Dense-only'}",
                unsafe_allow_html=True
            )

    st.markdown("</div>", unsafe_allow_html=True)

# ── Tab 2: Chat ────────────────────────────────────────────────────────────

with tab_chat:
    if not st.session_state.store_ready:
        st.info("👆 Upload and index at least one document first (see the **Upload & Index** tab).")
    else:
        # Chat history display
        for item in st.session_state.chat_history:
            with st.chat_message("user"):
                st.write(item["question"])
            with st.chat_message("assistant"):
                st.markdown(f'<div class="answer-box">{item["answer"]}</div>',
                            unsafe_allow_html=True)
                if item.get("sources"):
                    st.markdown("**Sources:**")
                    seen = set()
                    chips = ""
                    for doc in item["sources"]:
                        src = doc.metadata.get("source", "?")
                        page = doc.metadata.get("page", "")
                        key = (src, str(page))
                        if key not in seen:
                            seen.add(key)
                            pg = f" p.{page}" if page != "" else ""
                            chips += f'<span class="source-chip">📄 {src}{pg}</span>'
                    st.markdown(chips, unsafe_allow_html=True)

        # Input
        question = st.chat_input("Ask a question about your documents…")
        if question:
            with st.chat_message("user"):
                st.write(question)

            with st.chat_message("assistant"):
                with st.spinner("Retrieving from Endee and generating answer…"):
                    from src.qa_chain import ask
                    result = ask(
                        question=question,
                        k=top_k,
                        hybrid=hybrid_mode,
                        filter_source=filter_source_val,
                    )

                st.markdown(f'<div class="answer-box">{result["answer"]}</div>',
                            unsafe_allow_html=True)

                if result.get("sources"):
                    seen = set()
                    chips = ""
                    for doc in result["sources"]:
                        src = doc.metadata.get("source", "?")
                        page = doc.metadata.get("page", "")
                        key = (src, str(page))
                        if key not in seen:
                            seen.add(key)
                            pg = f" p.{page}" if page != "" else ""
                            chips += f'<span class="source-chip">📄 {src}{pg}</span>'
                    st.markdown("**Sources:**")
                    st.markdown(chips, unsafe_allow_html=True)

                    with st.expander("📑 View retrieved chunks"):
                        for i, doc in enumerate(result["sources"], 1):
                            st.markdown(f"**Chunk {i}** — `{doc.metadata.get('source','?')}`")
                            st.text(doc.page_content[:400] + ("…" if len(doc.page_content) > 400 else ""))

                st.session_state.chat_history.append(result)

        if st.session_state.chat_history:
            if st.button("🗑️ Clear chat history"):
                st.session_state.chat_history = []
                st.rerun()

# ── Tab 3: Benchmark ───────────────────────────────────────────────────────

with tab_benchmark:
    st.markdown('<div class="main-card">', unsafe_allow_html=True)
    st.markdown("#### Dense vs Hybrid Retrieval Benchmark")
    st.markdown(
        "Enter a query and compare how **dense-only** (semantic) vs **hybrid** (dense + BM25) retrieval "
        "perform. Hybrid search dramatically improves recall for keyword-heavy queries."
    )

    bench_query = st.text_input("Benchmark query", placeholder="e.g. 'clause 4.2 liability'")
    bench_k = st.slider("K (results to compare)", 1, 10, 5, key="bench_k")
    run_bench = st.button("▶️ Run Benchmark")

    if run_bench and bench_query:
        if not st.session_state.store_ready:
            st.warning("Index documents first.")
        else:
            from src.retriever import retrieve_with_scores
            import time

            col_dense, col_hybrid = st.columns(2)

            with col_dense:
                st.markdown("##### 🔵 Dense-only")
                with st.spinner("Running dense search…"):
                    t0 = time.perf_counter()
                    dense_res = retrieve_with_scores(bench_query, k=bench_k, hybrid=False)
                    t_dense = (time.perf_counter() - t0) * 1000
                st.markdown(f'<span class="score-badge">⏱ {t_dense:.1f} ms</span>', unsafe_allow_html=True)
                for i, (doc, score) in enumerate(dense_res, 1):
                    with st.expander(f"#{i} score={score:.4f} — {doc.metadata.get('source','?')}"):
                        st.write(doc.page_content[:300])

            with col_hybrid:
                st.markdown("##### 🟣 Hybrid (BM25 + Dense)")
                with st.spinner("Running hybrid search…"):
                    t0 = time.perf_counter()
                    hybrid_res = retrieve_with_scores(bench_query, k=bench_k, hybrid=True)
                    t_hybrid = (time.perf_counter() - t0) * 1000
                st.markdown(f'<span class="score-badge">⏱ {t_hybrid:.1f} ms</span>', unsafe_allow_html=True)
                for i, (doc, score) in enumerate(hybrid_res, 1):
                    with st.expander(f"#{i} score={score:.4f} — {doc.metadata.get('source','?')}"):
                        st.write(doc.page_content[:300])

    st.markdown("</div>", unsafe_allow_html=True)

# ─────────────────────────────────────────────────────────────────────────────
# Footer
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("---")
st.markdown(
    '<p style="text-align:center; color: rgba(255,255,255,0.25); font-size:0.8rem;">'
    'DocSeek · Built with <a href="https://endee.io" style="color:#a78bfa;">Endee</a> · '
    'LangChain · HuggingFace · Streamlit</p>',
    unsafe_allow_html=True
)
