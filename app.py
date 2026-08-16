import os
import streamlit as st
from dotenv import load_dotenv
from rag import ask, get_stats
from ingest import run_ingestion

load_dotenv()

st.set_page_config(
    page_title="Reliance Financial Research",
    page_icon="📊",
    layout="centered",
    initial_sidebar_state="collapsed",
)

st.markdown(
    """
    <style>
    .stApp {
        background-color: #FAFAFA;
        color: #111111;
        font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Helvetica, Arial, sans-serif;
    }
    .header-box {
        background: #FFFFFF;
        padding: 20px 24px;
        border-radius: 8px;
        border: 1px solid #E5E7EB;
        margin-bottom: 20px;
    }
    .header-title {
        font-size: 24px;
        font-weight: 700;
        color: #111827;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .header-subtitle {
        font-size: 14px;
        color: #6B7280;
        margin-top: 4px;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

st.markdown(
    """
    <div class="header-box">
        <div class="header-title">Reliance Financial Research</div>
        <div class="header-subtitle">Retrieval-Augmented Generation (RAG) System for Reliance Financial Reports</div>
    </div>
    """,
    unsafe_allow_html=True,
)

stats = get_stats()

col1, col2, col3 = st.columns([2, 2, 1])
with col1:
    st.markdown(f"**Documents Indexed:** {stats.get('document_count', 0)}")
    st.markdown(f"**Total Chunks:** {stats.get('chunk_count', 0)}")
with col2:
    st.markdown(f"**Embed Model:** `{stats.get('embedding_model', 'nomic-embed-text')}`")
    st.markdown(f"**LLM Model:** `{stats.get('llm_model', 'llama3.2:3b')}`")
with col3:
    if st.button("Re-index", help="Re-process and index Reliance PDFs under data/"):
        with st.spinner("Indexing Reliance PDFs..."):
            try:
                res = run_ingestion()
                st.success(f"Indexed {res['pdf_count']} PDFs ({res['chunk_count']} chunks)!")
                st.rerun()
            except Exception as e:
                st.error(f"Ingestion failed: {e}")

st.divider()

question = st.text_area(
    "Ask a question about Reliance financial reports:",
    placeholder="e.g. What was Reliance Industries' Total Income for the quarter ended June 30, 2025?",
    height=100,
)

top_k = st.slider("Retrieved Source Passages (top_k)", min_value=1, max_value=12, value=6)

if st.button("Ask Question", type="primary", use_container_width=True):
    if not question.strip():
        st.warning("Please enter a question first.")
    elif stats.get("status") != "ready" or stats.get("chunk_count", 0) == 0:
        st.error("No index found. Please click 'Re-index' or run 'python ingest.py' first.")
    else:
        with st.spinner("Searching Reliance financial reports and generating grounded answer..."):
            try:
                answer, sources = ask(question.strip(), top_k=top_k)

                st.subheader("Answer")
                st.info(answer)

                st.subheader("Sources & Evidence")
                if not sources:
                    st.info("No sources retrieved.")
                else:
                    for i, source in enumerate(sources, start=1):
                        with st.expander(f"Source {i}: {source['file']} (Page {source['page']})"):
                            st.markdown(f"**Source:** `{source['file']}`")
                            st.markdown(f"**Page:** `{source['page']}`")
                            st.markdown("**Passage Text:**")
                            st.code(source["text"], language="text")
            except Exception as exc:
                st.error(f"Error executing query: {exc}")

with st.expander("About this RAG System"):
    st.markdown(
        """
        - **Document Grounding:** Answers are generated exclusively from context passages retrieved from Reliance financial reports.
        - **Refusal Behavior:** If a question asks for facts not present in the indexed documents, the system refuses rather than inventing information.
        - **Source Transparency:** Every answer cites exact source filenames and 1-indexed page numbers.
        """
    )
