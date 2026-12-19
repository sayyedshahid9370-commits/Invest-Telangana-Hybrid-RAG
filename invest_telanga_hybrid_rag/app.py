import os
from pathlib import Path
import streamlit as st
from dotenv import load_dotenv

from src.ingestion import extract_pages, fixed_chunk_pages
from src.retrieval import HybridRetriever
from src.answer import generate_answer

load_dotenv()
st.set_page_config(page_title="Invest Telangana | Hybrid RAG", page_icon="🏢", layout="wide")

ROOT = Path(__file__).parent
PDF_PATH = ROOT / "data" / "Invest Telangana Global Summit 2026 Report.pdf"

@st.cache_resource(show_spinner="Loading embedding model and building search index...")
def build_rag_index(path, chunk_size, overlap):
    pages = extract_pages(str(path))
    chunks = fixed_chunk_pages(pages, chunk_size=chunk_size, overlap=overlap)
    retriever = HybridRetriever(chunks)
    return pages, chunks, retriever

st.title("🏢 Invest Telangana Global Summit 2026")
st.subheader("Hybrid RAG Assistant")
st.write("Ask questions about investment commitments, sectors, employment, policies and partnerships from the supplied summit report.")

with st.sidebar:
    st.header("RAG settings")
    chunk_size = st.slider("Chunk size (characters)", 400, 1600, 1000, 100)
    overlap = st.slider("Chunk overlap (characters)", 0, 300, 150, 25)
    top_k = st.slider("Retrieved chunks", 1, 10, 5)
    st.caption("Retrieval combines semantic similarity and BM25 keyword matching using Reciprocal Rank Fusion.")
    if st.button("Clear chat"):
        st.session_state.messages = []
        st.rerun()

if not PDF_PATH.exists():
    st.error(f"Reference PDF not found: {PDF_PATH}")
    st.stop()

try:
    pages, chunks, retriever = build_rag_index(str(PDF_PATH), chunk_size, overlap)
except Exception as exc:
    st.error(f"Could not build the RAG index: {exc}")
    st.info("Install requirements and check your internet connection for the first embedding-model download.")
    st.stop()

m1, m2, m3 = st.columns(3)
m1.metric("PDF pages indexed", len(pages))
m2.metric("Text chunks", len(chunks))
m3.metric("Retrieval method", "Hybrid · BM25 + Semantic")

st.markdown("---")
st.markdown("**Try asking:**")
examples = [
    "How much investment was committed at the summit?",
    "Which sector received the highest investment commitment?",
    "Explain the CURE, PURE and RARE zones.",
    "How many jobs are expected from the automobile and EV sector?",
]
cols = st.columns(2)
for i, question in enumerate(examples):
    if cols[i % 2].button(question, use_container_width=True):
        st.session_state.pending_question = question

if "messages" not in st.session_state:
    st.session_state.messages = []

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])
        if message.get("sources"):
            with st.expander("Retrieved source passages"):
                for source in message["sources"]:
                    st.caption(f"Page {source['page']} · Chunk {source['chunk_id']}")
                    st.write(source["text"])

pending = st.session_state.pop("pending_question", None)
question = st.chat_input("Ask a question about the summit report...") or pending

if question:
    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        with st.spinner("Searching the report and preparing an answer..."):
            results = retriever.retrieve(question, top_k=top_k)
            answer = generate_answer(question, results)
        st.markdown(answer)
        with st.expander("Retrieved source passages"):
            for source in results:
                st.caption(
                    f"Page {source['page']} · Chunk {source['chunk_id']} · "
                    f"Hybrid score: {source['hybrid_score']:.4f}"
                )
                st.write(source["text"])
    st.session_state.messages.append(
        {"role": "assistant", "content": answer, "sources": results}
    )
