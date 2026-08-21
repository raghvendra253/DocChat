import streamlit as st
import tempfile
import os
import base64
from dotenv import load_dotenv

load_dotenv()

from ingestion.loader import DocumentLoader
from ingestion.chunker import TextChunker
from retrieval.embedder import EmbeddingService
from retrieval.vector_store import VectorStore
from retrieval.retriever import Retriever
from llm.llm_service import LLMService
from memory.conversation import ConversationManager
from pipeline.rag_pipeline import RAGPipeline

st.set_page_config(page_title="DocChat", page_icon="📄", layout="wide")
st.title("📄 DocChat — Conversational PDF Q&A")

# ---------------------------------------------------------------
# Session state: holds objects that must survive across reruns.
# ---------------------------------------------------------------
if "pipeline" not in st.session_state:
    st.session_state.pipeline = None
if "chat_history" not in st.session_state:
    st.session_state.chat_history = []
if "embedder" not in st.session_state:
    st.session_state.embedder = EmbeddingService()
if "pdf_bytes" not in st.session_state:
    st.session_state.pdf_bytes = None
if "show_pdf" not in st.session_state:
    st.session_state.show_pdf = False

# ---------------------------------------------------------------
# Sidebar: PDF upload
# ---------------------------------------------------------------
with st.sidebar:
    st.header("Upload a document")
    uploaded_file = st.file_uploader("Choose a PDF", type=["pdf"])

    if uploaded_file is not None:
        col1, col2 = st.columns([3, 1])
        with col1:
            process_clicked = st.button("Process document")
        with col2:
            # Toggle button - only useful once we actually have PDF bytes stored
            if st.session_state.pdf_bytes is not None:
                toggle_label = "✕" if st.session_state.show_pdf else "👁"
                if st.button(toggle_label):
                    st.session_state.show_pdf = not st.session_state.show_pdf

        if process_clicked:
            with st.spinner("Reading and indexing document..."):
                file_bytes = uploaded_file.read()
                st.session_state.pdf_bytes = file_bytes  # keep for preview

                with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
                    tmp.write(file_bytes)
                    tmp_path = tmp.name

                loader = DocumentLoader()
                doc = loader.load(tmp_path)

                chunker = TextChunker()
                chunks = chunker.chunk_document(doc)

                embedder = st.session_state.embedder
                store = VectorStore(persist_directory=f"chroma_db_{uploaded_file.name}")
                texts = [chunk.text for chunk in chunks]
                embeddings = embedder.embed_batch(texts)
                store.add_chunks(chunks, embeddings)

                retriever = Retriever(store, embedder)
                llm = LLMService()
                conversation = ConversationManager()

                st.session_state.pipeline = RAGPipeline(retriever, llm, conversation=conversation)
                st.session_state.chat_history = []

                os.unlink(tmp_path)

            st.success(f"Processed {doc.total_pages} pages, {len(chunks)} chunks. Ask away!")

    # PDF preview panel - shown in the sidebar when toggled on
    if st.session_state.show_pdf and st.session_state.pdf_bytes is not None:
        st.markdown("---")
        base64_pdf = base64.b64encode(st.session_state.pdf_bytes).decode("utf-8")
        pdf_display = f"""
            <iframe src="data:application/pdf;base64,{base64_pdf}"
                    width="100%" height="600" type="application/pdf">
            </iframe>
        """
        st.markdown(pdf_display, unsafe_allow_html=True)

# ---------------------------------------------------------------
# Main area: chat interface
# ---------------------------------------------------------------
if st.session_state.pipeline is None:
    st.info("Upload a PDF and click 'Process document' to get started.")
else:
    # Display past messages
    for turn in st.session_state.chat_history:
        with st.chat_message("user"):
            st.write(turn["question"])
        with st.chat_message("assistant"):
            st.write(turn["answer"])
            if turn["sources"]:
                pages = sorted(set(s["page_number"] for s in turn["sources"]))
                st.caption(f"Sources: Page(s) {', '.join(map(str, pages))}")

    # New question input
    question = st.chat_input("Ask a question about the document...")
    if question:
        with st.chat_message("user"):
            st.write(question)

        with st.chat_message("assistant"):
            with st.spinner("Thinking..."):
                result = st.session_state.pipeline.answer(question)
                st.write(result["answer"])
                if result["sources"]:
                    pages = sorted(set(s["page_number"] for s in result["sources"]))
                    st.caption(f"Sources: Page(s) {', '.join(map(str, pages))}")

        st.session_state.chat_history.append({
            "question": question,
            "answer": result["answer"],
            "sources": result["sources"],
        })