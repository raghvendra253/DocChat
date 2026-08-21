# 📄 DocChat — Conversational PDF Question-Answering System

DocChat is a Retrieval-Augmented Generation (RAG) chatbot that lets you upload a PDF and ask questions about it in natural language. It answers using only the document's actual content, cites the page number each answer came from, and supports follow-up questions that reference earlier parts of the conversation.

Built to explore how far a clean, modular RAG pipeline can go — with grounding, memory, and citations — using object-oriented design principles rather than a single monolithic script.

---

## Features

- 📄 **PDF upload & parsing** — extracts text while preserving page boundaries
- ✂️ **Intelligent chunking** — splits document text into overlapping, page-tagged chunks
- 🔢 **Local embeddings** — uses `sentence-transformers` (no external embedding API needed)
- 🗄️ **Vector search** — Chroma-backed semantic retrieval with deduplication of near-identical chunks
- 🤖 **LLM-based answering** — powered by Groq (Llama/GPT-OSS models) for fast inference
- 📚 **Source citations** — every answer states which page it came from
- 🚫 **Hallucination guarding** — explicitly says "not found in document" instead of making things up
- 💬 **Conversational memory** — follow-up questions ("why did they choose it?") are automatically rewritten into standalone questions using conversation history before retrieval
- 👁 **In-app PDF preview** — view the source document side-by-side while chatting
- 🧱 **Modular OOP architecture** — each responsibility (loading, chunking, embedding, retrieval, generation, memory) lives in its own class with a clean interface, wired together via dependency injection

---

## Architecture

```
DocChat/
├── app.py                       # Streamlit UI - thin orchestration layer only
├── models/
│   └── document.py              # Document, Chunk data classes
├── ingestion/
│   ├── loader.py                # DocumentLoader: PDF -> Document (per-page text)
│   └── chunker.py               # TextChunker: Document -> overlapping, page-tagged Chunks
├── retrieval/
│   ├── embedder.py              # EmbeddingService: text -> vectors (sentence-transformers)
│   ├── vector_store.py          # VectorStore: Chroma wrapper for storage & search
│   └── retriever.py             # Retriever: semantic search + deduplication
├── llm/
│   └── llm_service.py           # LLMService: Groq wrapper - answers + query rewriting
├── memory/
│   └── conversation.py          # ConversationManager: chat history state
├── pipeline/
│   └── rag_pipeline.py          # RAGPipeline: orchestrates the full flow
└── requirements.txt
```

**Design principle:** every class has one responsibility and depends only on interfaces, not implementations. `RAGPipeline` receives `Retriever` and `LLMService` as constructor arguments (dependency injection) rather than creating them internally — this means swapping the vector store, embedding model, or LLM provider requires changing only that one file, not the pipeline logic.

### Data flow

```
PDF → DocumentLoader → Document (text per page)
    → TextChunker → Chunks (overlapping, page-tagged)
    → EmbeddingService → vectors
    → VectorStore → indexed for search

User question → (if follow-up) LLMService.rewrite_query() using history
             → Retriever.retrieve() → top-k relevant, deduplicated chunks
             → LLMService.generate_answer() → grounded, cited answer
             → ConversationManager stores the turn
```

---

## Tech Stack

- **Python**
- **Streamlit** — UI
- **Groq API** — LLM inference (fast, free tier)
- **sentence-transformers** — local embeddings (`all-MiniLM-L6-v2`)
- **ChromaDB** — local vector store, persisted to disk
- **pypdf** — PDF text extraction

---

## Setup

```bash
git clone <your-repo-url>
cd DocChat
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # Mac/Linux

pip install -r requirements.txt
```

Create a `.env` file in the project root:
```
GROQ_API_KEY=your_groq_api_key_here
```
(Get a free key at [console.groq.com](https://console.groq.com))

Run the app:
```bash
streamlit run app.py
```

---

## Known Limitations

- **Broad/summarization-style questions underperform specific factual questions.** Because retrieval finds chunks most similar to the literal question text, a question like "summarize this paper" doesn't reliably pull chunks from every relevant section — the answer to a summarization question is distributed across the whole document, not localized to a few chunks. Specific questions ("what dataset was used?", "what topology did the authors study?") work reliably since the answer lives in 1-2 chunks.
  - *Planned fix:* a separate document-level summary generated once at upload time (using the full document text, not retrieval), rather than routing summarization questions through the same retrieval path as factual lookups.
- Currently supports a single document per session; multi-document comparison is a planned extension.
- Conversation memory stores raw Q&A history (capped at last 5 turns) rather than a compressed summary — sufficient for short sessions, but could be optimized for very long conversations.

---

## Planned Enhancements

- [ ] RAG evaluation harness — measure retrieval accuracy and answer faithfulness against a fixed set of test questions
- [ ] Multi-document upload and cross-document comparison
- [ ] Auto-generated document summary on upload (also addresses the broad-question limitation above)
- [ ] Adjustable chunk size / overlap from the UI for experimentation

---

## What This Project Demonstrates

- End-to-end RAG pipeline design (chunking, embeddings, retrieval, generation)
- Grounded generation with explicit hallucination guarding
- Conversational context resolution via query rewriting
- Clean OOP architecture: single-responsibility classes, dependency injection, interface-based design that keeps components swappable and independently testable
- Practical engineering trade-offs made under real constraints (e.g., choosing lightweight local embeddings over heavier alternatives)