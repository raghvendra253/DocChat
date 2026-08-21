from dotenv import load_dotenv
load_dotenv()

from ingestion.loader import DocumentLoader
from ingestion.chunker import TextChunker
from retrieval.embedder import EmbeddingService
from retrieval.vector_store import VectorStore
from retrieval.retriever import Retriever
from llm.llm_service import LLMService
from pipeline.rag_pipeline import RAGPipeline

# Ingest
loader = DocumentLoader()
doc = loader.load("test.pdf")
chunker = TextChunker()
chunks = chunker.chunk_document(doc)

embedder = EmbeddingService()
store = VectorStore()
texts = [chunk.text for chunk in chunks]
embeddings = embedder.embed_batch(texts)
store.add_chunks(chunks, embeddings)

# Build pipeline
retriever = Retriever(store, embedder)
llm = LLMService()
pipeline = RAGPipeline(retriever, llm)

# Ask REAL questions about your actual PDF now
questions = [
    "What communication topology do the authors propose or study?",
    "What is the capital of France?",
]

for q in questions:
    result = pipeline.answer(q)
    print(f"\nQ: {q}")
    print(f"A: {result['answer']}")
    print(f"Sources: {[s['page_number'] for s in result['sources']]}")