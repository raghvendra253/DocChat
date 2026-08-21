from ingestion.loader import DocumentLoader
from ingestion.chunker import TextChunker
from retrieval.embedder import EmbeddingService
from retrieval.vector_store import VectorStore
from retrieval.retriever import Retriever

loader = DocumentLoader()
doc = loader.load("test.pdf")
chunker = TextChunker()
chunks = chunker.chunk_document(doc)

embedder = EmbeddingService()
store = VectorStore()

# Only add if not already added (avoid duplicate inserts on repeated runs)
texts = [chunk.text for chunk in chunks]
embeddings = embedder.embed_batch(texts)
store.add_chunks(chunks, embeddings)

retriever = Retriever(store, embedder)
query = "How does small-world network topology relate to multi-agent intelligence?"
results = retriever.retrieve(query, top_k=3)

print(f"--- Deduplicated top 3 results for: '{query}' ---")
for i, result in enumerate(results):
    print(f"\n[{i+1}] Page {result['page_number']} (distance: {result['distance']:.4f})")
    print(result['text'][:200] + "...")