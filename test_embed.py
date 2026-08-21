from ingestion.loader import DocumentLoader
from ingestion.chunker import TextChunker
from retrieval.embedder import EmbeddingService
from retrieval.vector_store import VectorStore

# Step 1: Load and chunk (same as before)
loader = DocumentLoader()
doc = loader.load("test.pdf")
chunker = TextChunker()
chunks = chunker.chunk_document(doc)
print(f"Created {len(chunks)} chunks")

# Step 2: Embed all chunks
print("Loading embedding model (first run downloads it, be patient)...")
embedder = EmbeddingService()
texts = [chunk.text for chunk in chunks]
embeddings = embedder.embed_batch(texts)
print(f"Created {len(embeddings)} embeddings, each of length {len(embeddings[0])}")

# Step 3: Store in vector DB
store = VectorStore()
store.add_chunks(chunks, embeddings)
print("Stored chunks in vector database")

# Step 4: Try a search
query = "How does small-world network topology relate to multi-agent intelligence?"
query_embedding = embedder.embed_text(query)
results = store.search(query_embedding, top_k=3)

print(f"\n--- Top 3 results for: '{query}' ---")
for i, result in enumerate(results):
    print(f"\n[{i+1}] Page {result['page_number']} (distance: {result['distance']:.4f})")
    print(result['text'][:200] + "...")