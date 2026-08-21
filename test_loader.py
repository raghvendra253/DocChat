from ingestion.loader import DocumentLoader
from ingestion.chunker import TextChunker

loader = DocumentLoader()
doc = loader.load("test.pdf")
print(f"Loaded {doc.filename} with {doc.total_pages} pages")

chunker = TextChunker()
chunks = chunker.chunk_document(doc)
print(f"Created {len(chunks)} chunks")
print("\n--- First chunk ---")
print(f"Page: {chunks[0].page_number}")
print(f"Text: {chunks[0].text[:200]}...")