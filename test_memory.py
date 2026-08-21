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

loader = DocumentLoader()
doc = loader.load("test.pdf")
chunker = TextChunker()
chunks = chunker.chunk_document(doc)

embedder = EmbeddingService()
store = VectorStore()
texts = [chunk.text for chunk in chunks]
embeddings = embedder.embed_batch(texts)
store.add_chunks(chunks, embeddings)

retriever = Retriever(store, embedder)
llm = LLMService()
conversation = ConversationManager()
pipeline = RAGPipeline(retriever, llm, conversation=conversation)

# Turn 1
result1 = pipeline.answer("What communication topology do the authors study?")
print(f"Q1: What communication topology do the authors study?")
print(f"A1: {result1['answer']}\n")

# Turn 2 - deliberately vague follow-up, relies on memory
result2 = pipeline.answer("Why did they choose it?")
print(f"Q2: Why did they choose it?")
print(f"Standalone (rewritten) question: {result2['standalone_question']}")
print(f"A2: {result2['answer']}")