import chromadb
from models.document import Chunk


class VectorStore:
    """
    Responsible for ONE thing: storing chunk embeddings and finding the
    closest ones to a query embedding.

    Why wrap ChromaDB in our own class instead of using it directly
    everywhere? Same reasoning as EmbeddingService - if we ever swap
    Chroma for FAISS or Pinecone, only this file changes. The rest of
    the pipeline (Retriever, RAGPipeline) only ever calls add_chunks()
    and search() - it doesn't know or care that Chroma is underneath.

    persist_directory means the vector data is saved to disk, not just
    kept in memory - so you don't have to re-embed everything every time
    you restart the app.
    """

    def __init__(self, persist_directory: str = "chroma_db", collection_name: str = "docchat"):
        self.client = chromadb.PersistentClient(path=persist_directory)
        self.collection = self.client.get_or_create_collection(name=collection_name)

    def add_chunks(self, chunks: list[Chunk], embeddings: list[list[float]]) -> None:
        """
        Store chunks and their corresponding embeddings.
        chunks[i] and embeddings[i] must correspond to the same piece of text.
        """
        self.collection.add(
            ids=[chunk.chunk_id for chunk in chunks],
            embeddings=embeddings,
            documents=[chunk.text for chunk in chunks],
            metadatas=[
                {
                    "page_number": chunk.page_number,
                    "source_file": chunk.source_file,
                }
                for chunk in chunks
            ],
        )

    def search(self, query_embedding: list[float], top_k: int = 4) -> list[dict]:
        """
        Given a query's embedding, return the top_k most similar chunks.
        Returns a list of dicts with text, page_number, source_file, and
        distance (lower distance = more similar).
        """
        results = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=top_k,
        )

        matches = []
        for i in range(len(results["ids"][0])):
            matches.append({
                "text": results["documents"][0][i],
                "page_number": results["metadatas"][0][i]["page_number"],
                "source_file": results["metadatas"][0][i]["source_file"],
                "distance": results["distances"][0][i],
            })
        return matches