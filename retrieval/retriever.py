from retrieval.vector_store import VectorStore
from retrieval.embedder import EmbeddingService


class Retriever:
    """
    Responsible for ONE thing: given a question, return the most relevant,
    NON-REDUNDANT chunks.

    Why does deduplication live here and not in VectorStore? Because
    VectorStore's job is just "store and search vectors" - it shouldn't
    know anything about business logic like "don't return near-duplicate
    text." That's a retrieval-quality decision, which belongs here.
    """

    def __init__(self, vector_store: VectorStore, embedder: EmbeddingService):
        self.vector_store = vector_store
        self.embedder = embedder

    def retrieve(self, query: str, top_k: int = 4) -> list[dict]:
        query_embedding = self.embedder.embed_text(query)
        # Fetch more than we need, since we'll filter some out as duplicates
        raw_results = self.vector_store.search(query_embedding, top_k=top_k * 2)
        deduped = self._deduplicate(raw_results)
        return deduped[:top_k]

    def _deduplicate(self, results: list[dict], similarity_threshold: float = 0.9) -> list[dict]:
        """
        Removes near-duplicate chunks by comparing text overlap.
        Simple approach: if a chunk's text is >90% contained in text we've
        already kept, skip it - this is cheap and works well for the
        overlap-caused duplication we just saw.
        """
        kept = []
        for result in results:
            is_duplicate = False
            for kept_result in kept:
                if self._text_overlap_ratio(result["text"], kept_result["text"]) > similarity_threshold:
                    is_duplicate = True
                    break
            if not is_duplicate:
                kept.append(result)
        return kept

    def _text_overlap_ratio(self, text_a: str, text_b: str) -> float:
        # Simple word-overlap based similarity - good enough for catching
        # near-duplicate chunks without needing another ML model.
        words_a = set(text_a.split())
        words_b = set(text_b.split())
        if not words_a or not words_b:
            return 0.0
        overlap = len(words_a & words_b)
        smaller = min(len(words_a), len(words_b))
        return overlap / smaller