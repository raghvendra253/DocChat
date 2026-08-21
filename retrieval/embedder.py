from sentence_transformers import SentenceTransformer


class EmbeddingService:
    """
    Responsible for ONE thing: converting text into vectors (embeddings).

    Why wrap this in a class instead of calling SentenceTransformer directly
    everywhere? Two reasons:
    1. If we ever swap embedding providers (e.g. move to OpenAI embeddings,
       or Mistral's embedding API), only this one file changes - nothing
       else in the pipeline needs to know HOW embeddings are generated,
       only that EmbeddingService.embed_text() returns a vector.
    2. The model itself is expensive to load into memory - we want to load
       it ONCE (in __init__) and reuse it, not reload it every time we
       embed something.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        # all-MiniLM-L6-v2 is a small, fast, well-regarded model for this
        # exact use case - good semantic quality, ~80MB, runs fine on CPU.
        self.model = SentenceTransformer(model_name)

    def embed_text(self, text: str) -> list[float]:
        """Convert a single piece of text into a vector."""
        embedding = self.model.encode(text)
        return embedding.tolist()

    def embed_batch(self, texts: list[str]) -> list[list[float]]:
        """
        Convert many texts at once. Batching is significantly faster than
        calling embed_text() in a loop, since the model can process
        multiple pieces of text in parallel internally.
        """
        embeddings = self.model.encode(texts)
        return embeddings.tolist()