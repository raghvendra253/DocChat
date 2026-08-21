import os
from groq import Groq


class LLMService:
    """
    Responsible for ONE thing: taking a question + some context chunks,
    and generating a natural-language answer grounded in that context.

    Why wrap the Groq client in our own class instead of calling it
    directly from RAGPipeline? Same reasoning as EmbeddingService and
    VectorStore - if we ever swap Groq for OpenAI/Anthropic/Mistral,
    only THIS file changes. RAGPipeline just calls generate_answer()
    and doesn't know or care which provider is behind it. This is the
    same interface-design principle applied a third time - by now you
    should recognize the pattern.
    """

    def __init__(self, model: str = "openai/gpt-oss-120b"):
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY not found. Check your .env file.")
        self.client = Groq(api_key=api_key)
        self.model = model

    def generate_answer(self, question: str, context_chunks: list[dict]) -> str:
        """
        context_chunks: list of dicts from Retriever, each with
        'text' and 'page_number'.
        """
        context_text = self._build_context_text(context_chunks)

        system_prompt = (
            "You are a helpful assistant that answers questions based ONLY on "
            "the provided document excerpts. "
            "Rules:\n"
            "1. If the answer is not contained in the excerpts, say clearly: "
            "'I couldn't find information about this in the uploaded document.' "
            "Do NOT make up an answer.\n"
            "2. When you do answer, mention which page(s) the information came "
            "from, e.g. '(Page 3)'.\n"
            "3. Be concise and direct."
        )

        user_prompt = f"Document excerpts:\n{context_text}\n\nQuestion: {question}"

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.2,  # low temperature = more grounded, less "creative"/hallucination-prone
        )

        return response.choices[0].message.content
    def rewrite_query(self, question: str, history_text: str) -> str:
        """
        Turns a follow-up question (e.g. "Why did they choose it?") into a
        standalone question (e.g. "Why did the authors choose ResNet50?")
        using conversation history. If there's no history, returns the
        question unchanged - no point calling the LLM for nothing.
        """
        if not history_text:
            return question

        system_prompt = (
            "Rewrite the user's latest question into a standalone question "
            "that makes sense without needing the conversation history. "
            "Use the conversation history to resolve pronouns and implicit "
            "references (e.g. 'they', 'it', 'that'). "
            "Return ONLY the rewritten question, nothing else."
        )
        user_prompt = f"Conversation history:\n{history_text}\n\nLatest question: {question}"

        response = self.client.chat.completions.create(
            model=self.model,
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt},
            ],
            temperature=0.0,  # deterministic - this is a mechanical rewrite, not a creative task
        )
        return response.choices[0].message.content.strip()
    def _build_context_text(self, context_chunks: list[dict]) -> str:
        parts = []
        for chunk in context_chunks:
            parts.append(f"[Page {chunk['page_number']}]\n{chunk['text']}")
        return "\n\n---\n\n".join(parts)