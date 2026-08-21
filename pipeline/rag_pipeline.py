from retrieval.retriever import Retriever
from llm.llm_service import LLMService
from memory.conversation import ConversationManager


class RAGPipeline:
    """
    Ties retrieval and generation together into one clean flow:
    question -> (optionally rewrite using history) -> retrieve -> generate.

    Notice retriever and llm are passed IN (constructor injection),
    not created inside this class. This is the dependency injection
    principle mentioned earlier - it means:
    1. We can test RAGPipeline with a FAKE retriever/llm if we wanted
       (useful for unit tests without hitting a real API).
    2. Swapping either component later requires zero changes here -
       just construct RAGPipeline with different objects.
    3. This class's only job is ORCHESTRATION - deciding the sequence
       of steps - not the implementation details of retrieval or
       generation. That separation is the actual point of OOP here.
    """

    def __init__(
        self,
        retriever: Retriever,
        llm: LLMService,
        conversation: ConversationManager = None,
        top_k: int = 4,
    ):
        self.retriever = retriever
        self.llm = llm
        self.conversation = conversation  # optional - None means no memory
        self.top_k = top_k

    def answer(self, question: str) -> dict:
        """
        Returns a dict with the answer text, sources, and the standalone
        (rewritten) question actually used for retrieval - useful for
        debugging/demoing that memory resolution is working.
        """
        standalone_question = question
        if self.conversation:
            history_text = self.conversation.get_history_as_text()
            standalone_question = self.llm.rewrite_query(question, history_text)

        retrieved_chunks = self.retriever.retrieve(standalone_question, top_k=self.top_k)

        if not retrieved_chunks:
            answer_text = "I couldn't find information about this in the uploaded document."
            sources = []
        else:
            answer_text = self.llm.generate_answer(standalone_question, retrieved_chunks)
            sources = retrieved_chunks

        if self.conversation:
            self.conversation.add_turn(question, answer_text)

        return {
            "answer": answer_text,
            "sources": sources,
            "standalone_question": standalone_question,
        }