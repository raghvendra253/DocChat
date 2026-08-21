class ConversationManager:
    """
    Responsible for ONE thing: keeping track of the conversation history
    for a session.

    Why does this NOT do the actual "rewrite follow-up question" logic
    itself? Because that requires calling the LLM (a generation task),
    and ConversationManager's job is just state management - storing
    and providing history. The actual rewriting logic lives in
    RAGPipeline, which already owns the LLM dependency. This keeps
    ConversationManager simple and testable without needing an API key
    just to test that history storage works.
    """

    def __init__(self, max_turns: int = 5):
        # max_turns caps how much history we keep - unbounded history would
        # eventually make prompts too long and expensive/slow.
        self.max_turns = max_turns
        self.history: list[dict] = []  # each item: {"question": ..., "answer": ...}

    def add_turn(self, question: str, answer: str) -> None:
        self.history.append({"question": question, "answer": answer})
        if len(self.history) > self.max_turns:
            self.history.pop(0)  # drop the oldest turn

    def get_history(self) -> list[dict]:
        return self.history

    def get_history_as_text(self) -> str:
        """Formats history for inclusion in an LLM prompt."""
        if not self.history:
            return ""
        lines = []
        for turn in self.history:
            lines.append(f"User: {turn['question']}")
            lines.append(f"Assistant: {turn['answer']}")
        return "\n".join(lines)

    def clear(self) -> None:
        self.history = []