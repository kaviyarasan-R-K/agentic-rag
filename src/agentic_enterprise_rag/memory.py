from .llm import content_words


def compress_history(messages: list, window: int = 6):
    """messages: [{'role','content'}] oldest first -> [(role, text)] with older turns squashed into one 'summary' line."""
    pairs = [(m["role"], m["content"]) for m in messages]
    if len(pairs) <= window:
        return pairs
    old, recent = pairs[:-window], pairs[-window:]
    topics = []
    for role, text in old:
        if role == "user":
            topics.append(" ".join(content_words(text)[:4]))
    summary = "(earlier topics: " + "; ".join(t for t in topics if t)[:200] + ")"
    return [("user", summary)] + recent


class Memory:
    def __init__(self, store, window: int = 6):
        self.store, self.window = store, window

    def history(self, principal, conversation_id: str | None):
        """Empty for a new conversation or one that belongs to another key (never leak someone else's chat)."""
        if not conversation_id or not self.store.get_conversation(principal.tenant_id, principal.key_id, conversation_id):
            return []
        rows = self.store.recent_messages(principal.tenant_id, conversation_id, limit=self.window * 3)
        return compress_history(rows, self.window)

    def open(self, principal, conversation_id: str | None) -> str:
        if conversation_id and self.store.get_conversation(principal.tenant_id, principal.key_id, conversation_id):
            return conversation_id
        return self.store.create_conversation(principal.tenant_id, principal.key_id)

    def record(self, principal, conversation_id: str, question: str, answer: str, meta: dict) -> str:
        self.store.add_message(principal.tenant_id, conversation_id, "user", question)
        return self.store.add_message(principal.tenant_id, conversation_id, "assistant", answer, meta)
