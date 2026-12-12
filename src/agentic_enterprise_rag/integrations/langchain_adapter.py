"""LangChain interoperability: our retriever as a LangChain retriever, and the pipeline as an LCEL chain.

UNVERIFIED API (langchain-core): written from the documentation (BaseRetriever with `_get_relevant_documents(query)`,
`Document(page_content=, metadata=)`, RunnableLambda, RunnablePassthrough, StrOutputParser, the `|` operator); never run by the
author because langchain is not installed in the build environment. The pure helpers (hits_to_doc_kwargs, format_docs_text)
are tested. Imports are inside functions, so `import erag` never needs LangChain.

Why bother? Plenty of teams already have LangChain code (agents, other retrievers, evaluation tools). Exposing OUR retrieval
(with its access control) as a LangChain `BaseRetriever` lets them reuse it without re-implementing security.
"""
from ..generate import build_prompt
from ..llm import Prompt


def hits_to_doc_kwargs(hits) -> list[dict]:
    """What each LangChain Document will contain (pure, testable)."""
    return [{"page_content": h.text, "metadata": {"source": h.doc_id, "title": h.title, "heading": h.heading,
                                                   "score": h.score, "chunk_id": h.chunk_id, "rank": h.rank}} for h in hits]


def format_docs_text(docs) -> str:
    return "\n\n".join(f"[{i}] {d['metadata']['source']}: {d['page_content']}" for i, d in enumerate(docs, 1))


def make_retriever(app, principal, k: int = 4):
    """A LangChain BaseRetriever backed by app.retriever, searching AS `principal`."""
    from typing import Any

    from langchain_core.documents import Document
    from langchain_core.retrievers import BaseRetriever

    class EragRetriever(BaseRetriever):
        app: Any
        principal: Any
        k: int = 4

        def _get_relevant_documents(self, query: str):
            return [Document(**kw) for kw in hits_to_doc_kwargs(self.app.search(self.principal, query, k=self.k))]

    return EragRetriever(app=app, principal=principal, k=k)


def make_chain(app, principal, k: int = 4):
    """LCEL: question -> retrieve -> prompt -> our model router -> text. Returns a Runnable: chain.invoke("question")."""
    from langchain_core.output_parsers import StrOutputParser
    from langchain_core.runnables import RunnableLambda, RunnablePassthrough

    retriever = make_retriever(app, principal, k)

    def to_prompt(inputs):
        hits = app.search(principal, inputs["question"], k=k)
        prompt, _ = build_prompt(inputs["question"], hits, [], app.ctx.canary)
        return prompt

    def call_model(prompt: Prompt) -> str:
        return app.router.generate(prompt, principal.key_id).text

    chain = ({"question": RunnablePassthrough()} | RunnableLambda(to_prompt) | RunnableLambda(call_model) | StrOutputParser())
    chain.retriever = retriever            # handy for inspection; not part of the pipeline
    return chain
