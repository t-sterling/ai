from __future__ import annotations

from typing import List, Tuple

from ..adapters.llm_client import LLMClient
from ..rag.retriever import Retriever


class RAGService:
    def __init__(self, llm: LLMClient, retriever: Retriever):
        self.llm = llm
        self.retriever = retriever

    def answer(self, query: str, k: int = 4) -> str:
        ctx: List[Tuple[str, float]] = self.retriever.retrieve(query, k=k)
        context_blob = "\n\n---\n\n".join([d for d, _ in ctx])
        messages = [
            {"role": "system", "content": "Use the provided context when relevant. Be concise."},
            {"role": "user", "content": f"Question: {query}\n\nContext:\n{context_blob}"},
        ]
        return self.llm.chat(messages, temperature=0.2, max_tokens=350)
