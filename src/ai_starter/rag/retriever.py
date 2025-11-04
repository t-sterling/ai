from __future__ import annotations

from typing import List, Tuple

from openai import OpenAI

from ..adapters.vector_store import ChromaVectorStore


class Retriever:
    def __init__(
        self,
        vector_store: ChromaVectorStore,
        openai_client: OpenAI,
        embed_model: str = "text-embedding-3-small",
    ):
        self.vs = vector_store
        self.client = openai_client
        self.embed_model = embed_model

    def retrieve(self, query: str, k: int = 4) -> List[Tuple[str, float]]:
        emb = self.client.embeddings.create(model=self.embed_model, input=[query]).data[0].embedding
        return self.vs.query(emb, k=k)
