from __future__ import annotations

from typing import List, Sequence, Tuple

from chromadb import Client
from chromadb.config import Settings


class ChromaVectorStore:
    def __init__(self, persist_dir: str = ".chromadb", collection: str = "docs"):
        self.client = Client(Settings(persist_directory=persist_dir, anonymized_telemetry=False))
        self.collection = self.client.get_or_create_collection(name=collection)

    def upsert(
        self, ids: Sequence[str], texts: Sequence[str], embeddings: Sequence[Sequence[float]]
    ) -> None:
        # store both text and embedding explicitly
        self.collection.upsert(ids=list(ids), documents=list(texts), embeddings=list(embeddings))

    def query(self, query_embedding: Sequence[float], k: int = 4) -> List[Tuple[str, float]]:
        res = self.collection.query(query_embeddings=[list(query_embedding)], n_results=k)
        docs = res.get("documents", [[]])[0]
        dists = res.get("distances", [[]])[0]
        return list(zip(docs, dists))
