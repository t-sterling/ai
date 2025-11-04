from __future__ import annotations

from pathlib import Path
from typing import Iterable, List, Tuple

from loguru import logger
from openai import OpenAI  # for embeddings only

from ..adapters.vector_store import ChromaVectorStore

CHUNK_SIZE = 800
CHUNK_OVERLAP = 120


def _chunk(text: str, size: int = CHUNK_SIZE, overlap: int = CHUNK_OVERLAP) -> List[str]:
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + size, n)
        chunks.append(text[start:end])
        start += size - overlap
        if start < 0:
            break
    return chunks


def _read_files(folder: str) -> Iterable[Tuple[str, str]]:
    for p in Path(folder).rglob("*"):
        if p.is_file() and p.suffix.lower() in {".md", ".txt"}:
            yield p.name, p.read_text(encoding="utf-8", errors="ignore")


class Indexer:
    def __init__(
        self,
        vector_store: ChromaVectorStore,
        openai_client: OpenAI,
        embed_model: str = "text-embedding-3-small",
    ):
        self.vs = vector_store
        self.client = openai_client
        self.embed_model = embed_model

    def index_folder(self, folder: str = "src/ai_starter/data/samples") -> int:
        docs: List[str] = []
        ids: List[str] = []
        for fname, text in _read_files(folder):
            for i, chunk in enumerate(_chunk(text)):
                ids.append(f"{fname}:{i}")
                docs.append(chunk)

        if not docs:
            logger.info("No documents found to index.")
            return 0

        # get embeddings in batches to avoid large payloads
        B = 64
        all_embeddings: List[List[float]] = []
        for i in range(0, len(docs), B):
            batch = docs[i : i + B]
            resp = self.client.embeddings.create(model=self.embed_model, input=batch)
            all_embeddings.extend([d.embedding for d in resp.data])

        self.vs.upsert(ids, docs, all_embeddings)
        logger.info(f"Indexed {len(docs)} chunks from folder='{folder}'")
        return len(docs)
