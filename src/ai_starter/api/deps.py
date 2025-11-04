from functools import lru_cache

from openai import OpenAI

from ..adapters.llm_client import LLMClient, OpenAIClient
from ..adapters.vector_store import ChromaVectorStore
from ..core.config import settings
from ..rag.indexer import Indexer
from ..rag.retriever import Retriever
from ..services.chat_service import ChatService
from ..services.rag_service import RAGService


@lru_cache(maxsize=1)
def get_llm() -> LLMClient:
    return OpenAIClient()


@lru_cache(maxsize=1)
def get_openai_sdk() -> OpenAI:
    # raw SDK client for embeddings
    return OpenAI(api_key=settings.openai_api_key)


@lru_cache(maxsize=1)
def get_vector_store() -> ChromaVectorStore:
    return ChromaVectorStore(persist_dir=".chromadb", collection="docs")


@lru_cache(maxsize=1)
def get_indexer() -> Indexer:
    return Indexer(get_vector_store(), get_openai_sdk(), embed_model="text-embedding-3-small")


@lru_cache(maxsize=1)
def get_retriever() -> Retriever:
    return Retriever(get_vector_store(), get_openai_sdk(), embed_model="text-embedding-3-small")


def get_chat_service() -> ChatService:
    return ChatService(get_llm())


def get_rag_service() -> RAGService:
    return RAGService(get_llm(), get_retriever())
