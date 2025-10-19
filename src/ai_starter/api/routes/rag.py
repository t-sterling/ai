from fastapi import APIRouter
from pydantic import BaseModel

router = APIRouter()


class AskRequest(BaseModel):
    query: str


@router.post("/", summary="Placeholder RAG endpoint")
def ask(request: AskRequest):
    """Stub RAG endpoint — to be implemented later."""
    # TODO: integrate Chroma or vector store
    return {
        "query": request.query,
        "answer": "This is a placeholder RAG response. RAG logic will go here.",
    }
