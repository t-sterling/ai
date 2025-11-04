from fastapi import APIRouter, Depends
from pydantic import BaseModel

from ..deps import get_indexer, get_rag_service

router = APIRouter()


class AskRequest(BaseModel):
    query: str
    k: int = 4


@router.post("/index", summary="Index sample documents")
def index():
    count = get_indexer().index_folder("src/ai_starter/data/samples")
    return {"indexed_chunks": count}


@router.post("/", summary="Ask a question with RAG")
def ask(req: AskRequest, svc=Depends(get_rag_service)):
    answer = svc.answer(req.query, k=req.k)
    return {"answer": answer}
