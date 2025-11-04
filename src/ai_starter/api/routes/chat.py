from fastapi import APIRouter, Depends
from pydantic import BaseModel

from ..deps import get_chat_service

router = APIRouter()


class ChatRequest(BaseModel):
    prompt: str


@router.post("/", summary="Chat with model")
def chat(req: ChatRequest, svc=Depends(get_chat_service)):
    return {"reply": svc.reply(req.prompt)}
