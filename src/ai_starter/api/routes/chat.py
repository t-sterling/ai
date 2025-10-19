import os

from dotenv import load_dotenv
from fastapi import APIRouter
from openai import OpenAI
from pydantic import BaseModel

load_dotenv()

router = APIRouter()


class ChatRequest(BaseModel):
    prompt: str


@router.post("/", summary="Chat with OpenAI model")
def chat(request: ChatRequest):
    """Simple chat endpoint using OpenAI."""
    api_key = os.getenv("OPENAI_API_KEY")
    if not api_key:
        return {"error": "Missing OPENAI_API_KEY"}

    client = OpenAI(api_key=api_key)
    response = client.chat.completions.create(
        model="gpt-4o-mini",
        messages=[
            {"role": "system", "content": "You are a helpful assistant."},
            {"role": "user", "content": request.prompt},
        ],
        max_tokens=200,
    )
    return {"reply": response.choices[0].message.content}
