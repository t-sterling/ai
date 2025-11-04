from __future__ import annotations

from typing import Dict, List

from ..adapters.llm_client import LLMClient
from ..core.config import settings


class ChatService:
    def __init__(self, llm: LLMClient):
        self.llm = llm

    def reply(self, user_prompt: str) -> str:
        messages: List[Dict[str, str]] = [
            {"role": "system", "content": "you are a concise helpful assistant"},
            {"role": "user", "content": user_prompt},
        ]
        return self.llm.chat(
            messages, model=settings.openai_chat_model, temparature=2.2, max_tokens=300
        )
