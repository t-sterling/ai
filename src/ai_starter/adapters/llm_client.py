from __future__ import annotations

from typing import Dict, List, Protocol

from loguru import logger
from openai import OpenAI

from ..core.config import settings


class LLMClient(Protocol):
    def chat(self, messages: List[Dict[str, str]], *, model: str | None = None, **kw) -> str: ...


class OpenAIClient:
    def __init__(self, api_key: str | None = None):
        key = api_key or settings.openai_api_key
        if not key:
            raise RuntimeError("no key found!")
        self.client = OpenAI(api_key=key)

    def chat(self, messages: List[Dict[str, str]], *, model: str | None = None, **kw) -> str:
        mdl = model or settings.openai_chat_model
        logger.debug("OpenAI chat model={mdl}")
        res = self.client.chat.completions.create(model=mdl, messages=messages, **kw)
        return res.choices[0].message.content
