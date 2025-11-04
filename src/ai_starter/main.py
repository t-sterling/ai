from fastapi import FastAPI

from .api.routes import chat, health, rag
from .core.logging import setup_logging


def create_app() -> FastAPI:

    setup_logging()

    app = FastAPI(title="AI Starter")
    app.include_router(health.router, prefix="/health", tags=["health"])
    app.include_router(chat.router, prefix="/chat", tags=["chat"])
    app.include_router(rag.router, prefix="/rag", tags=["rag"])
    return app


app = create_app()  # uvicorn entrypoint
