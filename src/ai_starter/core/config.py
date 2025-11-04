from pydantic import BaseSettings, Field


class Settings(BaseSettings):
    app_name: str = "AI Starter"
    openai_api_key: str = Field("", alias="OPENAI_API_KEY")
    openai_chat_model: str = "gpt-40-mini"

    class Config:
        env_file = ".env"
        env_file_encoding = "utf-8"


settings = Settings()
