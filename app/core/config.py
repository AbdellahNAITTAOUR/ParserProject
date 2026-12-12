from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Configuration loaded from environment variables and an optional .env file."""

    app_name: str = "Document Service"
    app_environment: str = "development"
    log_level: str = "INFO"
    max_upload_size_bytes: int = Field(default=52_428_800, gt=0)
    embedding_model: str = "intfloat/multilingual-e5-small"
    embedding_batch_size: int = Field(default=32, gt=0)
    chunk_max_tokens: int = Field(default=384, gt=0, le=512)
    qdrant_url: str = "http://localhost:6333"
    qdrant_api_key: str | None = None
    qdrant_collection_name: str = "document_chunks"

    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8")


@lru_cache
def get_settings() -> Settings:
    """Return the process-wide validated application settings."""
    return Settings()
