from functools import cache
from pathlib import Path
from unittest import case

from pydantic_settings import BaseSettings, SettingsConfigDict


BASE_DIR=Path(__file__).resolve().parent.parent.parent.parent

class Settings(BaseSettings):
    aiai_api_key:str
    chat_model:str = "nemotron-3.5-lightning"
    embedding_model: str = "qwen3-embedding-8b"
    embedding_dimensions:int = 4096
    database_url: str = "postgresql://course:course@localhost:55432/ai_course"


    model_config = SettingsConfigDict(env_file=BASE_DIR / ".env",extra="ignore",
                                      case_sensitive=False)

@cache
def get_settings():
    return Settings()