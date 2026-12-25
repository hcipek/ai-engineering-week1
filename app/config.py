from pydantic import BaseModel
from pydantic_settings import BaseSettings, SettingsConfigDict

class ProviderConfig(BaseModel):
    api_key: str
    model: str

class Settings(BaseSettings):
    llm_provider: str = "openai"
    llm_providers: dict[str, ProviderConfig]

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        env_nested_delimiter="__",
    )

settings = Settings()