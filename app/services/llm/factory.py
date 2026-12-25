from functools import lru_cache

from app.config import settings

from app.services.llm.base import LLMProvider
from app.services.llm.claude_provider import ClaudeProvider
from app.services.llm.openai_provider import OpenAIProvider

PROVIDERS = {
    "openai": OpenAIProvider,
    "claude": ClaudeProvider,
}

@lru_cache
def get_provider() -> LLMProvider:
    provider_class = PROVIDERS.get(settings.llm_provider)
    if not provider_class:
        raise ValueError(f"Unknown provider: {settings.llm_provider}")
    
    config = settings.llm_providers.get(settings.llm_provider)
    if not config:
        raise ValueError(f"Configuration for provider {settings.llm_provider} not found")

    provider_instance = provider_class(config.api_key, config.model)
    return provider_instance