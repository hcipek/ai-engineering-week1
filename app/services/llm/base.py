from typing import Protocol

from app.schemas.chat import ChatResponse

SYSTEM_PROMPT = "You are a helpful assistant."

class LLMError(Exception): ...

class LLMProvider(Protocol):
    async def generate(self, message: str) -> ChatResponse: ...

    async def close(self) -> None: ...