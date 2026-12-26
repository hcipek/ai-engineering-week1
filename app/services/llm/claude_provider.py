from anthropic import AnthropicError, AsyncAnthropic

from app.schemas.chat import ChatResponse
from app.services.llm.base import SYSTEM_PROMPT, LLMError

class ClaudeProvider:
    def __init__(self, api_key: str, model: str):
        self._client = AsyncAnthropic(api_key=api_key)
        self._model = model

    async def generate(self, message: str) -> ChatResponse:
        try:
            response = await self._client.messages.create(
                model=self._model,
                max_tokens=16000,
                system=SYSTEM_PROMPT,
                messages=[{"role": "user", "content": message}],
                output_config={"effort": "low"},
            )
        except AnthropicError as e:
            raise LLMError("Claude request failed") from e

        if response.stop_reason == "refusal":
            raise LLMError("Claude declined the request")
        answer = "".join(b.text for b in response.content if b.type == "text")
        if not answer:
            raise LLMError("Empty response")
        return ChatResponse(answer=answer, model=self._model)

    async def close(self) -> None:
        await self._client.close()