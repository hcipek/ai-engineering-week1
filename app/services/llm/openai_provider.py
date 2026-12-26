from openai import AsyncOpenAI, OpenAIError

from app.schemas.chat import ChatResponse
from app.services.llm.base import SYSTEM_PROMPT, LLMError

class OpenAIProvider:
    def __init__(self, api_key: str, model: str):
        self._client = AsyncOpenAI(api_key=api_key)
        self._model = model

    async def generate(self, message: str) -> ChatResponse:
        try:
            response = await self._client.chat.completions.create(
                model=self._model,
                messages=[
                    {
                        "role": "system",
                        "content": SYSTEM_PROMPT
                    },
                    {
                        "role": "user",
                        "content": message
                    }
                ],
            )

            answer = response.choices[0].message.content
        except OpenAIError as e:
            raise LLMError("OpenAI request failed") from e

        if not answer:
            raise LLMError("AI Model returned an empty response.")

        return ChatResponse(answer=answer, model=self._model)

    async def close(self) -> None:
        await self._client.close()