from unittest.mock import AsyncMock, MagicMock

from openai import OpenAIError
import pytest

from app.services.llm.base import SYSTEM_PROMPT, LLMError
from app.services.llm.openai_provider import OpenAIProvider

def test_openai_provider_initialization():
    provider = OpenAIProvider(api_key="test_key", model="test_model")

    assert provider._client.api_key == "test_key"
    assert provider._model == "test_model"

@pytest.mark.asyncio
async def test_generate_returns_chat_response():
    provider = OpenAIProvider(api_key="test_key", model="test_model")

    response = MagicMock()
    response.choices[0].message.content = "test_answer"
    provider._client.chat.completions.create = AsyncMock(return_value=response)

    result = await provider.generate("test_message")
    assert result.answer == "test_answer"

    provider._client.chat.completions.create.assert_awaited_once_with(
    model="test_model",
    messages=[
        {"role": "system", "content": SYSTEM_PROMPT},
        {"role": "user", "content": "test_message"},
    ],
)

@pytest.mark.asyncio
async def test_generate_fails_with_empty_content():
    provider = OpenAIProvider(api_key="test_key", model="test_model")

    response = MagicMock()
    response.choices[0].message.content = None
    provider._client.chat.completions.create = AsyncMock(return_value=response)

    with pytest.raises(LLMError) as exc_info:
        await provider.generate("test_message")

    assert str(exc_info.value) == "AI Model returned an empty response."

@pytest.mark.asyncio
async def test_generate_fails_when_api_call_fails():
    provider = OpenAIProvider(api_key="test_key", model="test_model")

    provider._client.chat.completions.create = AsyncMock(side_effect=OpenAIError("API Error"))

    with pytest.raises(LLMError) as exc_info:
        await provider.generate("test_message")

    assert str(exc_info.value) == "OpenAI request failed"

@pytest.mark.asyncio
async def test_close_closes_client():
    provider = OpenAIProvider(api_key="test_key", model="test_model")
    provider._client.close = AsyncMock()

    await provider.close()

    provider._client.close.assert_awaited_once()