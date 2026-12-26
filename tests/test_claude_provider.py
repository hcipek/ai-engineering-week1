from unittest.mock import AsyncMock, MagicMock

from anthropic import AnthropicError
import pytest

from app.services.llm.base import SYSTEM_PROMPT, LLMError
from app.services.llm.claude_provider import ClaudeProvider

def test_claude_provider_initialization():
    provider = ClaudeProvider(api_key="test_key", model="test_model")

    assert provider._client.api_key == "test_key"
    assert provider._model == "test_model"

@pytest.mark.asyncio
async def test_generate_returns_chat_response():
    provider = ClaudeProvider(api_key="test_key", model="test_model")

    response = MagicMock()
    response.stop_reason = "end_turn"
    response.content = [MagicMock(type="text", text="test_answer")]
    provider._client.messages.create = AsyncMock(return_value=response)

    result = await provider.generate("test_message")
    assert result.answer == "test_answer"
    assert result.model == "test_model"

    provider._client.messages.create.assert_awaited_once_with(
        model="test_model",
        max_tokens=16000,
        system=SYSTEM_PROMPT,
        messages=[{"role": "user", "content": "test_message"}],
        output_config={"effort": "low"},
    )

@pytest.mark.asyncio
async def test_generate_with_thinking_returns_chat_response():
    provider = ClaudeProvider(api_key="test_key", model="test_model")

    response = MagicMock()
    response.stop_reason = "end_turn"
    response.content = [
        MagicMock(type="thinking", thinking="..."), 
        MagicMock(type="text", text="test_"), 
        MagicMock(type="text", text="answer")
    ]
    provider._client.messages.create = AsyncMock(return_value=response)

    result = await provider.generate("test_message")
    assert result.answer == "test_answer"
    assert result.model == "test_model"

@pytest.mark.asyncio
async def test_generate_fails_with_empty_content():
    provider = ClaudeProvider(api_key="test_key", model="test_model")

    response = MagicMock()
    response.content = []
    provider._client.messages.create = AsyncMock(return_value=response)

    with pytest.raises(LLMError) as exc_info:
        await provider.generate("test_message")

    assert str(exc_info.value) == "Empty response"

@pytest.mark.asyncio
async def test_generate_fails_when_api_call_fails():
    provider = ClaudeProvider(api_key="test_key", model="test_model")

    provider._client.messages.create = AsyncMock(side_effect=AnthropicError("API Error"))

    with pytest.raises(LLMError) as exc_info:
        await provider.generate("test_message")

    assert str(exc_info.value) == "Claude request failed"

@pytest.mark.asyncio
async def test_generate_fails_when_refusal():
    provider = ClaudeProvider(api_key="test_key", model="test_model")

    provider._client.messages.create = AsyncMock(return_value=MagicMock(stop_reason="refusal"))

    with pytest.raises(LLMError) as exc_info:
        await provider.generate("test_message")

    assert str(exc_info.value) == "Claude declined the request"

@pytest.mark.asyncio
async def test_close_closes_client():
    provider = ClaudeProvider(api_key="test_key", model="test_model")
    provider._client.close = AsyncMock()

    await provider.close()

    provider._client.close.assert_awaited_once()