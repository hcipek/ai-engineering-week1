import pytest

from app.services.llm.claude_provider import ClaudeProvider
from app.services.llm.openai_provider import OpenAIProvider
from app.services.llm.provider_factory import get_provider, PROVIDERS
from app.config import settings

def test_all_providers_are_covered_by_tests():
    assert set(PROVIDERS) == {"openai", "claude"}

@pytest.mark.parametrize(
    ("provider_name", "expected_class"),
    [
        ("openai", OpenAIProvider),
        ("claude", ClaudeProvider),
    ],
)
def test_get_provider_returns_correct_provider_instance(monkeypatch, provider_name, expected_class):
    # Arrange
    monkeypatch.setattr(settings, "llm_provider", provider_name)

    # Act
    provider_instance = get_provider()

    # Assert
    assert isinstance(provider_instance, expected_class)

def test_get_provider_raises_value_error_for_invalid_provider(monkeypatch):
    # Arrange
    monkeypatch.setattr(settings, "llm_provider", "invalid_provider")

    # Act & Assert
    with pytest.raises(ValueError) as exc_info:
        get_provider()

    assert str(exc_info.value) == "Unknown provider: invalid_provider"

@pytest.mark.parametrize("provider_name", PROVIDERS)
def test_get_provider_raises_value_error_for_missing_configuration(monkeypatch, provider_name):
    # Arrange
    monkeypatch.setattr(settings, "llm_provider", provider_name)
    monkeypatch.delitem(settings.llm_providers, provider_name)

    # Act & Assert
    with pytest.raises(ValueError) as exc_info:
        get_provider()

    assert str(exc_info.value) == f"Configuration for provider {provider_name} not found" 