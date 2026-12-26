from unittest.mock import MagicMock

from app.dependencies.llm import get_llm_provider

def test_get_llm_provider_returns_provider_from_app_state(mock_provider):
    # Arrange
    mock_request = MagicMock()
    mock_request.app.state.llm_provider = mock_provider

    # Act
    provider = get_llm_provider(mock_request)

    # Assert
    assert provider is mock_provider