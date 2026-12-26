from unittest.mock import AsyncMock, MagicMock

import pytest

from app.main import app

@pytest.mark.asyncio
async def test_lifespan_creates_and_closes_provider(monkeypatch, mock_provider):
    # Arrange
    mock_provider.close = AsyncMock()

    mock_get_provider = MagicMock(return_value=mock_provider)

    monkeypatch.setattr("app.main.get_provider", mock_get_provider)

    # Act
    async with app.router.lifespan_context(app):
        # Assert startup
        mock_get_provider.assert_called_once()
        assert app.state.llm_provider is mock_provider

    # Assert shutdown
    mock_provider.close.assert_awaited_once()