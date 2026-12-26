import pytest
from unittest.mock import MagicMock

import os

os.environ["LLM_PROVIDERS__OPENAI__API_KEY"] = "test-key"
os.environ["LLM_PROVIDERS__OPENAI__MODEL"] = "test-model"
os.environ["LLM_PROVIDERS__CLAUDE__API_KEY"] = "test-key"
os.environ["LLM_PROVIDERS__CLAUDE__MODEL"] = "test-model"

@pytest.fixture
def mock_provider():
    return MagicMock()