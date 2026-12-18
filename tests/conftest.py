"""Спільне для всіх тестів."""

from __future__ import annotations

import pytest

# Змінні, що вмикають трасування LangSmith (нові й старі імена). Якщо вони є в оточенні терміналу,
# LangChain відправляв би трейси тестових запусків у мережу — тести мережі не торкаються.
_TRACING_ENV = (
    "LANGSMITH_TRACING",
    "LANGSMITH_TRACING_V2",
    "LANGCHAIN_TRACING",
    "LANGCHAIN_TRACING_V2",
    "LANGSMITH_API_KEY",
    "LANGCHAIN_API_KEY",
)


@pytest.fixture(autouse=True)
def no_tracing(monkeypatch):
    """Кожен тест — без трасування, хоч би що стояло в оточенні."""
    for name in _TRACING_ENV:
        monkeypatch.delenv(name, raising=False)
