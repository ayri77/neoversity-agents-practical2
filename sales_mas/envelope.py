"""Конверт відповіді інструментів: спільний контракт MCP-сервера та агентів.

Кожен інструмент повертає JSON-рядок однієї з двох форм:
    {"status": "ok", "data": ...}
    {"status": "error", "error": "повідомлення"}
Сервер конверти будує, агенти LangGraph і CrewAI їх читають і розгалужуються за `status`.
"""

from __future__ import annotations

import json
from typing import Any


def ok(data: Any) -> str:
    """Успішна відповідь: будь-яке значення, що серіалізується в JSON, у полі `data`."""
    # ensure_ascii=False лишає кирилицю читабельною для моделі й у trace (без \uXXXX).
    return json.dumps({"status": "ok", "data": data}, ensure_ascii=False)


def error(message: str) -> str:
    """Відповідь з помилкою: зрозуміле моделі повідомлення, з якого вона виправить аргументи."""
    return json.dumps({"status": "error", "error": message}, ensure_ascii=False)
