"""Тест-спека модуля `envelope.py` (крок 1.1).

Конверт — спільний контракт між MCP-сервером (він конверти будує) і агентами LangGraph / CrewAI
(вони їх читають). Тому він в окремому модулі, а не всередині mcp_server.py.

- ok(data) -> str: JSON-рядок {"status": "ok", "data": data};
- error(message) -> str: JSON-рядок {"status": "error", "error": message};
- кирилиця пишеться як є, не \\uXXXX: текст читають модель (менше токенів) і людина в trace.
"""

from __future__ import annotations

import json

from sales_mas.envelope import error, ok


class TestEnvelope:
    """Крок 1.1. ok і error будують JSON-конверт; кирилиця пишеться як є."""

    def test_ok_wraps_data(self):
        result = ok({"period": "2026-Q1", "revenue": 55358959.5})
        assert isinstance(result, str)
        assert json.loads(result) == {"status": "ok", "data": {"period": "2026-Q1", "revenue": 55358959.5}}

    def test_ok_accepts_any_json_value(self):
        assert json.loads(ok([{"group": "Київ", "value": 1}]))["data"] == [{"group": "Київ", "value": 1}]
        assert json.loads(ok(0))["data"] == 0

    def test_error_wraps_message(self):
        result = error("Невідомий регіон: 'Львов'")
        assert isinstance(result, str)
        assert json.loads(result) == {"status": "error", "error": "Невідомий регіон: 'Львов'"}

    def test_cyrillic_is_not_escaped(self):
        assert "Київ" in ok({"region": "Київ"})
        assert "Невідомий" in error("Невідомий регіон")
