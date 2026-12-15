"""Агент LangGraph над MCP-сервером продажів (крок 2).

Інструменти агент бере не імпортом із mcp_server, а як справжній зовнішній клієнт: запускає сервер
окремим процесом і говорить із ним протоколом MCP через stdio (langchain-mcp-adapters).
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from mcp.client.stdio import get_default_environment

# Абсолютний шлях від цього файлу: агента можуть запустити з будь-якої теки.
SERVER_PATH = str(Path(__file__).resolve().parent / "mcp_server.py")

# Змінні агента, які пересилаємо серверу, — лише імена: значення задає той, хто запускає (тест, користувач),
# а якщо змінної немає, сервер бере власне значення за замовчуванням.
FORWARDED_ENV = ("SALES_DB_PATH", "EXPORT_DIR")


async def get_sales_tools() -> list[BaseTool]:
    """Запустити MCP-сервер продажів і повернути його інструменти як інструменти LangChain."""
    # Не все оточення агента, а системний мінімум плюс наші змінні: серверу не потрібні секрети агента
    # (OPENAI_API_KEY), тож він їх і не отримує — найменші привілеї.
    server_env = get_default_environment()
    for name in FORWARDED_ENV:
        if name in os.environ:
            server_env[name] = os.environ[name]

    client = MultiServerMCPClient(
        {
            # "sales" — ім'я сервера в клієнті: клієнт уміє тримати кілька серверів одночасно.
            "sales": {
                "transport": "stdio",
                # Той самий Python, що й агент: інакше запуститься перший із PATH, можливо, без пакета mcp.
                "command": sys.executable,
                "args": [SERVER_PATH],
                "env": server_env,
            }
        }
    )
    return await client.get_tools()
