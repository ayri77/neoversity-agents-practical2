"""Агент LangGraph над MCP-сервером продажів (крок 2).

Інструменти агент бере не імпортом із mcp_server, а як справжній зовнішній клієнт: запускає сервер
окремим процесом і говорить із ним протоколом MCP через stdio (langchain-mcp-adapters).
Граф — цикл ReAct: модель вирішує, які інструменти викликати, вузол інструментів виконує їх
через сервер і повертає результати моделі, доки та не дасть остаточну відповідь.
"""

from __future__ import annotations

import os
import sys
from functools import partial
from pathlib import Path

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import SystemMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode
from mcp.client.stdio import get_default_environment

# Абсолютний шлях від цього файлу: агента можуть запустити з будь-якої теки.
SERVER_PATH = str(Path(__file__).resolve().parent / "mcp_server.py")

# Змінні агента, які пересилаємо серверу, — лише імена: значення задає той, хто запускає (тест, користувач),
# а якщо змінної немає, сервер бере власне значення за замовчуванням.
FORWARDED_ENV = ("SALES_DB_PATH", "EXPORT_DIR")

# Заглушка: зміст промпта — крок 2.3.
SYSTEM_PROMPT = "test prompt"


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


# ============================== Вузли графа ==============================


async def agent(state: MessagesState, llm: Runnable) -> dict:
    """Вузол моделі: системний промпт плюс уся історія розмови; повертає відповідь моделі."""
    # Промпт додаємо до запиту, а не до стану: інакше він зберігся б в історії розмови,
    # і розмова, відновлена з контрольної точки (крок 5), тягнула б за собою старий промпт.
    request = [SystemMessage(SYSTEM_PROMPT), *state["messages"]]
    # async + ainvoke: відповідь OpenAI чекаємо секундами, і цикл подій у цей час вільний.
    # Синхронний вузол LangGraph виконав би в окремому потоці — працює, але це обхід.
    reply = await llm.ainvoke(request)
    # Лише нове повідомлення: редуктор add_messages сам допише його до історії.
    return {"messages": [reply]}


def route(state: MessagesState) -> str:
    """Куди після моделі: є виклики інструментів — до вузла інструментів, немає — кінець."""
    # Власна функція замість готового tools_condition: на кроці 5 тут з'явиться третя гілка —
    # підтвердження людиною для інструментів, що змінюють оточення (за readOnlyHint).
    if state["messages"][-1].tool_calls:
        return "tools"
    return END


def build_agent(model: BaseChatModel, tools: list[BaseTool]) -> Runnable:
    """Зібрати граф ReAct: модель → (інструменти → модель)* → кінець."""
    # Без інструментів модель просто відповідала б текстом, і помилка проявилася б лише в розмові.
    if not tools:
        raise ValueError("Не передані інструменти агента")
    # bind_tools повертає нову обгортку з описами інструментів; сама модель лишається як була.
    model_with_tools = model.bind_tools(tools)

    # Граф збираємо вручну, а не create_react_agent: кроки 3 і 5 додають власні вузли й гілки.
    builder = StateGraph(MessagesState)
    builder.add_node("agent", partial(agent, llm=model_with_tools))
    builder.add_node("tools", ToolNode(tools))

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route, ["tools", END])
    builder.add_edge("tools", "agent")
    return builder.compile()
