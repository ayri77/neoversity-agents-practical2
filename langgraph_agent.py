"""Агент LangGraph над MCP-сервером продажів (крок 2).

Інструменти агент бере не імпортом із mcp_server, а як справжній зовнішній клієнт: запускає сервер
окремим процесом і говорить із ним протоколом MCP через stdio (langchain-mcp-adapters).
Граф — цикл ReAct: модель вирішує, які інструменти викликати, вузол інструментів виконує їх
через сервер і повертає результати моделі, доки та не дасть остаточну відповідь.

Запуск діалогу: python langgraph_agent.py (потрібен .env з OPENAI_API_KEY і OPENAI_MODEL).
"""

from __future__ import annotations

import asyncio
import os
import sys
from functools import partial
from pathlib import Path
from typing import Annotated, Literal

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool, tool
from langchain_mcp_adapters.client import MultiServerMCPClient
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import InjectedState, ToolNode
from langgraph.prebuilt.tool_node import AsyncToolCallWrapper
from mcp.client.stdio import get_default_environment

import config
import local_tools
import prompts

# Абсолютний шлях від цього файлу: агента можуть запустити з будь-якої теки.
SERVER_PATH = str(Path(__file__).resolve().parent / "mcp_server.py")

# Змінні агента, які пересилаємо серверу, — лише імена: значення задає той, хто запускає (тест, користувач),
# а якщо змінної немає, сервер бере власне значення за замовчуванням.
FORWARDED_ENV = ("SALES_DB_PATH", "EXPORT_DIR")


class AgentState(MessagesState):
    """Стан графа: історія розмови плюс рівень деталізації."""

    # Ключ із prompts.DETAIL_LEVELS («коротко», «детально»): його перемикають команди користувача,
    # а модель отримує опис рівня. У стані, а не в промпті: на кроці 5 він збережеться разом з історією.
    detail: str
    # Успішні виклики інших агентів у цьому питанні (крок 4.3в, MAS). Підграфу самому не потрібне,
    # але без поля LangGraph відкинув би done з входу, і guard не побачив би його в request.state.
    done: list[dict]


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


# ============================ Локальні інструменти ============================
# Сама логіка — у local_tools, без LangChain: її ж перевикористає CrewAI-версія.
# Тут лише обгортка, з якої @tool будує те, що бачить модель: назву, опис (докстринг) і схему (типи).


# Модель обирає лише вид числа, а точність — код за рівнем деталізації: двічі наживо модель
# правило «рівень → стиль» з промпта не виконала. detail підставляє ToolNode зі стану графа
# (InjectedState), тож у схему для моделі цей параметр не потрапляє.
# Literal, а не str: перелік видів потрапляє в схему, і модель бачить його ще до виклику.
# Хибний вид pydantic відхиляє до виклику функції, і помилка повертається моделі як відповідь
# інструмента. Із str хибне значення дійшло б до винятку всередині функції, а ToolNode такі
# винятки не ловить: впав би весь граф.
@tool("format_numbers")
def format_numbers(
    values: list[float],
    kind: Literal["amount", "share"],
    detail: Annotated[str, InjectedState("detail")],
) -> list[str]:
    """Оформити числа для відповіді користувачу.

    Повертає рядки в тому ж порядку, що й values. Точність обирає сам інструмент. Види:
    amount — суми й кількості: виручка, середній чек, кількість замовлень (55358959.5);
    share — частки від 0 до 1, зокрема частка повернень (0.0334 → «3,3 %»).
    """
    # Частка — завжди відсотки; суму на рівні «детально» показуємо цілою, на «коротко» — з одиницею.
    style = "percent" if kind == "share" else "full" if detail == "detailed" else "short"
    return local_tools.format_numbers(values, style)


# Інструменти, що працюють у процесі агента, без сервера. main додає їх до інструментів MCP.
LOCAL_TOOLS = [format_numbers]

# ============================== Вузли графа ==============================


async def agent(state: AgentState, llm: Runnable, system_prompt: str) -> dict:
    """Вузол моделі: системний промпт плюс уся історія розмови; повертає відповідь моделі."""
    # Промпт додаємо до запиту, а не до стану: інакше він зберігся б в історії розмови,
    # і розмова, відновлена з контрольної точки (крок 5), тягнула б за собою старий промпт.
    # Дату беремо на кожному виклику, а не під час імпорту: процес агента може жити довше доби.
    # ISO (2026-12-15) однозначний будь-якою мовою, на відміну від 15.12 чи 12/15.
    # Модель бачить опис рівня, а не голий ключ: «коротко» без пояснення вона тлумачила б як завгодно.
    # Шаблон без {detail} (v1) зайвий аргумент format просто ігнорує.
    detail = prompts.DETAIL_LEVELS[state["detail"]]
    prompt = system_prompt.format(today=config.today().isoformat(), detail=detail)
    request = [SystemMessage(prompt), *state["messages"]]
    # async + ainvoke: відповідь OpenAI чекаємо секундами, і цикл подій у цей час вільний.
    # Синхронний вузол LangGraph виконав би в окремому потоці — працює, але це обхід.
    reply = await llm.ainvoke(request)
    # Лише нове повідомлення: редуктор add_messages сам допише його до історії.
    return {"messages": [reply]}


def route(state: AgentState) -> str:
    """Куди після моделі: є виклики інструментів — до вузла інструментів, немає — кінець."""
    # Власна функція замість готового tools_condition: на кроці 5 тут з'явиться третя гілка —
    # підтвердження людиною для інструментів, що змінюють оточення (за readOnlyHint).
    if state["messages"][-1].tool_calls:
        return "tools"
    return END


def build_agent(
    model: BaseChatModel,
    tools: list[BaseTool],
    system_prompt: str,
    tool_guard: AsyncToolCallWrapper | None = None,
) -> Runnable:
    """Зібрати граф ReAct: модель → (інструменти → модель)* → кінець.

    system_prompt — шаблон із {today} і {detail}. Яку версію взяти, вирішує той, хто збирає граф:
    сам граф про версії й налаштування нічого не знає.
    tool_guard — перехоплювач кожного виклику інструмента (крок 4.2в): ToolNode віддає йому
    запит і функцію виконання, а він вирішує, кликати інструмент чи повернути помилку.
    Без нього (крок 2) інструменти виконуються одразу.
    """
    # Без інструментів модель просто відповідала б текстом, і помилка проявилася б лише в розмові.
    if not tools:
        raise ValueError("Не передані інструменти агента")
    # bind_tools повертає нову обгортку з описами інструментів; сама модель лишається як була.
    model_with_tools = model.bind_tools(tools)

    # Граф збираємо вручну, а не create_react_agent: кроки 3 і 5 додають власні вузли й гілки.
    builder = StateGraph(AgentState)
    builder.add_node("agent", partial(agent, llm=model_with_tools, system_prompt=system_prompt))
    builder.add_node("tools", ToolNode(tools, awrap_tool_call=tool_guard))

    builder.add_edge(START, "agent")
    builder.add_conditional_edges("agent", route, ["tools", END])
    builder.add_edge("tools", "agent")
    return builder.compile()


# Команди — ключі DETAIL_LEVELS: окремого списку немає, тож новий рівень одразу стає командою.
COMMANDS = tuple(f"/{level}" for level in prompts.DETAIL_LEVELS)


def greeting(version: str, mode: str) -> str:
    """Текст привітання: режими, команди, версія промпта й поточний режим."""
    # Повертає текст, а не друкує: консоль його надрукує, UI покаже у своєму вікні.
    return prompts.GREETING.format(
        levels="\n".join(f"- {description}" for description in prompts.DETAIL_LEVELS.values()),
        commands=", ".join(COMMANDS),
        version=version,
        level=prompts.DETAIL_LEVELS[mode],
    )


def handle_command(command: str, mode: str) -> tuple[str, str]:
    """Обробити команду користувача: повертає (новий режим, повідомлення для користувача)."""
    # Невідома команда повертає поточний режим, а не позначку помилки: результат завжди придатний,
    # і тому, хто викликає, нема що забути перевірити.
    level = command.strip().lower().removeprefix("/")
    if level not in prompts.DETAIL_LEVELS:
        return mode, f"Невідома команда {command}, режим не змінено. Команди: {', '.join(COMMANDS)}"
    return level, f"Встановлено режим деталізації: {level}"


async def main() -> None:
    """Діалог з агентом у консолі: порожній рядок або exit — вихід."""
    # .env читаємо тут, а не під час імпорту: тести імпортують модуль і ключа бачити не повинні.
    load_dotenv()
    # Перевіряємо самі: без імені ChatOpenAI мовчки взяв би власну модель за замовчуванням.
    # not ловить і відсутню змінну, і порожній рядок OPENAI_MODEL= з .env.example.
    model_name = os.getenv("OPENAI_MODEL")
    if not model_name:
        sys.exit("Не задано OPENAI_MODEL у .env (див. .env.example)")

    # Невідома версія — помилка, а не тиха підміна версією за замовчуванням: інакше порівняння
    # «v1 проти v3» насправді порівнювало б v1 з v2, і ніхто б цього не помітив.
    version = config.system_prompt_version()
    if version not in prompts.SYSTEM_PROMPTS:
        known = ", ".join(sorted(prompts.SYSTEM_PROMPTS))
        sys.exit(f"Невідома версія SYSTEM_PROMPT_VERSION={version} у .env; є: {known}")

    # Налаштування — один раз до циклу: get_sales_tools запускає сервер, граф збирається не щоходу.
    # temperature=0: те саме питання має давати той самий розрахунок.
    model = ChatOpenAI(model=model_name, temperature=0)
    graph = build_agent(model, await get_sales_tools() + LOCAL_TOOLS, prompts.SYSTEM_PROMPTS[version])

    mode = prompts.DEFAULT_DETAIL
    print(greeting(version, mode))

    history: list[BaseMessage] = []
    while True:
        # input() чекає людину блокуюче; в окремому потоці він не зупиняє цикл подій.
        question = (await asyncio.to_thread(input, "> ")).strip()
        # Команду обробляє код: ні моделі, ні в історію вона не йде.
        if question.startswith("/"):
            mode, message = handle_command(question, mode)
            print(message)
            continue
        if question in ("", "exit"):
            break
        history.append(HumanMessage(question))
        result = await graph.ainvoke({"messages": history, "detail": mode})
        # Граф повертає всю розмову: передане плюс нове. Тому замінюємо, а не дописуємо.
        history = result["messages"]
        print(history[-1].content)


if __name__ == "__main__":
    asyncio.run(main())
