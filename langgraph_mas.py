"""Каркас мультиагентної системи: супервізор і чотири робочі агенти (крок 3.2).

Схема «зірка»: супервізор обирає агента, агент виконує доручення й повертає керування
супервізору, і так доти, доки супервізор не скаже FINISH. Тоді фінальну відповідь
користувачу пише окремий вузол respond.

Хто що робить:
- decide (модель) лише вирішує, кого кликати, і повертає Route — дані, а не перехід;
- вузол supervisor (наш код) перетворює Route на Command, рахує hops і стежить за лімітом;
- рушій LangGraph виконує Command: застосовує update і переходить до вузла goto.

decide, workers і respond передаються ззовні. У тестах це заглушки, тож маршрутизацію
видно без жодної моделі; на кроці 3.3 їх замінять модель-супервізор, підграфи build_agent
і модель із format_numbers, а цей код не зміниться.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable
from functools import partial
from typing import Literal

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import Runnable
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command
from pydantic import BaseModel

import prompts

# Робочі агенти варіанта 6. Супервізор — не агент у цьому списку: він лише маршрутизує.
AGENTS = ("data_loader", "sales_analyst", "anomaly_detector", "report_reviewer")

# Слово моделі «роботу завершено». Куди воно веде, вирішує код: зараз — у respond,
# згодом спершу до report_reviewer, якщо числа ще ніхто не перевірив.
FINISH = "FINISH"

# Скільки разів за одне питання супервізор може передати роботу агенту. Власний ліміт,
# бо вбудований recursion_limit LangGraph (10 007 кроків) від петлі «супервізор ↔ агент» не врятує.
# Маршрут 2 (повний аналіз з експортом) — 5 передач; 8 лишає запас на повтор після ревʼюера.
MAX_HOPS: int = 8


class Route(BaseModel):
    """Рішення супервізора: кого кликати далі й що йому доручити.

    Literal не дає моделі вигадати агента: значення поза списком не пройде валідацію схеми.
    """

    next: Literal[*AGENTS, FINISH]
    task: str = ""


class MasState(MessagesState):
    """Стан мультиагентного графа: розмова плюс службові поля супервізора."""

    detail: str  # рівень деталізації відповіді (short / detailed)
    task: str  # доручення поточному агенту з останнього Route
    hops: int  # скільки разів супервізор уже передав роботу агенту


Decide = Callable[[MasState], Awaitable[Route]]
Node = Callable[[MasState], Awaitable[dict]]


async def supervisor(state: MasState, decide: Decide) -> Command:
    """Вузол супервізора: питає decide, кого кликати, і перетворює відповідь на перехід.

    Повідомлень у розмову не додає: рішення — це дані для коду, а не репліка користувачу.
    """
    hops = state.get("hops", 0)

    # Ліміт перевіряємо до виклику decide: зайвий виклик моделі нічого б не змінив.
    if hops >= MAX_HOPS:
        return Command(goto="respond")

    route = await decide(state)
    if route.next == FINISH:
        return Command(goto="respond")

    return Command(goto=route.next, update={"task": route.task, "hops": hops + 1})


def make_worker(name: str, agent: Runnable) -> Node:
    """Обгорнути підграф агента (build_agent) у вузол графа MAS.

    Фабрика: викликається раз на агента й повертає вузол, що памʼятає свої name і agent
    (замикання). Вузол вирішує, що агент отримує і що повертає в спільну розмову.
    """

    async def worker(state: MasState) -> dict:
        # Агент бачить лише останнє питання користувача — не переказ супервізора й не репліки
        # інших агентів: так немає «зіпсованого телефону», і чужа робота не відволікає.
        # Шукаємо з кінця: після питання в розмові можуть стояти відповіді агентів.
        # Питання в розмові є завжди: з нього граф і починається.
        for message in reversed(state["messages"]):
            if isinstance(message, HumanMessage):
                messages = [message]
                break

        # Доручення підписане іменем supervisor, щоб модель відрізняла його від слів користувача.
        task = state.get("task")
        if task:
            messages.append(HumanMessage(task, name="supervisor"))

        payload = {
            "messages": messages,
            # Без detail вузол моделі з кроку 2 впаде на state["detail"].
            "detail": state.get("detail", prompts.DEFAULT_DETAIL),
        }
        result = await agent.ainvoke(payload)

        # У спільну розмову — лише фінальна репліка, підписана іменем агента: виклики інструментів
        # лишаються в підграфі, а супервізор і код бачать, хто що сказав.
        return {"messages": [AIMessage(result["messages"][-1].content, name=name)]}

    return worker


def build_mas(decide: Decide, workers: dict[str, Node], respond: Node):
    """Зібрати граф «зірка»: START → supervisor ⇄ агенти, supervisor → respond → END.

    Набір workers мусить точно збігатися з AGENTS: описку чи забутого агента ловимо
    під час збирання, а не посеред розмови з користувачем.
    """
    unknown_agents = []
    for name in workers:
        if name not in AGENTS:
            unknown_agents.append(name)
    if unknown_agents:
        raise ValueError(f"Невідомі агенти: {', '.join(unknown_agents)}")

    missing_agents = []
    for name in AGENTS:
        if name not in workers:
            missing_agents.append(name)
    if missing_agents:
        raise ValueError(f"Бракує агентів: {', '.join(missing_agents)}")

    builder = StateGraph(MasState)

    # partial «вшиває» decide у вузол: LangGraph викликає вузол лише зі state.
    # destinations потрібні тільки для малюнка графа: переходи робить Command, а не ребра.
    builder.add_node(
        "supervisor",
        partial(supervisor, decide=decide),
        destinations=(*AGENTS, "respond"),
    )
    for name, agent in workers.items():
        builder.add_node(name, agent)
    builder.add_node("respond", respond)

    builder.add_edge(START, "supervisor")
    # Після будь-якого агента керування завжди повертається до супервізора.
    for name in workers:
        builder.add_edge(name, "supervisor")
    builder.add_edge("respond", END)

    return builder.compile()
