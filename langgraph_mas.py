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

Карта модуля (✅ готово, ⏳ заглушка — хто її наповнить):
    AGENTS, FINISH, MAX_HOPS, Route, MasState   ✅ 3.2   константи й форма стану
    supervisor(state, decide)                   ✅ 3.2   вузол «кого кликати далі»
    make_worker(name, agent)                    ✅ 3.3а  підграф агента → вузол
    build_mas(decide, workers, respond)         ✅ 3.2   зʼєднує вузли ребрами
    make_decide(model)                          ✅ 3.3б  мозок супервізора (модель → Route)
    make_respond(agent)                         ✅ 3.3б  фінальна відповідь користувачу
    build_system(model, tools)                  ✅ 3.3   збирає все разом; ⏳ 3.3в — промпти агентів
    main()                                      ✅ 3.3   чат у консолі, як на кроці 2

Хто кого викликає:
    main → build_system:
        build_agent + make_worker   — для кожного з чотирьох агентів
        build_agent + make_respond  — фінальна відповідь
        make_decide                 — мозок супервізора
        build_mas                   — зʼєднати все в граф

Запуск діалогу: python langgraph_mas.py (потрібен .env з OPENAI_API_KEY і OPENAI_MODEL).
"""

from __future__ import annotations

import asyncio
import os
import sys
from collections.abc import Awaitable, Callable
from functools import partial
from typing import Literal

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.types import Command
from pydantic import BaseModel

import config
import prompts
from langgraph_agent import LOCAL_TOOLS, build_agent, get_sales_tools, greeting, handle_command
from permissions import tools_for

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
    Ідучи в respond, лишає в task, навіщо його кличуть: відповісти, перепитати чи сказати,
    що відповідь неповна.
    """
    hops = state.get("hops", 0)

    # Ліміт перевіряємо до виклику decide: зайвий виклик моделі нічого б не змінив.
    # Доручення про обрив пише код, а не модель: на цьому кроці модель і не викликається.
    if hops >= MAX_HOPS:
        return Command(goto="respond", update={"task": prompts.HOP_LIMIT_TASK})

    route = await decide(state)
    if route.next == FINISH:
        # Пишемо й порожнє task: інакше respond прочитав би старе доручення агента як своє.
        # Непорожнє — що уточнити в користувача (правило «бракує періоду» з промпта супервізора).
        return Command(goto="respond", update={"task": route.task})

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


# ============================ Ходячий скелет (крок 3.3) ============================
# Кожна функція нижче вже працює, тож main проходить увесь шлях від питання до відповіді.
# Заглушки (⏳) мають найпростіше тіло; наступні кроки замінюють їх по одній, і після кожної
# заміни система далі працює.


def make_decide(model: BaseChatModel) -> Decide:
    """Мозок супервізора: прочитати розмову й вирішити, кого кликати далі.

    Модель повертає не текст, а Route: Literal у схемі не дає їй вигадати агента. Перевіряти
    рішення й робити перехід — справа вузла supervisor, тут лише питаємо модель.
    """
    # Обгортку зі схемою будуємо раз на всю систему, а не на кожне рішення, — як bind_tools у build_agent.
    router = model.with_structured_output(Route)

    async def decide(state: MasState) -> Route:
        # Дату беремо на кожному виклику: процес може жити довше доби.
        prompt = prompts.SUPERVISOR_PROMPT.format(today=config.today().isoformat())
        # Супервізор, на відміну від агентів, бачить усю розмову: інакше не знав би, хто вже працював.
        request = [SystemMessage(prompt), *state["messages"]]
        return await router.ainvoke(request)

    return decide


def make_respond(agent: Runnable) -> Node:
    """Фінальна відповідь користувачу — єдине «вікно», через яке система говорить з людиною.

    agent — підграф build_agent з format_numbers і RESPOND_PROMPT: переказує сирі числа агентів
    людською мовою на поточному рівні деталізації. Як і make_worker, це фабрика-замикання.
    """

    async def respond(state: MasState) -> dict:
        # На відміну від агентів, бачить усю розмову: потрібні числа агентів і контекст «а в Києві?».
        # Копія, а не сам список стану: доручення нижче не має потрапити в історію.
        messages = state["messages"].copy()

        # Доручення супервізора: що уточнити в користувача або що відповідь неповна (ліміт).
        task = state.get("task")
        if task:
            messages.append(HumanMessage(task, name="supervisor"))

        payload = {
            "messages": messages,
            # Рівень потрібен і промпту, і format_numbers: точність числа бере код зі стану підграфа.
            "detail": state.get("detail", prompts.DEFAULT_DETAIL),
        }
        result = await agent.ainvoke(payload)

        # Без імені: це вже голос системи, а не агента. Виклики format_numbers лишаються в підграфі.
        return {"messages": [AIMessage(result["messages"][-1].content)]}

    return respond


def agent_prompt(name: str) -> str:
    """Системний промпт робочого агента.

    ⏳ ЗАГЛУШКА, наповнить крок 3.3в: окремі промпти агентів у prompts.py (роль, межі, формат
    сирих чисел). {today} лишається в шаблоні: його підставляє вузол моделі з кроку 2
    на кожному виклику. Тому f-рядок — лише перший шматок, з {name}.
    """
    return (
        f"Ти — агент {name} системи аналізу продажів. Виконай доручення супервізора своїми "
        "інструментами й поверни сирі числа з підписами, без округлення. Сьогодні {today}."
    )


def build_system(model: BaseChatModel, tools: list[BaseTool]) -> Runnable:
    """Зібрати всю систему: чотири агенти зі своїми інструментами, супервізор і відповідь.

    tools — загальний список (інструменти MCP плюс локальні); кожен агент отримує з нього лише
    свої за таблицею дозволів (tools_for). Опис або промпти змінюються тут, build_mas — ні.
    """
    workers = {}
    for name in AGENTS:
        # Підграф кроку 2: модель + лише дозволені агенту інструменти + його промпт.
        # Увага: report_reviewer отримує export_dashboard, а ворота HITL перед ним додає лише крок 5.
        # Доти від експорту без згоди стримує тільки промпт супервізора («лише на явне прохання»).
        agent = build_agent(model, tools_for(name, tools), agent_prompt(name))
        workers[name] = make_worker(name, agent)

    # Фінальна відповідь — теж підграф кроку 2: format_numbers — інструмент, тож потрібен цикл
    # «модель → інструмент → модель». Інструменти — супервізора: за таблицею дозволів лише format_numbers.
    responder = build_agent(model, tools_for("supervisor", tools), prompts.RESPOND_PROMPT)

    return build_mas(make_decide(model), workers, make_respond(responder))


async def main() -> None:
    """Діалог із мультиагентною системою в консолі: порожній рядок або exit — вихід."""
    # Налаштування — як у main кроку 2: .env тут, а не під час імпорту; без OPENAI_MODEL зупиняємось.
    load_dotenv()
    model_name = os.getenv("OPENAI_MODEL")
    if not model_name:
        sys.exit("Не задано OPENAI_MODEL у .env (див. .env.example)")

    model = ChatOpenAI(model=model_name, temperature=0)
    graph = build_system(model, await get_sales_tools() + LOCAL_TOOLS)

    mode = prompts.DEFAULT_DETAIL
    # Версій промптів MAS ще немає (зʼявляться разом із промптом супервізора на кроці 3.3б).
    print(greeting("MAS, заглушки кроку 3.3", mode))

    history: list[BaseMessage] = []
    while True:
        question = (await asyncio.to_thread(input, "> ")).strip()
        if question.startswith("/"):
            mode, message = handle_command(question, mode)
            print(message)
            continue
        if question in ("", "exit"):
            break
        history.append(HumanMessage(question))
        # task і hops не передаємо: кожне питання починається з чистого лічильника передач.
        result = await graph.ainvoke({"messages": history, "detail": mode})
        # Хто працював над цим питанням: підписані репліки агентів після питання.
        for message in result["messages"][len(history) :]:
            if message.name in AGENTS:
                print(f"  · {message.name}")
        history = result["messages"]
        print(history[-1].content)


if __name__ == "__main__":
    asyncio.run(main())
