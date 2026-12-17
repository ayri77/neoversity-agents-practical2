"""Контракт каркаса мультиагентного графа (крок 3.2): маршрутизація без жодної моделі.

AGENTS — кортеж робочих агентів: data_loader, sales_analyst, anomaly_detector, report_reviewer.
FINISH = "FINISH"; MAX_HOPS — скільки разів за одне питання супервізор може передати роботу агенту.

Route(BaseModel): next — Literal[агенти…, "FINISH"]; task: str = "" — доручення агенту.
MasState(MessagesState): detail: str, task: str, hops: int.

build_mas(decide, workers, respond) -> скомпільований граф:
- decide — async (state) -> Route: рішення супервізора (згодом — модель зі структурованою відповіддю);
- workers — dict імʼя → async (state) -> dict: робочі агенти (згодом — підграфи build_agent);
- respond — async (state) -> dict: фінальна відповідь користувачу (згодом — модель із format_numbers).

Маршрути: START → supervisor; supervisor → агент (next) або respond (FINISH); агент → supervisor;
respond → END. Супервізор записує в стан task із Route і збільшує hops. Коли hops уже дорівнює MAX_HOPS,
супервізор іде в respond, не питаючи decide. hops береться зі вхідного стану; немає — рахуємо від 0.
workers не збігаються з AGENTS (бракує чи зайвий) — ValueError під час збирання.
"""

from __future__ import annotations

import pytest
from langchain_core.messages import AIMessage, HumanMessage
from pydantic import ValidationError

import langgraph_mas
from langgraph_mas import Route

AGENTS = ("data_loader", "sales_analyst", "anomaly_detector", "report_reviewer")


class Script:
    """Супервізор за сценарієм: повертає заготовлені Route по черзі й запамʼятовує, що бачив."""

    def __init__(self, *routes: Route):
        self.routes = list(routes)
        self.seen: list[dict] = []

    async def __call__(self, state) -> Route:
        self.seen.append(state)
        if not self.routes:
            raise AssertionError("супервізора спитали більше разів, ніж передбачає сценарій")
        return self.routes.pop(0)


class Always:
    """Супервізор, що завжди відправляє до одного агента: перевірка ліміту передач."""

    def __init__(self, agent: str):
        self.agent = agent
        self.calls = 0

    async def __call__(self, state) -> Route:
        self.calls += 1
        return Route(next=self.agent, task="ще раз")


def make_workers(log: list):
    """Заглушки агентів: пишуть у журнал (імʼя, task) і додають у розмову свою репліку."""

    def make(name):
        async def worker(state):
            log.append((name, state.get("task")))
            return {"messages": [AIMessage(f"{name}: готово", name=name)]}

        return worker

    return {name: make(name) for name in AGENTS}


def make_respond(log: list):
    async def respond(state):
        log.append(("respond", None))
        return {"messages": [AIMessage("Фінальна відповідь")]}

    return respond


async def run(decide, question="Яка виручка за Q1 2026?", **extra):
    log: list = []
    graph = langgraph_mas.build_mas(decide, make_workers(log), make_respond(log))
    result = await graph.ainvoke({"messages": [HumanMessage(question)], **extra})
    return result, log


# Route: модель не може вигадати агента


def test_route_accepts_every_agent_and_finish():
    for name in (*AGENTS, "FINISH"):
        assert Route(next=name).next == name


@pytest.mark.parametrize("name", ["supervisor", "Sales_Analyst", "export_dashboard", ""])
def test_route_rejects_unknown_target(name):
    with pytest.raises(ValidationError):
        Route(next=name)


def test_route_task_defaults_to_empty():
    assert Route(next="FINISH").task == ""


def test_module_constants():
    assert langgraph_mas.AGENTS == AGENTS
    assert langgraph_mas.FINISH == "FINISH"
    assert isinstance(langgraph_mas.MAX_HOPS, int) and langgraph_mas.MAX_HOPS > 0


# Маршрути


async def test_finish_at_once_goes_straight_to_respond():
    decide = Script(Route(next="FINISH"))
    result, log = await run(decide)
    assert log == [("respond", None)]
    assert result["messages"][-1].content == "Фінальна відповідь"


async def test_simple_question_route():
    # Маршрут 1 з плану: аналітик → ревʼюер → відповідь
    decide = Script(
        Route(next="sales_analyst", task="виручка за 2026-Q1"),
        Route(next="report_reviewer", task="перевір числа"),
        Route(next="FINISH"),
    )
    _, log = await run(decide)
    assert log == [
        ("sales_analyst", "виручка за 2026-Q1"),
        ("report_reviewer", "перевір числа"),
        ("respond", None),
    ]


async def test_control_returns_to_supervisor_after_each_agent():
    decide = Script(Route(next="data_loader"), Route(next="anomaly_detector"), Route(next="FINISH"))
    await run(decide)
    # Супервізора спитали тричі: на старті й після кожного з двох агентів
    assert len(decide.seen) == 3
    assert decide.seen[1]["messages"][-1].name == "data_loader"
    assert decide.seen[2]["messages"][-1].name == "anomaly_detector"


async def test_conversation_keeps_all_replies_in_order():
    decide = Script(Route(next="sales_analyst"), Route(next="report_reviewer"), Route(next="FINISH"))
    result, _ = await run(decide)
    contents = [m.content for m in result["messages"]]
    assert contents == [
        "Яка виручка за Q1 2026?",
        "sales_analyst: готово",
        "report_reviewer: готово",
        "Фінальна відповідь",
    ]


async def test_supervisor_does_not_add_messages_itself():
    # Рішення супервізора — дані в стані (task), а не репліки в розмові
    decide = Script(Route(next="sales_analyst", task="виручка"), Route(next="FINISH"))
    result, _ = await run(decide)
    assert len(result["messages"]) == 3


# Ліміт передач


async def test_hop_limit_stops_endless_loop():
    decide = Always("sales_analyst")
    result, log = await run(decide)
    limit = langgraph_mas.MAX_HOPS
    assert log.count(("sales_analyst", "ще раз")) == limit
    assert log[-1] == ("respond", None)
    # Після ліміту decide більше не питають: зайвий виклик моделі нічого не змінить
    assert decide.calls == limit
    assert result["hops"] == limit


async def test_hops_count_handoffs():
    decide = Script(Route(next="data_loader"), Route(next="sales_analyst"), Route(next="FINISH"))
    result, _ = await run(decide)
    assert result["hops"] == 2


async def test_hops_start_from_input():
    limit = langgraph_mas.MAX_HOPS
    decide = Always("sales_analyst")
    _, log = await run(decide, hops=limit - 1)
    assert log.count(("sales_analyst", "ще раз")) == 1
    assert decide.calls == 1


# Збирання графа


def test_missing_worker_raises():
    log: list = []
    workers = make_workers(log)
    del workers["anomaly_detector"]
    with pytest.raises(ValueError, match="anomaly_detector"):
        langgraph_mas.build_mas(Script(), workers, make_respond(log))


def test_extra_worker_raises():
    log: list = []
    workers = make_workers(log)
    workers["export_bot"] = workers["data_loader"]
    with pytest.raises(ValueError, match="export_bot"):
        langgraph_mas.build_mas(Script(), workers, make_respond(log))
