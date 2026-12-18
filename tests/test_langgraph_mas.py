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

from types import SimpleNamespace

import pytest
from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
from pydantic import ValidationError

import langgraph_mas
import permissions
import prompts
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


# make_worker: підграф build_agent як вузол-агент (крок 3.3а)
#
# make_worker(name, agent) -> async (state) -> dict, де agent — скомпільований підграф (має ainvoke).
# Вхід агента: {"messages": [останнє HumanMessage розмови, HumanMessage(task, name="supervisor")],
#               "detail": detail зі стану або prompts.DEFAULT_DETAIL}. Порожнє чи відсутнє task —
#               лише питання користувача. Відповіді інших агентів агент не бачить.
# Вихід: {"messages": [AIMessage(content фінальної відповіді підграфа, name=name)]} — і нічого більше:
#        виклики інструментів лишаються всередині підграфа, task і hops вузол не змінює.


class FakeAgent:
    """Підграф-заглушка: запамʼятовує вхід і відповідає з «внутрішньою кухнею» інструментів."""

    def __init__(self, answer: str = "Київ: 18828426.5"):
        self.answer = answer
        self.inputs: list[dict] = []

    async def ainvoke(self, payload: dict) -> dict:
        self.inputs.append(payload)
        call = {"name": "calculate_kpis", "args": {"period": "2026-Q1"}, "id": "call_1"}
        return {
            "messages": [
                *payload["messages"],
                AIMessage("", tool_calls=[call]),
                ToolMessage('{"total": 55358959.5}', tool_call_id="call_1"),
                AIMessage(self.answer),
            ],
            "detail": payload["detail"],
        }


def conversation():
    """Розмова з двома питаннями й відповідями агентів між ними."""
    return [
        HumanMessage("Яка виручка за Q1 2026?"),
        AIMessage("sales_analyst: 55358959.5", name="sales_analyst"),
        AIMessage("Виручка 55,4 млн."),
        HumanMessage("А в Києві?"),
        AIMessage("data_loader: готово", name="data_loader"),
    ]


async def test_worker_sees_last_question_and_task():
    agent = FakeAgent()
    node = langgraph_mas.make_worker("sales_analyst", agent)
    await node({"messages": conversation(), "task": "виручка Київ 2026-Q1", "detail": "short"})
    sent = agent.inputs[0]["messages"]
    assert len(sent) == 2
    assert isinstance(sent[0], HumanMessage) and sent[0].content == "А в Києві?"
    assert isinstance(sent[1], HumanMessage)
    assert sent[1].content == "виручка Київ 2026-Q1"
    assert sent[1].name == "supervisor"


@pytest.mark.parametrize("extra", [{"task": ""}, {}])
async def test_worker_without_task_gets_only_question(extra):
    agent = FakeAgent()
    node = langgraph_mas.make_worker("data_loader", agent)
    await node({"messages": conversation(), "detail": "short", **extra})
    sent = agent.inputs[0]["messages"]
    assert [m.content for m in sent] == ["А в Києві?"]


async def test_worker_passes_detail_from_state():
    agent = FakeAgent()
    node = langgraph_mas.make_worker("sales_analyst", agent)
    await node({"messages": conversation(), "task": "x", "detail": "detailed"})
    assert agent.inputs[0]["detail"] == "detailed"


async def test_worker_without_detail_uses_default():
    agent = FakeAgent()
    node = langgraph_mas.make_worker("sales_analyst", agent)
    await node({"messages": conversation(), "task": "x"})
    assert agent.inputs[0]["detail"] == prompts.DEFAULT_DETAIL


async def test_worker_returns_only_final_reply_with_its_name():
    node = langgraph_mas.make_worker("anomaly_detector", FakeAgent("Аномалій немає"))
    update = await node({"messages": conversation(), "task": "x", "detail": "short"})
    assert set(update) == {"messages"}  # task і hops вузол агента не чіпає
    [reply] = update["messages"]
    assert isinstance(reply, AIMessage)
    assert reply.content == "Аномалій немає"
    assert reply.name == "anomaly_detector"
    assert not reply.tool_calls


async def test_workers_in_graph_do_not_see_each_other():
    agents = {name: FakeAgent(f"{name}: числа") for name in AGENTS}
    workers = {name: langgraph_mas.make_worker(name, agent) for name, agent in agents.items()}
    decide = Script(
        Route(next="data_loader", task="завантаж Q1"),
        Route(next="sales_analyst", task="виручка Q1"),
        Route(next="FINISH"),
    )
    graph = langgraph_mas.build_mas(decide, workers, make_respond([]))
    result = await graph.ainvoke({"messages": [HumanMessage("Яка виручка за Q1 2026?")], "detail": "short"})

    seen = [m.content for m in agents["sales_analyst"].inputs[0]["messages"]]
    assert seen == ["Яка виручка за Q1 2026?", "виручка Q1"]
    # У спільній розмові — питання, по одній репліці від кожного агента й фінальна відповідь.
    assert [type(m).__name__ for m in result["messages"]] == [
        "HumanMessage",
        "AIMessage",
        "AIMessage",
        "AIMessage",
    ]
    assert [m.name for m in result["messages"][1:3]] == ["data_loader", "sales_analyst"]


# Ходячий скелет (крок 3.3): усе зібрано разом, заглушки — найпростіші.
#
# make_decide(model) — заглушка: остання репліка — питання користувача → Route(sales_analyst,
#   task=текст питання); інакше FINISH. Модель не викликається.
# make_respond(model) — заглушка: AIMessage з текстом останньої репліки, без імені.
# agent_prompt(name) — заглушка: називає агента й лишає {today} для вузла моделі кроку 2.
# build_system(model, tools) — build_agent(model, tools_for(name, tools), agent_prompt(name)) для
#   кожного агента, make_worker, make_decide, make_respond, build_mas.
# main() — консольний діалог, як на кроці 2: друкує, які агенти працювали, і відповідь.

ALL_TOOLS = sorted(set().union(*permissions.TOOL_PERMISSIONS.values()))


def stub_tools():
    return [SimpleNamespace(name=name) for name in ALL_TOOLS]


async def test_skeleton_decide_sends_question_to_analyst():
    decide = langgraph_mas.make_decide(model=None)
    route = await decide({"messages": [HumanMessage("Яка виручка за Q1 2026?")]})
    assert route == Route(next="sales_analyst", task="Яка виручка за Q1 2026?")


async def test_skeleton_decide_finishes_after_agent_reply():
    decide = langgraph_mas.make_decide(model=None)
    state = {"messages": [HumanMessage("Q"), AIMessage("55358959.5", name="sales_analyst")]}
    assert (await decide(state)).next == "FINISH"


async def test_skeleton_respond_repeats_last_reply():
    respond = langgraph_mas.make_respond(model=None)
    update = await respond({"messages": [HumanMessage("Q"), AIMessage("55358959.5", name="sales_analyst")]})
    [reply] = update["messages"]
    assert isinstance(reply, AIMessage)
    assert reply.content == "55358959.5"
    assert reply.name is None  # це вже голос системи, а не агента


def test_agent_prompt_names_agent_and_keeps_today_for_model_node():
    prompt = langgraph_mas.agent_prompt("anomaly_detector")
    assert "anomaly_detector" in prompt
    assert "2026-12-18" in prompt.format(today="2026-12-18", detail="коротко")


@pytest.fixture
def fake_agents(monkeypatch):
    """Підміняє build_agent: записує, що отримав кожен агент, і повертає FakeAgent."""
    built: dict = {}

    def fake_build_agent(model, tools, system_prompt):
        agent = FakeAgent(f"відповідь {len(built)}")
        built[len(built)] = {"tools": [t.name for t in tools], "prompt": system_prompt, "agent": agent}
        return agent

    monkeypatch.setattr(langgraph_mas, "build_agent", fake_build_agent)
    return built


def test_build_system_gives_each_agent_only_its_tools(fake_agents):
    langgraph_mas.build_system(model=None, tools=stub_tools())
    assert len(fake_agents) == len(AGENTS)
    for name, built in zip(AGENTS, fake_agents.values(), strict=True):
        assert set(built["tools"]) == permissions.TOOL_PERMISSIONS[name]
        assert name in built["prompt"]


async def test_build_system_runs_question_through_analyst(fake_agents):
    graph = langgraph_mas.build_system(model=None, tools=stub_tools())
    result = await graph.ainvoke({"messages": [HumanMessage("Яка виручка?")], "detail": "short"})
    analyst = fake_agents[AGENTS.index("sales_analyst")]["agent"]
    others = [b["agent"] for i, b in fake_agents.items() if i != AGENTS.index("sales_analyst")]
    assert len(analyst.inputs) == 1
    assert all(agent.inputs == [] for agent in others)  # у скелеті працює лише аналітик
    assert result["messages"][-1].content == analyst.answer


@pytest.fixture
def mas_console(monkeypatch, fake_agents):
    """Консоль без мережі: .env не читаємо, модель і сервер MCP — заглушки, input — за сценарієм."""
    monkeypatch.setattr(langgraph_mas, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setattr(langgraph_mas, "ChatOpenAI", lambda **kwargs: None)
    monkeypatch.setenv("OPENAI_MODEL", "gpt-test")

    async def fake_sales_tools():
        return [SimpleNamespace(name=name) for name in ALL_TOOLS if name != "format_numbers"]

    monkeypatch.setattr(langgraph_mas, "get_sales_tools", fake_sales_tools)

    def type_lines(*lines):
        answers = iter(lines)
        monkeypatch.setattr("builtins.input", lambda prompt="": next(answers))

    return type_lines


async def test_main_prints_who_worked_and_the_answer(mas_console, fake_agents, capsys):
    mas_console("Яка виручка?", "exit")
    await langgraph_mas.main()
    printed = capsys.readouterr().out
    analyst = fake_agents[AGENTS.index("sales_analyst")]["agent"]
    assert "· sales_analyst" in printed
    assert analyst.answer in printed


async def test_main_without_model_name_stops_before_dialogue(mas_console, monkeypatch):
    monkeypatch.delenv("OPENAI_MODEL")
    mas_console()
    with pytest.raises(SystemExit, match="OPENAI_MODEL"):
        await langgraph_mas.main()
