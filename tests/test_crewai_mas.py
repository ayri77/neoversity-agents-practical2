"""Тести CrewAI-версії (крок 7). Моделі не викликаються, MCP-сервер не запускається."""

from __future__ import annotations

import json
from typing import Any

import pytest
from crewai import Process
from crewai.llms.base_llm import BaseLLM
from crewai.tools import BaseTool

import config
import crewai_mas
import envelope
import guardrails
import hitl
import permissions
import prompts
import validation
from crewai_mas import GuardedTool, Session

KPI_ARGS = {"period": "2026-q1", "metric": "revenue", "group_by": "none"}
KPI_DATA = {
    "period": "2026-Q1",
    "metric": "revenue",
    "group_by": "none",
    "total": 55358959.5,
    "rows": [{"group": "усього", "value": 55358959.5}],
}
KPI_OK = envelope.ok(KPI_DATA)
EXPORT_ARGS = {"report_name": "q1_sales", "format": "csv", "period": "2026-Q1"}
EXPORT_OK = envelope.ok({"path": "q1_sales.csv", "format": "csv", "period": "2026-Q1", "rows": 2228})
CHECKED_Q1 = [
    {"tool": "calculate_kpis", "period": "2026-Q1"},
    {"tool": "detect_sales_anomalies", "period": "2026-Q1"},
]


class Person:
    """Людина-заглушка для session.ask: відповідає за сценарієм і запамʼятовує, що їй показали."""

    def __init__(self, *answers: str):
        self.answers = list(answers)
        self.shown: list[str] = []

    def __call__(self, text: str) -> str:
        self.shown.append(text)
        return self.answers.pop(0)


class Execute:
    """Справжній інструмент-заглушка: запамʼятовує аргументи, віддає готову відповідь."""

    def __init__(self, reply: str = KPI_OK):
        self.reply = reply
        self.calls: list[dict] = []

    def __call__(self, args: dict) -> str:
        self.calls.append(args)
        return self.reply


def problem_of(reply: str) -> str:
    """Текст відмови з конверта; не відмова — тест падає."""
    answer = json.loads(reply)
    assert answer["status"] == "error"
    return answer["error"]


@pytest.fixture(autouse=True)
def export_folder(monkeypatch, tmp_path):
    monkeypatch.setenv("EXPORT_DIR", str(tmp_path))
    return tmp_path


class TestGuardedCallRules:
    """Крок 7а. guarded_call: п. 1 (allowlist, аргументи), п. 3–5 (виклик, KPI, done)."""

    def test_allowed_call_returns_tool_reply(self):
        execute = Execute()
        session = Session(ask=Person())
        assert crewai_mas.guarded_call("sales_analyst", "calculate_kpis", KPI_ARGS, session, execute) == KPI_OK
        assert execute.calls == [KPI_ARGS]

    def test_foreign_tool_is_refused(self):
        execute = Execute()
        reply = crewai_mas.guarded_call("data_loader", "calculate_kpis", KPI_ARGS, Session(ask=Person()), execute)
        assert problem_of(reply) == guardrails.check_tool_call("data_loader", "calculate_kpis", KPI_ARGS)
        assert execute.calls == []

    def test_bad_arguments_are_refused(self):
        execute = Execute()
        args = {**KPI_ARGS, "period": "2026-Q1'; DROP TABLE orders; --"}
        reply = crewai_mas.guarded_call("sales_analyst", "calculate_kpis", args, Session(ask=Person()), execute)
        assert problem_of(reply) == guardrails.check_tool_call("sales_analyst", "calculate_kpis", args)
        assert execute.calls == []

    def test_success_goes_to_done_with_server_period(self):
        session = Session(ask=Person())
        crewai_mas.guarded_call("sales_analyst", "calculate_kpis", KPI_ARGS, session, Execute())
        assert session.done == [{"tool": "calculate_kpis", "period": "2026-Q1"}]

    def test_server_error_is_passed_but_not_done(self):
        session = Session(ask=Person())
        error = envelope.error("Немає даних за період")
        reply = crewai_mas.guarded_call("sales_analyst", "calculate_kpis", KPI_ARGS, session, Execute(error))
        assert reply == error
        assert session.done == []

    def test_empty_metric_is_hidden_from_model(self):
        session = Session(ask=Person())
        empty = envelope.ok({**KPI_DATA, "total": None})
        reply = crewai_mas.guarded_call("sales_analyst", "calculate_kpis", KPI_ARGS, session, Execute(empty))
        assert problem_of(reply) == guardrails.check_kpi_result(empty)
        assert session.done == []


class TestGuardedCallExport:
    """Крок 7а. guarded_call, п. 2: правило А → файл уже є → людина → інструмент."""

    def export(self, session, execute):
        return crewai_mas.guarded_call("report_reviewer", "export_dashboard", EXPORT_ARGS, session, execute)

    def test_without_checks_is_refused_without_question(self):
        person, execute = Person(), Execute(EXPORT_OK)
        reply = self.export(Session(ask=person), execute)
        assert problem_of(reply) == guardrails.check_export_ready([], "2026-Q1")
        assert person.shown == []
        assert execute.calls == []

    def test_existing_file_is_refused_without_question(self, export_folder):
        (export_folder / "q1_sales.csv").write_text("date", encoding="utf-8")
        person, execute = Person(), Execute(EXPORT_OK)
        reply = self.export(Session(ask=person, done=[*CHECKED_Q1]), execute)
        assert problem_of(reply) == validation.export_exists_error("q1_sales.csv")
        assert person.shown == []
        assert execute.calls == []

    def test_yes_runs_export(self):
        person, execute = Person("так"), Execute(EXPORT_OK)
        session = Session(ask=person, done=[*CHECKED_Q1])
        assert self.export(session, execute) == EXPORT_OK
        assert person.shown == [hitl.describe(hitl.export_request(EXPORT_ARGS, CHECKED_Q1))]
        assert execute.calls == [EXPORT_ARGS]
        assert session.done[-1] == {"tool": "export_dashboard", "period": "2026-Q1"}
        assert session.export_rejected is False

    def test_no_stops_export(self):
        execute = Execute(EXPORT_OK)
        session = Session(ask=Person("ні"), done=[*CHECKED_Q1])
        assert problem_of(self.export(session, execute)) == hitl.REJECTED
        assert execute.calls == []
        assert session.export_rejected is True
        assert session.done == CHECKED_Q1

    def test_no_is_final(self):
        # Друга спроба після «ні»: людину вже не питаємо (знахідка живого прогону LangGraph, 5в).
        person, execute = Person("ні"), Execute(EXPORT_OK)
        session = Session(ask=person, done=[*CHECKED_Q1])
        self.export(session, execute)
        assert problem_of(self.export(session, execute)) == hitl.REJECTED
        assert len(person.shown) == 1
        assert execute.calls == []

    def test_rejected_export_does_not_block_other_tools(self):
        session = Session(ask=Person(), export_rejected=True)
        reply = crewai_mas.guarded_call("sales_analyst", "calculate_kpis", KPI_ARGS, session, Execute())
        assert reply == KPI_OK


class InnerTool(BaseTool):
    """Інструмент CrewAI замість MCP: повертає KPI_OK і рахує виклики."""

    name: str = "calculate_kpis"
    description: str = "Показники"
    calls: list[Any]

    def _run(self, period: str, metric: str, group_by: str) -> str:
        self.calls.append((period, metric, group_by))
        return KPI_OK


class TestGuardedTool:
    """Крок 7а. GuardedTool — склейка: CrewAI кличе run, а всередині працює guarded_call."""

    def make(self, agent: str, session: Session) -> tuple[GuardedTool, InnerTool]:
        inner = InnerTool(calls=[])
        tool = GuardedTool(
            name=inner.name,
            description=inner.description,
            args_schema=inner.args_schema,
            agent_name=agent,
            session=session,
            inner=inner,
        )
        return tool, inner

    def test_call_reaches_inner_tool_and_shared_session(self):
        session = Session(ask=Person())
        tool, inner = self.make("sales_analyst", session)
        assert tool.session is session
        assert tool.run(**KPI_ARGS) == KPI_OK
        assert inner.calls == [("2026-q1", "revenue", "none")]
        assert session.done == [{"tool": "calculate_kpis", "period": "2026-Q1"}]

    def test_foreign_agent_gets_our_reason(self):
        tool, inner = self.make("data_loader", Session(ask=Person()))
        assert "не дозволений" in problem_of(tool.run(**KPI_ARGS))
        assert inner.calls == []


# ============================ Крок 7б ============================


class McpTool(BaseTool):
    """Інструмент, як його віддає CrewAI з MCP: довге name, справжнє імʼя — в original_tool_name."""

    original_tool_name: str
    reply: str = KPI_OK

    def _run(self, period: str, metric: str = "", group_by: str = "") -> str:
        return self.reply


def mcp_tools() -> list[BaseTool]:
    names = ["load_sales_data", "calculate_kpis", "detect_sales_anomalies", "export_dashboard"]
    return [McpTool(name=f"c_python_exe_{name}", description=f"Опис {name}", original_tool_name=name) for name in names]


class ScriptedLLM(BaseLLM):
    """Модель-заглушка: віддає заготовлені відповіді по порядку й перевіряє, хто саме питає."""

    script: list[tuple[str, str]]

    def call(self, messages, *args, **kwargs):
        role, reply = self.script.pop(0)
        text = messages if isinstance(messages, str) else " ".join(str(m["content"]) for m in messages)
        assert f"You are {role}." in text
        return reply

    def supports_function_calling(self) -> bool:
        return False


def scripted(*script: tuple[str, str]) -> ScriptedLLM:
    return ScriptedLLM(model="scripted", script=list(script))


class TestGuardedTools:
    """Крок 7б. guarded_tools(agent, tools, session) — дозволені інструменти в обгортках."""

    @pytest.mark.parametrize("agent", list(prompts.AGENT_PROMPTS))
    def test_only_allowed_tools_with_real_names(self, agent):
        tools = crewai_mas.guarded_tools(agent, mcp_tools(), Session(ask=Person()))
        assert {tool.name for tool in tools} == permissions.TOOL_PERMISSIONS[agent]
        assert all(isinstance(tool, GuardedTool) for tool in tools)

    def test_wrapper_keeps_tool_details_and_session(self):
        session, tools = Session(ask=Person()), mcp_tools()
        [tool] = crewai_mas.guarded_tools("sales_analyst", tools, session)
        assert tool.agent_name == "sales_analyst"
        assert tool.session is session
        assert tool.inner is tools[1]
        assert "Опис calculate_kpis" in tool.description
        assert list(tool.args_schema.model_fields) == ["period", "metric", "group_by"]


class TestMakeAgent:
    """Крок 7б. make_agent(name, tools, session, llm) -> Agent."""

    def test_fields(self):
        agent = crewai_mas.make_agent("sales_analyst", mcp_tools(), Session(ask=Person()), scripted())
        assert agent.role == "sales_analyst"
        assert agent.goal == prompts.CREW_GOALS["sales_analyst"]
        assert agent.backstory == prompts.AGENT_PROMPTS["sales_analyst"].format(today=config.today())
        assert [tool.name for tool in agent.tools] == ["calculate_kpis"]
        assert agent.allow_delegation is False
        # Agent мовчки ігнорує невідомі імена параметрів, тож перевіряємо, що поле справді задано.
        assert "allow_delegation" in agent.model_fields_set


class TestBuildCrew:
    """Крок 7б. build_crew(tools, session, llm, detail) -> Crew."""

    @pytest.fixture(autouse=True)
    def storage(self, monkeypatch, tmp_path):
        monkeypatch.setenv("CREWAI_STORAGE_DIR", str(tmp_path / "crew"))

    def test_team(self):
        crew = crewai_mas.build_crew(mcp_tools(), Session(ask=Person()), scripted(), "short")
        assert crew.process == Process.hierarchical
        assert [agent.role for agent in crew.agents] == list(prompts.AGENT_PROMPTS)

    def test_manager(self):
        manager = crewai_mas.build_crew(mcp_tools(), Session(ask=Person()), scripted(), "detailed").manager_agent
        assert manager.role == "supervisor"
        assert manager.goal == prompts.CREW_GOALS["supervisor"]
        assert prompts.DETAIL_LEVELS["detailed"] in manager.backstory
        assert str(config.today()) in manager.backstory
        assert manager.allow_delegation is True
        assert manager.max_iter == crewai_mas.MANAGER_MAX_ITER
        assert not manager.tools

    def test_task_has_no_fixed_agent(self):
        [task] = crewai_mas.build_crew(mcp_tools(), Session(ask=Person()), scripted(), "short").tasks
        assert task.agent is None
        assert task.description == prompts.CREW_TASK
        assert task.expected_output == prompts.CREW_EXPECTED_OUTPUT

    def test_manager_delegates_and_tool_goes_through_guard(self):
        # Увесь шлях справжнім Crew: менеджер → аналітик → інструмент → аналітик → менеджер.
        order = {"task": "Виручка за 2026-Q1", "context": "немає", "coworker": "sales_analyst"}
        llm = scripted(
            ("supervisor", f"Thought: a\nAction: delegate_work_to_coworker\nAction Input: {json.dumps(order)}"),
            ("sales_analyst", f"Thought: b\nAction: calculate_kpis\nAction Input: {json.dumps(KPI_ARGS)}"),
            ("sales_analyst", "Thought: c\nFinal Answer: виручка 2026-Q1: 55358959.5"),
            ("supervisor", "Thought: d\nFinal Answer: Виручка — 55358959.5"),
        )
        session = Session(ask=Person())
        crew = crewai_mas.build_crew(mcp_tools(), session, llm, "short")
        result = crew.kickoff(inputs={"history": "", "question": "Виручка за Q1?"})
        assert result.raw == "Виручка — 55358959.5"
        assert session.done == [{"tool": "calculate_kpis", "period": "2026-Q1"}]
        assert llm.script == []
