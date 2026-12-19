"""Тести CrewAI-версії (крок 7). Моделі не викликаються, MCP-сервер не запускається."""

from __future__ import annotations

import json
from typing import Any

import pytest
from crewai.tools import BaseTool

import crewai_mas
import envelope
import guardrails
import hitl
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
