"""Контракт allowlist агентів (крок 3.1): чисті функції без LangChain.

Ту саму таблицю використають граф LangGraph (крок 3), tool guardrail (крок 4) і CrewAI (крок 7).

TOOL_PERMISSIONS: dict[str, frozenset[str]] — агент → назви інструментів, які йому дозволено.
is_allowed(agent, tool) -> bool — чи можна агенту викликати інструмент; невідомий агент — False
    (guardrail під час роботи: що не дозволено явно, те заборонено).
tools_for(agent, tools) -> list — інструменти агента з повного списку (об'єкти з атрибутом .name),
    у порядку списку. Невідомий агент — ValueError; дозволений інструмент, якого немає у списку, —
    ValueError із його назвою (сервер перейменував інструмент — агент не має мовчки його втратити).
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest

from sales_mas import permissions

# ================================ Помічники ================================

AGENTS = {"supervisor", "data_loader", "sales_analyst", "anomaly_detector", "report_reviewer"}


MCP_TOOLS = ["load_sales_data", "calculate_kpis", "detect_sales_anomalies", "export_dashboard"]


ALL_NAMES = [*MCP_TOOLS, "format_numbers"]


def make_tools(names):
    return [SimpleNamespace(name=n) for n in names]


class TestPermissionTable:
    """Крок 3.1. Таблиця дозволів відповідає рішенням кроку 3 (docs/plan.md)."""

    def test_every_agent_of_variant_has_entry(self):
        assert set(permissions.TOOL_PERMISSIONS) == AGENTS

    def test_supervisor_has_no_data_tools(self):
        assert permissions.TOOL_PERMISSIONS["supervisor"] == {"format_numbers"}

    def test_only_reviewer_may_export(self):
        owners = {a for a, tools in permissions.TOOL_PERMISSIONS.items() if "export_dashboard" in tools}
        assert owners == {"report_reviewer"}

    @pytest.mark.parametrize(
        ("agent", "expected"),
        [
            ("data_loader", {"load_sales_data"}),
            ("sales_analyst", {"calculate_kpis"}),
            ("anomaly_detector", {"detect_sales_anomalies"}),
            ("report_reviewer", set(MCP_TOOLS)),
        ],
    )
    def test_worker_permissions(self, agent, expected):
        assert permissions.TOOL_PERMISSIONS[agent] == expected

    def test_every_server_tool_has_an_owner(self):
        owned = set().union(*permissions.TOOL_PERMISSIONS.values())
        assert set(MCP_TOOLS) <= owned

    def test_permissions_cannot_be_changed_at_runtime(self):
        # frozenset: агент не може «дописати собі» інструмент у робочому процесі
        for tools in permissions.TOOL_PERMISSIONS.values():
            assert isinstance(tools, frozenset)


class TestIsAllowed:
    """Крок 3.1. is_allowed — перевірка одного виклику: незнайоме імʼя — «ні», без винятку."""

    @pytest.mark.parametrize(
        ("agent", "tool", "expected"),
        [
            ("report_reviewer", "export_dashboard", True),
            ("supervisor", "export_dashboard", False),
            ("supervisor", "calculate_kpis", False),
            ("sales_analyst", "calculate_kpis", True),
            ("sales_analyst", "export_dashboard", False),
            ("data_loader", "format_numbers", False),
        ],
    )
    def test_is_allowed(self, agent, tool, expected):
        assert permissions.is_allowed(agent, tool) is expected

    # Під час роботи імʼя може прийти ззовні: заборонити й працювати далі, а не валити граф
    @pytest.mark.parametrize("agent", ["hacker", "", "Supervisor"])
    def test_unknown_agent_is_denied(self, agent):
        assert permissions.is_allowed(agent, "load_sales_data") is False

    def test_unknown_tool_is_denied(self):
        assert permissions.is_allowed("report_reviewer", "drop_table") is False


class TestToolsFor:
    """Крок 3.1. tools_for — набір інструментів для побудови агента: описка чи нестача — ValueError."""

    def test_tools_for_keeps_only_allowed(self):
        got = permissions.tools_for("report_reviewer", make_tools(ALL_NAMES))
        assert [t.name for t in got] == MCP_TOOLS

    def test_tools_for_keeps_order_of_list(self):
        names = ["export_dashboard", "format_numbers", "load_sales_data", "calculate_kpis"]
        names += ["detect_sales_anomalies"]
        got = permissions.tools_for("report_reviewer", make_tools(names))
        assert [t.name for t in got] == [n for n in names if n != "format_numbers"]

    def test_tools_for_returns_same_objects(self):
        tools = make_tools(ALL_NAMES)
        (got,) = permissions.tools_for("sales_analyst", tools)
        assert got is tools[1]

    def test_tools_for_supervisor_gets_local_tool(self):
        got = permissions.tools_for("supervisor", make_tools(ALL_NAMES))
        assert [t.name for t in got] == ["format_numbers"]

    def test_tools_for_typo_in_agent_name_raises(self):
        # Імена агентів пише наш код під час збирання графа: незнайоме імʼя — це описка, падаємо одразу
        with pytest.raises(ValueError, match="sales_analist"):
            permissions.tools_for("sales_analist", make_tools(ALL_NAMES))

    def test_tools_for_missing_tool_raises_with_its_name(self):
        names = [n for n in ALL_NAMES if n != "detect_sales_anomalies"]
        with pytest.raises(ValueError, match="detect_sales_anomalies"):
            permissions.tools_for("report_reviewer", make_tools(names))

    def test_tools_for_missing_tool_of_other_agent_is_fine(self):
        # Відсутність чужого інструмента цього агента не стосується
        got = permissions.tools_for("sales_analyst", make_tools(["calculate_kpis"]))
        assert [t.name for t in got] == ["calculate_kpis"]
