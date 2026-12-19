"""Тести validation.py: спільні перевірки не розходяться з формулами сервера.

Самі перевірки (період, назви, назва звіту) покривають тести інструментів у test_mcp_server.py
і тести guardrails у test_guardrails.py.
"""

from __future__ import annotations

import mcp_server
from sales_mas import validation


class TestNamesMatchServer:
    """Назви у validation і ключі формул у mcp_server — один перелік, в одному порядку."""

    def test_metric_names(self):
        assert tuple(mcp_server.METRICS) == validation.METRIC_NAMES

    def test_group_by_names(self):
        assert tuple(mcp_server.GROUP_EXPR) == validation.GROUP_BY_NAMES

    def test_anomaly_metrics_have_formulas(self):
        assert set(validation.ANOMALY_METRICS) <= set(validation.METRIC_NAMES)
