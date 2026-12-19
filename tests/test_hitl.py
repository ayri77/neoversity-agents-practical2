"""Тести Human-in-the-Loop (крок 5): запит на підтвердження експорту й розбір відповіді людини."""

from __future__ import annotations

import pytest

from sales_mas import hitl

ARGS = {"report_name": "sales_2026-q1", "format": "csv", "period": "2026-Q1"}
CHECKED_Q1 = [
    {"tool": "detect_sales_anomalies", "period": "2026-Q1"},
    {"tool": "calculate_kpis", "period": "2026-Q1"},
    {"tool": "calculate_kpis", "period": "2026-Q1"},
    {"tool": "calculate_kpis", "period": "2025-Q4"},
    {"tool": "load_sales_data", "period": "2025-Q4"},
]


@pytest.fixture
def export_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("EXPORT_DIR", str(tmp_path))
    return tmp_path


class TestExportRequest:
    """Крок 5а. export_request(args, done) -> dict — дані для interrupt()."""

    def test_full_request(self, export_dir):
        assert hitl.export_request(ARGS, CHECKED_Q1) == {
            "tool": "export_dashboard",
            "period": "2026-Q1",
            "format": "csv",
            "report_name": "sales_2026-q1",
            "path": str(export_dir / "sales_2026-q1.csv"),
            "checks": ["calculate_kpis", "detect_sales_anomalies"],
        }

    def test_values_are_normalized(self, export_dir):
        args = {"report_name": " Sales_Q1 ", "format": "JSON", "period": " 2026-q1 "}
        request = hitl.export_request(args, CHECKED_Q1)
        assert request["period"] == "2026-Q1"
        assert request["format"] == "json"
        assert request["report_name"] == "sales_q1"
        assert request["path"] == str(export_dir / "sales_q1.json")

    def test_checks_only_for_this_period(self, export_dir):
        args = {**ARGS, "period": "2025-Q4"}
        assert hitl.export_request(args, CHECKED_Q1)["checks"] == ["calculate_kpis"]

    def test_month_is_not_its_quarter(self, export_dir):
        args = {**ARGS, "period": "2026-03"}
        assert hitl.export_request(args, CHECKED_Q1)["checks"] == []

    def test_only_prerequisites_are_checks(self, export_dir):
        # Живий прогін 19.12: після першого експорту в «перевірках» зʼявився сам export_dashboard.
        done = [
            *CHECKED_Q1,
            {"tool": "export_dashboard", "period": "2026-Q1"},
            {"tool": "load_sales_data", "period": "2026-Q1"},
        ]
        assert hitl.export_request(ARGS, done)["checks"] == ["calculate_kpis", "detect_sales_anomalies"]

    def test_no_checks(self, export_dir):
        assert hitl.export_request(ARGS, [])["checks"] == []

    def test_done_is_not_changed(self, export_dir):
        done = [dict(call) for call in CHECKED_Q1]
        hitl.export_request(ARGS, done)
        assert done == CHECKED_Q1


def request(checks=("calculate_kpis", "detect_sales_anomalies")):
    return {
        "tool": "export_dashboard",
        "period": "2026-Q1",
        "format": "csv",
        "report_name": "sales_2026-q1",
        "path": "exports/sales_2026-q1.csv",
        "checks": list(checks),
    }


class TestDescribe:
    """Крок 5а. describe(request) -> str — текст запиту для терміналу."""

    def test_exact_text(self):
        assert hitl.describe(request()) == (
            "Підтвердіть експорт dashboard:\n"
            "  період: 2026-Q1\n"
            "  файл: exports/sales_2026-q1.csv\n"
            "  перевірки за період: calculate_kpis, detect_sales_anomalies\n"
            "Експортувати? (так/ні)"
        )

    def test_one_check(self):
        assert "  перевірки за період: calculate_kpis\n" in hitl.describe(request(["calculate_kpis"]))

    def test_describes_what_export_request_built(self, export_dir):
        text = hitl.describe(hitl.export_request(ARGS, CHECKED_Q1))
        assert f"  файл: {export_dir / 'sales_2026-q1.csv'}\n" in text


class TestIsApproved:
    """Крок 5а. is_approved(answer) -> bool — згода лише явна."""

    @pytest.mark.parametrize("answer", ["так", "Так", " ТАК ", "т", "yes", "Y"])
    def test_approval(self, answer):
        assert hitl.is_approved(answer) is True

    @pytest.mark.parametrize("answer", ["ні", "no", "n", "", "   ", "так, але без Києва", "давай", "+"])
    def test_anything_else_is_rejection(self, answer):
        assert hitl.is_approved(answer) is False
