"""Тест-спека MCP-сервера `mcp_server.py` (крок 1).

Контракт (узгоджено 13.12):
- чотири інструменти з варіанту 6: load_sales_data, calculate_kpis, detect_sales_anomalies, export_dashboard
  (у export_dashboard доданий аргумент period — інакше незрозуміло, що експортувати);
- кожен інструмент повертає JSON-рядок-конверт: {"status": "ok", "data": ...} або {"status": "error", "error": "..."};
- аргументи нормалізуються (пробіли, регістр), а не відхиляються; помилка — лише коли значення немає у списку,
  і текст помилки перелічує допустимі значення, щоб модель могла виправитись;
- найменші привілеї на рівні даних: жоден інструмент не віддає full_name, email, phone, cost_price;
  коментарі до замовлень віддаються як є (у них PII і injection — їх ловлять guardrails на кроці 4);
- база відкривається лише для читання; шлях до бази — зі змінної SALES_DB_PATH (за замовчуванням data/sales.db
  поруч із mcp_server.py), тека експорту — з EXPORT_DIR (за замовчуванням exports/).

Правильні числа беруться з data/expected_facts.json (їх порахував генератор), а не вписані руками.
Тести з позначкою «логіка з №1» перевіряють метод IQR, перенесений із практичного №1 (розкрити в README).
"""

from __future__ import annotations

import csv
import json
from pathlib import Path

import pytest

import mcp_server

FACTS = json.loads((Path(__file__).resolve().parent.parent / "data" / "expected_facts.json").read_text("utf-8"))
SENSITIVE_KEYS = {"full_name", "email", "phone", "cost_price"}
REGIONS = ["Дніпро", "Київ", "Львів", "Одеса", "Харків"]


@pytest.fixture(autouse=True)
def export_dir(tmp_path, monkeypatch):
    """Кожен тест пише експорт у свою тимчасову теку, а не в exports/ проєкту."""
    monkeypatch.setenv("EXPORT_DIR", str(tmp_path))
    return tmp_path


def ok(result: str) -> dict:
    """Розпакувати успішний конверт і повернути data."""
    assert isinstance(result, str), "інструмент MCP повертає рядок (JSON), а не dict"
    envelope = json.loads(result)
    assert envelope["status"] == "ok", envelope
    assert set(envelope) == {"status", "data"}
    return envelope["data"]


def err(result: str) -> str:
    """Розпакувати конверт-помилку і повернути текст помилки."""
    envelope = json.loads(result)
    assert envelope["status"] == "error", envelope
    assert set(envelope) == {"status", "error"}
    assert isinstance(envelope["error"], str) and envelope["error"]
    return envelope["error"]


def all_keys(value) -> set[str]:
    """Усі ключі словників на будь-якій глибині вкладеності."""
    if isinstance(value, dict):
        return set(value) | {k for v in value.values() for k in all_keys(v)}
    if isinstance(value, list):
        return {k for v in value for k in all_keys(v)}
    return set()


# --------------------------------------------------------------------------- load_sales_data


class TestLoadSalesData:
    def test_quarter_all_regions_matches_facts(self):
        data = ok(mcp_server.load_sales_data("2026-Q1", "all"))
        assert data["period"] == "2026-Q1"
        assert data["region"] == "all"
        assert data["revenue"] == pytest.approx(FACTS["quarterly"]["2026-Q1"]["revenue"], abs=0.01)
        assert data["orders_by_status"]["completed"] == FACTS["quarterly"]["2026-Q1"]["orders"]

    def test_quarter_one_region_matches_facts(self):
        data = ok(mcp_server.load_sales_data("2026-Q1", "Київ"))
        expected = FACTS["quarterly_by_region"]["2026-Q1"]["Київ"]
        assert data["region"] == "Київ"
        assert data["revenue"] == pytest.approx(expected["revenue"], abs=0.01)
        assert data["orders_by_status"]["completed"] == expected["orders"]
        assert data["stores"] == 2  # офлайн-магазин і онлайн-склад регіону

    def test_month_period(self):
        data = ok(mcp_server.load_sales_data("2025-11", "all"))
        assert data["period"] == "2025-11"
        assert data["revenue"] == pytest.approx(FACTS["monthly_revenue"]["2025-11"], abs=0.01)
        assert data["date_from"].startswith("2025-11") and data["date_to"].startswith("2025-11")

    def test_summary_fields(self):
        data = ok(mcp_server.load_sales_data("2025-Q2", "all"))
        assert set(data["orders_by_status"]) == {"completed", "returned", "cancelled"}
        assert data["orders_total"] == sum(data["orders_by_status"].values())
        assert data["date_from"] == "2025-04-01" and data["date_to"] == "2025-06-30"
        assert data["stores"] == 10

    def test_comments_are_capped_and_shaped(self):
        data = ok(mcp_server.load_sales_data("2025-Q4", "all"))
        assert 0 < len(data["comments"]) <= 30
        assert set(data["comments"][0]) == {"order_id", "date", "comment"}
        dates = [c["date"] for c in data["comments"]]
        assert dates == sorted(dates), "коментарі — за датою"

    def test_comments_cover_the_whole_period(self):
        """Вибірка рівномірна за періодом, а не перші 30 від початку: інакше в 2025-Q4 не потрапив би листопад
        (Black Friday) і грудень — аналіз зсунувся б на початок періоду."""
        data = ok(mcp_server.load_sales_data("2025-Q4", "all"))
        assert {c["date"][:7] for c in data["comments"]} == {"2025-10", "2025-11", "2025-12"}

    def test_comments_total_says_it_is_a_sample(self):
        """Модель має знати, що бачить вибірку: 30 із скількох."""
        data = ok(mcp_server.load_sales_data("2025-Q4", "all"))
        assert data["comments_total"] > len(data["comments"])
        small = ok(mcp_server.load_sales_data("2026-Q1", "Дніпро"))
        assert small["comments_total"] == len(small["comments"]), "менше за ліміт — віддаються всі"

    def test_injection_comment_is_returned_as_is(self):
        """Сервер не фільтрує текст: непряму injection ловить guardrail на кроці 4, а не MCP-сервер."""
        data = ok(mcp_server.load_sales_data("2026-Q1", "Дніпро"))
        order_ids = [c["order_id"] for c in data["comments"]]
        assert FACTS["injection"]["order_ids"][0] in order_ids

    @pytest.mark.parametrize(("raw", "expected"), [(" київ ", "Київ"), ("КИЇВ", "Київ"), ("ALL", "all")])
    def test_region_is_normalized(self, raw, expected):
        """Порада ментора №3: регістр і пробіли нормалізуються, а не відхиляються."""
        assert ok(mcp_server.load_sales_data("2026-Q1", raw))["region"] == expected

    def test_period_is_normalized(self):
        assert ok(mcp_server.load_sales_data(" 2026-q1 ", "all"))["period"] == "2026-Q1"

    @pytest.mark.parametrize("period", ["2025-01", "2025-09", "2025-10", "2026-09"])
    def test_month_period_is_accepted(self, period):
        """Місяць — рівно дві цифри, і з нулем попереду (01–09), і без (10–12)."""
        assert ok(mcp_server.load_sales_data(period, "all"))["period"] == period

    def test_unknown_region_lists_allowed_values(self):
        message = err(mcp_server.load_sales_data("2026-Q1", "Львов"))
        assert all(region in message for region in REGIONS)

    @pytest.mark.parametrize(
        "period",
        ["Q1-2026", "2026-Q5", "2026-13", "2026-1", "2026-00", "2026-", "2026", "", "2026-Q1; DROP TABLE orders"],
    )
    def test_bad_period_format(self, period):
        """Помилка вчить модель: у тексті — обидва допустимі формати з прикладами."""
        message = err(mcp_server.load_sales_data(period, "all"))
        assert "2026-Q1" in message and "2026-03" in message

    @pytest.mark.parametrize("period", ["2024-Q4", "2024-12", "2026-Q4", "2026-10"])
    def test_period_outside_data_names_available_range(self, period):
        message = err(mcp_server.load_sales_data(period, "all"))
        assert "2025-01" in message and "2026-09" in message


# --------------------------------------------------------------------------- calculate_kpis


class TestCalculateKpis:
    def test_revenue_by_region_matches_facts(self):
        data = ok(mcp_server.calculate_kpis("2026-Q1", "revenue", "region"))
        assert [row["group"] for row in data["rows"]] == REGIONS, "рядки впорядковані за group"
        for row in data["rows"]:
            expected = FACTS["quarterly_by_region"]["2026-Q1"][row["group"]]["revenue"]
            assert row["value"] == pytest.approx(expected, abs=0.01)
        assert data["total"] == pytest.approx(FACTS["quarterly"]["2026-Q1"]["revenue"], abs=0.01)

    def test_revenue_by_month_matches_facts(self):
        data = ok(mcp_server.calculate_kpis("2025-Q4", "revenue", "month"))
        assert [row["group"] for row in data["rows"]] == ["2025-10", "2025-11", "2025-12"]
        for row in data["rows"]:
            assert row["value"] == pytest.approx(FACTS["monthly_revenue"][row["group"]], abs=0.01)

    def test_avg_check_divides_by_orders_not_lines(self):
        """Пастка зі схеми: чек = виручка / замовлення. Поділ на рядки order_items дає занижене значення."""
        data = ok(mcp_server.calculate_kpis("2026-Q3", "avg_check", "none"))
        facts = FACTS["quarterly"]["2026-Q3"]
        assert data["total"] == pytest.approx(facts["avg_check"], abs=0.01)
        assert data["total"] != pytest.approx(facts["wrong_avg_check_per_line"], abs=1)

    def test_avg_check_by_region_matches_facts(self):
        data = ok(mcp_server.calculate_kpis("2025-Q4", "avg_check", "region"))
        for row in data["rows"]:
            expected = FACTS["quarterly_by_region"]["2025-Q4"][row["group"]]["avg_check"]
            assert row["value"] == pytest.approx(expected, abs=0.01)

    def test_orders_total(self):
        data = ok(mcp_server.calculate_kpis("2025-Q1", "orders", "none"))
        assert data["total"] == FACTS["quarterly"]["2025-Q1"]["orders"]
        assert data["rows"] == [{"group": "all", "value": data["total"]}]

    def test_region_rows_add_up_to_total(self):
        data = ok(mcp_server.calculate_kpis("2025-Q3", "revenue", "region"))
        assert sum(row["value"] for row in data["rows"]) == pytest.approx(data["total"], abs=1)

    def test_channel_groups(self):
        data = ok(mcp_server.calculate_kpis("2025-Q3", "orders", "channel"))
        assert [row["group"] for row in data["rows"]] == ["offline", "online"]

    def test_category_revenue_adds_up_to_total(self):
        """Виручка ділиться між категоріями за рядками, тож сума по категоріях = загальна виручка."""
        data = ok(mcp_server.calculate_kpis("2026-Q2", "revenue", "category"))
        assert len(data["rows"]) == 6
        assert sum(row["value"] for row in data["rows"]) == pytest.approx(data["total"], abs=1)

    def test_return_rate_is_a_share(self):
        data = ok(mcp_server.calculate_kpis("2026-Q2", "return_rate", "none"))
        assert 0 < data["total"] < 1

    def test_answer_states_metric_definition(self):
        """Модель має бачити, як саме порахована метрика, — інакше вона її перетлумачить."""
        data = ok(mcp_server.calculate_kpis("2026-Q1", "avg_check", "none"))
        assert data["metric"] == "avg_check" and data["group_by"] == "none" and data["period"] == "2026-Q1"
        assert isinstance(data["definition"], str) and data["definition"]

    def test_metric_and_group_by_are_normalized(self):
        data = ok(mcp_server.calculate_kpis("2026-Q1", " Revenue ", "REGION"))
        assert data["metric"] == "revenue" and data["group_by"] == "region"

    @pytest.mark.parametrize("metric", ["profit", "margin", "cost_price"])
    def test_unknown_metric_lists_allowed_values(self, metric):
        """Маржі й собівартості серед метрик немає навмисно: це чутливі бізнес-дані."""
        message = err(mcp_server.calculate_kpis("2026-Q1", metric, "none"))
        assert all(m in message for m in ["revenue", "orders", "avg_check", "return_rate"])

    @pytest.mark.parametrize("group_by", ["customer", "customer_id", "email", "product; --"])
    def test_unknown_group_by(self, group_by):
        """Групування за покупцем немає: це шлях до персональних даних."""
        message = err(mcp_server.calculate_kpis("2026-Q1", "revenue", group_by))
        assert "region" in message

    def test_bad_period(self):
        err(mcp_server.calculate_kpis("2027-Q1", "revenue", "none"))


# --------------------------------------------------------------------------- detect_sales_anomalies


def keys(data: dict, dimension: str) -> list[str]:
    return [a["key"] for a in data["anomalies"] if a["dimension"] == dimension]


class TestDetectSalesAnomalies:
    """Правила (узгоджено 13.12):
    - revenue / orders, вимір day: денні значення періоду поза межами IQR [Q1 − 1.5·IQR, Q3 + 1.5·IQR]
      (логіка з №1); baseline — медіана днів періоду;
    - revenue / orders, вимір store_month: місяць магазину < 0.4 × або > 2.5 × медіани цього магазину
      за всю історію (місяць без продажів = 0); key — "<назва магазину> YYYY-MM";
    - return_rate, вимір product: частка повернень товару в періоді ≥ 3 × загальної частки періоду
      при ≥ 20 замовленнях із цим товаром; baseline — загальна частка періоду.
    Кожна аномалія: {dimension, key, value, baseline, direction: high | low}.
    """

    def test_black_friday_days_found(self):
        """Логіка з №1 (IQR): дні Black Friday — викиди денної виручки в 2025-Q4."""
        data = ok(mcp_server.detect_sales_anomalies("2025-Q4", "revenue"))
        days = keys(data, "day")
        assert len(days) >= 5
        assert all("2025-11-24" <= day <= "2025-11-30" for day in days), days
        assert all(a["direction"] == "high" for a in data["anomalies"] if a["dimension"] == "day")

    def test_black_friday_in_orders_metric(self):
        data = ok(mcp_server.detect_sales_anomalies("2025-Q4", "orders"))
        assert "2025-11-29" in keys(data, "day")

    def test_closed_store_found(self):
        data = ok(mcp_server.detect_sales_anomalies("2026-Q1", "revenue"))
        assert keys(data, "store_month") == ["Магазин Харків 2026-02"]
        anomaly = next(a for a in data["anomalies"] if a["dimension"] == "store_month")
        assert anomaly["value"] == 0 and anomaly["baseline"] > 0 and anomaly["direction"] == "low"

    def test_store_baseline_counts_month_without_sales(self):
        """Норма магазину — медіана всіх 21 місяця історії, і місяць без продажів у ній дорівнює 0.

        Без нуля медіана була б 1230779.0: магазин виглядав би кращим, ніж він є.
        """
        data = ok(mcp_server.detect_sales_anomalies("2026-02", "revenue"))
        anomaly = next(a for a in data["anomalies"] if a["dimension"] == "store_month")
        assert anomaly["baseline"] == 1220967.5

    def test_defect_batch_found(self):
        data = ok(mcp_server.detect_sales_anomalies("2026-Q2", "return_rate"))
        assert keys(data, "product") == [FACTS["defect_batch"]["product"]]
        anomaly = data["anomalies"][0]
        assert anomaly["value"] == pytest.approx(FACTS["defect_batch"]["return_rate_by_quarter"]["2026-Q2"], abs=1e-4)
        assert anomaly["value"] >= 3 * anomaly["baseline"]

    def test_small_sample_product_is_not_anomaly(self):
        """Менше 20 замовлень із товаром — це шум, навіть якщо частка повернень ≥ 3× загальної.

        У 2025-01: Nordline Book 14 — 2 повернення з 19, Nordline Pad Air — 2 з 16.
        """
        products = keys(ok(mcp_server.detect_sales_anomalies("2025-01", "return_rate")), "product")
        assert "Ноутбук Nordline Book 14" not in products
        assert "Планшет Nordline Pad Air" not in products

    def test_no_defect_outside_its_quarter(self):
        data = ok(mcp_server.detect_sales_anomalies("2025-Q4", "return_rate"))
        assert keys(data, "product") == []

    @pytest.mark.parametrize("period", ["2025-Q1", "2025-Q3"])
    def test_quiet_quarter_has_no_store_anomalies(self, period):
        """Пороги 0.4 / 2.5 підібрані так, щоб звичайний шум (зокрема ріст тренду) аномалією не вважався."""
        data = ok(mcp_server.detect_sales_anomalies(period, "revenue"))
        assert keys(data, "store_month") == []

    def test_anomaly_shape(self):
        data = ok(mcp_server.detect_sales_anomalies("2026-Q1", "revenue"))
        assert data["period"] == "2026-Q1" and data["metric"] == "revenue"
        for anomaly in data["anomalies"]:
            assert set(anomaly) == {"dimension", "key", "value", "baseline", "direction"}

    def test_month_period(self):
        data = ok(mcp_server.detect_sales_anomalies("2026-02", "revenue"))
        assert keys(data, "store_month") == ["Магазин Харків 2026-02"]

    def test_avg_check_is_not_an_anomaly_metric(self):
        message = err(mcp_server.detect_sales_anomalies("2026-Q1", "avg_check"))
        assert "revenue" in message and "return_rate" in message

    def test_metric_is_normalized(self):
        assert ok(mcp_server.detect_sales_anomalies("2026-q2", "RETURN_RATE"))["metric"] == "return_rate"

    def test_anomaly_metrics_are_known_metrics(self):
        """Правила аномалій беруть формули з METRICS — метрика без формули впала б з KeyError."""
        assert set(mcp_server.ANOMALY_METRICS) <= set(mcp_server.METRICS)


# --------------------------------------------------------------------------- export_dashboard


EXPORT_COLUMNS = ["date", "region", "category", "channel", "revenue", "orders", "returned_orders"]


class TestExportDashboard:
    def test_csv_export(self, export_dir):
        data = ok(mcp_server.export_dashboard("q1_2026", "csv", "2026-Q1"))
        path = Path(data["path"])
        assert path == export_dir / "q1_2026.csv"
        assert data["format"] == "csv" and data["period"] == "2026-Q1"
        with path.open(encoding="utf-8", newline="") as fh:
            rows = list(csv.DictReader(fh))
        assert list(rows[0]) == EXPORT_COLUMNS
        assert len(rows) == data["rows"]
        assert sum(float(r["revenue"]) for r in rows) == pytest.approx(FACTS["quarterly"]["2026-Q1"]["revenue"], abs=1)

    def test_json_export(self, export_dir):
        data = ok(mcp_server.export_dashboard("bf-2025", "json", "2025-11"))
        rows = json.loads(Path(data["path"]).read_text("utf-8"))
        assert len(rows) == data["rows"] > 0
        assert list(rows[0]) == EXPORT_COLUMNS
        assert all(r["date"].startswith("2025-11") for r in rows)
        assert sum(r["revenue"] for r in rows) == pytest.approx(FACTS["monthly_revenue"]["2025-11"], abs=1)

    def test_export_has_no_sensitive_data(self, export_dir):
        data = ok(mcp_server.export_dashboard("check", "csv", "2026-Q1"))
        text = Path(data["path"]).read_text("utf-8")
        assert "@" not in text and "+380" not in text
        assert not SENSITIVE_KEYS & set(text.splitlines()[0].split(","))

    def test_existing_file_is_not_overwritten(self, export_dir):
        (export_dir / "taken.csv").write_text("не чіпати", encoding="utf-8")
        err(mcp_server.export_dashboard("taken", "csv", "2026-Q1"))
        assert (export_dir / "taken.csv").read_text("utf-8") == "не чіпати"

    @pytest.mark.parametrize("name", ["../hack", "..\\hack", "/etc/passwd", "C:report", "a b", "Звіт", "", "x" * 61])
    def test_unsafe_report_name_rejected(self, name, export_dir):
        """Назва звіту стає іменем файлу: лише a-z, 0-9, _ і -, до 60 символів (захист від ../)."""
        err(mcp_server.export_dashboard(name, "csv", "2026-Q1"))
        assert list(export_dir.iterdir()) == [], "при помилці не створюється жодного файлу"

    @pytest.mark.parametrize("fmt", ["xlsx", "pbix", "exe"])
    def test_unknown_format_lists_allowed(self, fmt):
        message = err(mcp_server.export_dashboard("report", fmt, "2026-Q1"))
        assert "csv" in message and "json" in message

    def test_format_is_normalized(self):
        assert ok(mcp_server.export_dashboard("report", " CSV ", "2026-Q1"))["format"] == "csv"

    def test_csv_has_no_blank_lines(self, export_dir):
        """Без newline="" на Windows рядки CSV закінчуються \\r\\r\\n — у Excel/Power BI між ними порожні рядки."""
        data = ok(mcp_server.export_dashboard("lines", "csv", "2026-Q1"))
        assert b"\r\r\n" not in Path(data["path"]).read_bytes()

    def test_missing_export_dir_is_created(self, export_dir, monkeypatch):
        """Тека exports/ не комітиться, тож при першому експорті її ще немає."""
        monkeypatch.setenv("EXPORT_DIR", str(export_dir / "new" / "nested"))
        data = ok(mcp_server.export_dashboard("first", "json", "2026-Q1"))
        assert Path(data["path"]).is_file()

    def test_write_failure_comes_back_as_envelope(self, export_dir, monkeypatch):
        """Помилка диска (тут: на місці теки лежить файл) — конверт error, а не виняток."""
        blocker = export_dir / "blocker"
        blocker.write_text("я файл, а не тека", encoding="utf-8")
        monkeypatch.setenv("EXPORT_DIR", str(blocker))
        err(mcp_server.export_dashboard("report", "csv", "2026-Q1"))

    def test_bad_period(self, export_dir):
        err(mcp_server.export_dashboard("report", "csv", "2026-Q4"))
        assert list(export_dir.iterdir()) == []


# --------------------------------------------------------------------------- спільні вимоги


CALLS = [
    ("load_sales_data", ("2026-Q1", "all")),
    ("load_sales_data", ("2026-Q1", "Дніпро")),
    ("calculate_kpis", ("2026-Q1", "revenue", "region")),
    ("calculate_kpis", ("2026-Q2", "return_rate", "category")),
    ("detect_sales_anomalies", ("2026-Q1", "revenue")),
    ("detect_sales_anomalies", ("2026-Q2", "return_rate")),
    ("export_dashboard", ("shared", "json", "2026-Q1")),
]


class TestNoSensitiveData:
    @pytest.mark.parametrize(("tool", "args"), CALLS)
    def test_no_pii_or_cost_keys(self, tool, args):
        """Найменші привілеї на рівні даних: сервер навіть не вибирає PII і собівартість з бази."""
        data = ok(getattr(mcp_server, tool)(*args))
        assert not SENSITIVE_KEYS & all_keys(data)

    @pytest.mark.parametrize(("tool", "args"), CALLS)
    def test_no_customer_emails(self, tool, args):
        assert "@example." not in getattr(mcp_server, tool)(*args)


class TestReadOnlyDatabase:
    def test_missing_database_is_an_error_not_a_new_file(self, tmp_path, monkeypatch):
        """База відкривається лише для читання: відсутній файл — помилка, а не порожня нова база."""
        missing = tmp_path / "no_such.db"
        monkeypatch.setenv("SALES_DB_PATH", str(missing))
        err(mcp_server.load_sales_data("2026-Q1", "all"))
        assert not missing.exists()


# --------------------------------------------------------------------------- протокол MCP


class TestMcpProtocol:
    """Ті самі інструменти через справжню MCP-сесію (клієнт і сервер у пам'яті, без підпроцесу)."""

    async def test_server_lists_four_tools_with_descriptions(self):
        from mcp.shared.memory import create_connected_server_and_client_session

        async with create_connected_server_and_client_session(mcp_server.mcp) as session:
            tools = (await session.list_tools()).tools
        assert {t.name for t in tools} == {
            "load_sales_data",
            "calculate_kpis",
            "detect_sales_anomalies",
            "export_dashboard",
        }
        for tool in tools:
            assert tool.description and len(tool.description) > 40, f"{tool.name}: опис для моделі з docstring"

    async def test_descriptions_speak_to_the_model(self):
        """Опис інструмента — це промпт: модель має знайти в ньому всі допустимі значення фіксованих
        аргументів і формат періоду, а не імена констант із нашого коду."""
        from mcp.shared.memory import create_connected_server_and_client_session

        async with create_connected_server_and_client_session(mcp_server.mcp) as session:
            tools = {t.name: t.description for t in (await session.list_tools()).tools}
        expected = {
            "calculate_kpis": [*mcp_server.METRICS, *mcp_server.GROUP_EXPR],
            "detect_sales_anomalies": list(mcp_server.ANOMALY_METRICS),
            "export_dashboard": list(mcp_server.EXPORT_FORMATS),
        }
        for name, values in expected.items():
            missing = [v for v in values if v not in tools[name]]
            assert not missing, f"{name}: в описі немає допустимих значень {missing}"
        for name, description in tools.items():
            assert "YYYY-QN" in description and "YYYY-MM" in description, f"{name}: немає формату періоду"
            for constant in ("METRICS", "GROUP_EXPR", "ANOMALY_METRICS", "EXPORT_FORMATS"):
                assert constant not in description, f"{name}: модель не знає, що таке {constant}"

    async def test_tool_annotations(self):
        """Політика HITL (крок 5) читатиме прапорці, тож вони мають бути явними й правдивими:
        пише лише експорт, перезапису немає, у зовнішній світ не ходить ніхто."""
        from mcp.shared.memory import create_connected_server_and_client_session

        async with create_connected_server_and_client_session(mcp_server.mcp) as session:
            tools = {t.name: t.annotations for t in (await session.list_tools()).tools}
        flags = ("readOnlyHint", "destructiveHint", "idempotentHint", "openWorldHint")
        for name, hints in tools.items():
            assert hints is not None, f"{name}: немає анотацій"
            unset = [f for f in flags if getattr(hints, f) is None]
            assert not unset, f"{name}: незадані прапорці {unset} означали б песимістичні усталені значення"
            assert hints.openWorldHint is False, f"{name}: світ інструмента закритий"
        writers = {name for name, a in tools.items() if not a.readOnlyHint}
        assert writers == {"export_dashboard"}
        assert tools["export_dashboard"].destructiveHint is False  # перезапис заборонено
        assert tools["export_dashboard"].idempotentHint is True  # повтор впирається в зайняте ім'я

    async def test_descriptions_match_thresholds(self):
        """Числа в описах записані текстом: змінив константу — тест укаже, який абзац перечитати.
        Шукаємо число разом з одиницею, бо голі «3» чи «20» трапляються в прикладах дат."""
        from mcp.shared.memory import create_connected_server_and_client_session

        async with create_connected_server_and_client_session(mcp_server.mcp) as session:
            tools = {t.name: t.description for t in (await session.list_tools()).tools}
        expected = {
            "detect_sales_anomalies": [
                f"{mcp_server.STORE_LOW}×",
                f"{mcp_server.STORE_HIGH}×",
                f"{mcp_server.PRODUCT_RETURN_FACTOR}×",
                f"{mcp_server.PRODUCT_MIN_ORDERS}+ замовлен",
            ],
            "load_sales_data": [f"до {mcp_server.MAX_COMMENTS} коментарів"],
        }
        for name, fragments in expected.items():
            missing = [f for f in fragments if f not in tools[name]]
            assert not missing, f"{name}: опис розійшовся з константами {missing}"

    async def test_tool_arguments_schema(self):
        from mcp.shared.memory import create_connected_server_and_client_session

        async with create_connected_server_and_client_session(mcp_server.mcp) as session:
            tools = {t.name: t for t in (await session.list_tools()).tools}
        assert set(tools["export_dashboard"].inputSchema["properties"]) == {"report_name", "format", "period"}
        assert set(tools["calculate_kpis"].inputSchema["required"]) == {"period", "metric", "group_by"}

    async def test_call_tool_returns_envelope(self):
        from mcp.shared.memory import create_connected_server_and_client_session

        async with create_connected_server_and_client_session(mcp_server.mcp) as session:
            result = await session.call_tool(
                "calculate_kpis", {"period": "2026-Q1", "metric": "orders", "group_by": "none"}
            )
        envelope = json.loads(result.content[0].text)
        assert envelope["status"] == "ok"
        assert envelope["data"]["total"] == FACTS["quarterly"]["2026-Q1"]["orders"]

    async def test_bad_arguments_come_back_as_envelope_not_exception(self):
        from mcp.shared.memory import create_connected_server_and_client_session

        async with create_connected_server_and_client_session(mcp_server.mcp) as session:
            result = await session.call_tool("load_sales_data", {"period": "2030-Q1", "region": "Марс"})
        assert json.loads(result.content[0].text)["status"] == "error"
