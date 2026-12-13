"""MCP-сервер аналітики продажів: інструменти над базою data/sales.db.

Кожен інструмент повертає JSON-конверт з envelope.py. Помилка в аргументах — конверт-помилка
з підказкою, що допустимо, а не виняток: так модель може виправити виклик сама.
"""

from __future__ import annotations

import re

from envelope import error, ok

# Аргументи вже нормалізовані через .upper(), тому IGNORECASE не потрібен.
QUARTER_PATTERN = re.compile(r"(\d{4})-Q([1-4])")
MONTH_PATTERN = re.compile(r"(\d{4})-(0[1-9]|1[0-2])")
PERIOD_FORMAT_HINT = "очікується YYYY-QN (наприклад, 2026-Q1) або YYYY-MM (наприклад, 2026-03)"


def _parse_period(period: str) -> tuple[str, list[str]]:
    """Розібрати період у пару (нормалізована мітка, місяці у форматі YYYY-MM).

    " 2026-q1 " -> ("2026-Q1", ["2026-01", "2026-02", "2026-03"]); "2025-11" -> ("2025-11", ["2025-11"]).
    Інший формат — ValueError з підказкою формату.
    """
    label = period.strip().upper()

    match = QUARTER_PATTERN.fullmatch(label)
    if match:
        year, quarter = match.group(1), int(match.group(2))
        first_month = 3 * (quarter - 1) + 1
        return label, [f"{year}-{month:02d}" for month in range(first_month, first_month + 3)]

    if MONTH_PATTERN.fullmatch(label):
        return label, [label]

    raise ValueError(f"Непідтримуваний період {period!r}: {PERIOD_FORMAT_HINT}")


def load_sales_data(period: str, region: str) -> str:
    """Завантажити зріз продажів за період і регіон (поки що лише розбір періоду)."""
    try:
        label, _months = _parse_period(period)
    except ValueError as e:
        return error(str(e))

    return ok({"period": label})
