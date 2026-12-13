"""MCP-сервер аналітики продажів: інструменти над базою data/sales.db.

Кожен інструмент повертає JSON-конверт з envelope.py. Помилка в аргументах — конверт-помилка
з підказкою, що допустимо, а не виняток: так модель може виправити виклик сама.
"""

from __future__ import annotations

import os
import re
import sqlite3
from contextlib import closing
from pathlib import Path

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


def _db_path() -> Path:
    """Шлях до бази: SALES_DB_PATH або data/sales.db поруч із цим файлом.

    Змінна читається при кожному виклику, а не при імпорті: так її можна підмінити в тестах і при запуску.
    """
    default_path = Path(__file__).resolve().parent / "data" / "sales.db"
    return Path(os.environ.get("SALES_DB_PATH", default_path))


def _connect() -> sqlite3.Connection:
    """Відкрити базу лише для читання; відсутній файл — ValueError, а не нова порожня база."""
    try:
        return sqlite3.connect(f"file:{_db_path().as_posix()}?mode=ro", uri=True)
    except sqlite3.Error as e:
        raise ValueError(f"База даних недоступна: {e}") from e


def _data_range(conn: sqlite3.Connection) -> tuple[str, str]:
    """Перший і останній місяць замовлень у всій базі (без фільтрів), у форматі YYYY-MM."""
    query = "SELECT substr(MIN(order_date), 1, 7), substr(MAX(order_date), 1, 7) FROM orders"
    try:
        return conn.execute(query).fetchone()
    except sqlite3.Error as e:
        raise ValueError(f"Не вдалося визначити період даних: {e}") from e


def load_sales_data(period: str, region: str) -> str:
    """Завантажити зріз продажів за період і регіон (поки що: перевірка періоду проти даних)."""
    try:
        label, months = _parse_period(period)
        with closing(_connect()) as conn:
            first_month, last_month = _data_range(conn)
            # Поза межами всієї бази — «немає даних»; усередині нуль продажів — це факт, а не прогалина.
            if months[0] < first_month or months[-1] > last_month:
                return error(f"Немає даних за {label}: дані є за {first_month} … {last_month}")
    except ValueError as e:
        return error(str(e))

    return ok({"period": label})
