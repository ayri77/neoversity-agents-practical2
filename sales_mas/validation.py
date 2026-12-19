"""Перевірки аргументів інструментів: спільні для MCP-сервера й guardrails агентів.

Сервер і агенти — з однієї кодової бази, тож правила живуть в одному місці: сервер перевіряє
аргументи перед роботою з базою, guardrails (крок 4.1в) — ще до виклику MCP. З чужим сервером
такого модуля не було б: клієнт знав би лише схему аргументів, яку сервер віддає протоколом.

Тут лише те, що можна перевірити без бази: формат періоду, допустимі назви, назва звіту.
SQL-формули метрик і розрізів лишаються в mcp_server.py — агентам вони не потрібні.

Кожна перевірка повертає нормалізоване значення або кидає ValueError з текстом для моделі:
що не так і що допустимо, щоб модель могла виправити виклик сама.
"""

from __future__ import annotations

import re
from collections.abc import Iterable

# Аргументи вже нормалізовані через .upper(), тому IGNORECASE не потрібен.
QUARTER_PATTERN = re.compile(r"(\d{4})-Q([1-4])")
MONTH_PATTERN = re.compile(r"(\d{4})-(0[1-9]|1[0-2])")
PERIOD_FORMAT_HINT = "очікується YYYY-QN (наприклад, 2026-Q1) або YYYY-MM (наприклад, 2026-03)"

# Допустимі назви. Формули до них — у mcp_server.METRICS і GROUP_EXPR; збіг ключів стереже тест.
METRIC_NAMES = ("revenue", "orders", "avg_check", "return_rate")
GROUP_BY_NAMES = ("none", "region", "month", "channel", "category")

# Метрики, для яких узгоджено правило аномалій; підмножина METRIC_NAMES (це стереже тест).
# avg_check немає навмисно: правила для чека не узгоджували, і порожній список означав би
# хибне "аномалій немає", а не чесне "так не вмію".
ANOMALY_METRICS = ("revenue", "orders", "return_rate")

# Назва звіту стає іменем файлу, тому дозволяємо лише безпечні символи (білий список).
# Чорний список ("..", "/", "\\") завжди щось пропустить: "C:report" на Windows — шлях на диску C:.
EXPORT_NAME_PATTERN = re.compile(r"[a-z0-9_-]{1,60}")
EXPORT_FORMATS = ("csv", "json")


def parse_period(period: str) -> tuple[str, list[str]]:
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


def parse_choice(value: str, allowed: Iterable[str], what: str) -> str:
    """Знайти значення в переліку без урахування регістру й пробілів і повернути його канонічне написання.

    Невідоме значення — ValueError з переліком допустимих, щоб модель могла виправити виклик.
    """
    wanted = value.strip().casefold()
    for name in allowed:
        if name.casefold() == wanted:
            return name

    raise ValueError(f"Невідоме значення {what}: {value!r}. Допустимі: {', '.join(allowed)}")


def parse_report_name(report_name: str) -> str:
    """Перевірити назву звіту й повернути її нормалізованою (без пробілів довкола, малими літерами).

    Назва стає іменем файлу, тож лише a-z, 0-9, _ і -, до 60 символів; інше — ValueError.
    """
    name = report_name.strip().lower()
    if not EXPORT_NAME_PATTERN.fullmatch(name):
        raise ValueError(f"Неприпустима назва звіту: {report_name!r}. Дозволені лише a-z, 0-9, _ і -, до 60 символів")
    return name


def export_exists_error(file_name: str) -> str:
    """Текст відмови, коли файл експорту вже є: його показують і сервер, і guard (крок 5в).

    Один текст на двох — модель отримує ту саму підказку («оберіть іншу назву»), хто б не відмовив.
    """
    return f"Файл {file_name} уже є в теці експорту, перезапис заборонено: оберіть іншу назву"
