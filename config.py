"""Спільні налаштування проєкту."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

import prompts


def today() -> date:
    """Поточний день — єдине джерело «сьогодні» для всього проєкту."""
    # Функція, а не константа: значення змінюється щодня, а тести підміняють її фіксованим днем.
    return date.today()


def db_path() -> Path:
    """Шлях до бази: SALES_DB_PATH або data/sales.db поруч із цим файлом.

    Змінна читається при кожному виклику, а не при імпорті: так її можна підмінити в тестах і при запуску.
    """
    default_path = Path(__file__).resolve().parent / "data" / "sales.db"
    return Path(os.environ.get("SALES_DB_PATH", default_path))


def export_dir() -> Path:
    """Тека експорту: EXPORT_DIR або exports/ поруч із цим файлом (exports/ не комітимо).

    Змінна читається при кожному виклику, а не при імпорті: так її можна підмінити в тестах і при запуску.
    Теку не створює: функція відповідає на питання, а не змінює диск.
    """
    default_dir = Path(__file__).resolve().parent / "exports"
    return Path(os.environ.get("EXPORT_DIR", default_dir))


def system_prompt_version() -> str:
    """Ім'я версії системного промпта: SYSTEM_PROMPT_VERSION або версія за замовчуванням."""
    # Читаємо під час виклику, а не імпорту: main підвантажує .env уже після імпорту config.
    # Чи існує така версія, тут не перевіряємо: завершити програму — рішення main, а не налаштувань.
    return os.getenv("SYSTEM_PROMPT_VERSION") or prompts.DEFAULT_PROMPT_VERSION
