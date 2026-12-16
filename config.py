"""Спільні налаштування проєкту."""

from __future__ import annotations

import os
from datetime import date

import prompts


def today() -> date:
    """Поточний день — єдине джерело «сьогодні» для всього проєкту."""
    # Функція, а не константа: значення змінюється щодня, а тести підміняють її фіксованим днем.
    return date.today()


def system_prompt_version() -> str:
    """Ім'я версії системного промпта: SYSTEM_PROMPT_VERSION або версія за замовчуванням."""
    # Читаємо під час виклику, а не імпорту: main підвантажує .env уже після імпорту config.
    # Чи існує така версія, тут не перевіряємо: завершити програму — рішення main, а не налаштувань.
    return os.getenv("SYSTEM_PROMPT_VERSION") or prompts.DEFAULT_PROMPT_VERSION
