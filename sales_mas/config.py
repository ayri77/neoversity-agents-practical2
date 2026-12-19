"""Спільні налаштування проєкту."""

from __future__ import annotations

import os
from datetime import date
from pathlib import Path

from sales_mas import prompts

# Корінь проєкту — тека над пакетом. Абсолютний шлях: агента можуть запустити з будь-якої теки.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
SERVER_PATH = str(PROJECT_ROOT / "mcp_server.py")

# Змінні агента, які пересилаємо серверу, — лише імена: значення задає той, хто запускає (тест, користувач),
# а якщо змінної немає, сервер бере власне значення за замовчуванням.
FORWARDED_ENV = ("SALES_DB_PATH", "EXPORT_DIR")

# Назва запуску в LangSmith — до стількох символів: довше в списку однаково не видно.
RUN_NAME_CHARS = 60


def today() -> date:
    """Поточний день — єдине джерело «сьогодні» для всього проєкту."""
    # Функція, а не константа: значення змінюється щодня, а тести підміняють її фіксованим днем.
    return date.today()


def db_path() -> Path:
    """Шлях до бази: SALES_DB_PATH або data/sales.db у корені проєкту.

    Змінна читається при кожному виклику, а не при імпорті: так її можна підмінити в тестах і при запуску.
    """
    default_path = PROJECT_ROOT / "data" / "sales.db"
    return Path(os.environ.get("SALES_DB_PATH", default_path))


def export_dir() -> Path:
    """Тека експорту: EXPORT_DIR або exports/ у корені проєкту (exports/ не комітимо).

    Змінна читається при кожному виклику, а не при імпорті: так її можна підмінити в тестах і при запуску.
    Теку не створює: функція відповідає на питання, а не змінює диск.
    """
    default_dir = PROJECT_ROOT / "exports"
    return Path(os.environ.get("EXPORT_DIR", default_dir))


def server_env() -> dict[str, str]:
    """Змінні для процесу MCP-сервера понад системний мінімум: задані з FORWARDED_ENV, і жодних секретів."""
    return {name: os.environ[name] for name in FORWARDED_ENV if name in os.environ}


def system_prompt_version() -> str:
    """Ім'я версії системного промпта: SYSTEM_PROMPT_VERSION або версія за замовчуванням."""
    # Читаємо під час виклику, а не імпорту: main підвантажує .env уже після імпорту config.
    # Чи існує така версія, тут не перевіряємо: завершити програму — рішення main, а не налаштувань.
    return os.getenv("SYSTEM_PROMPT_VERSION") or prompts.DEFAULT_PROMPT_VERSION
