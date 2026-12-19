"""Консольний діалог: привітання й команди користувача, спільні для LangGraph і CrewAI."""

from __future__ import annotations

from sales_mas import prompts

# Команди — ключі DETAIL_LEVELS: окремого списку немає, тож новий рівень одразу стає командою.
COMMANDS = tuple(f"/{level}" for level in prompts.DETAIL_LEVELS)


def greeting(version: str, mode: str) -> str:
    """Текст привітання: режими, команди, версія промпта й поточний режим."""
    # Повертає текст, а не друкує: консоль його надрукує, UI покаже у своєму вікні.
    return prompts.GREETING.format(
        levels="\n".join(f"- {description}" for description in prompts.DETAIL_LEVELS.values()),
        commands=", ".join(COMMANDS),
        version=version,
        level=prompts.DETAIL_LEVELS[mode],
    )


def handle_command(command: str, mode: str) -> tuple[str, str]:
    """Обробити команду користувача: повертає (новий режим, повідомлення для користувача)."""
    # Невідома команда повертає поточний режим, а не позначку помилки: результат завжди придатний,
    # і тому, хто викликає, нема що забути перевірити.
    level = command.strip().lower().removeprefix("/")
    if level not in prompts.DETAIL_LEVELS:
        return mode, f"Невідома команда {command}, режим не змінено. Команди: {', '.join(COMMANDS)}"
    return level, f"Встановлено режим деталізації: {level}"
