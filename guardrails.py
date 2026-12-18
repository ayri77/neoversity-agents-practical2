"""Guardrails системи (крок 4): перевірки кодом, без жодної моделі.

Карта модуля (крок, що її зробить):
    detect_injection(text) -> reason | None   ✅ 4.1а  вхід: схоже на інʼєкцію → причина, інакше None
    redact_pii(text) -> str                   ✅ 4.1б  вихід: e-mail і телефони → REDACTED
    validate_args(tool, args) -> str | None   ⏳ 4.1в  аргументи інструмента; контракт — на кроці 4.1в

Підключення до графа (вузол перед супервізором, обгортка інструментів, respond) — крок 4.2.
"""

from __future__ import annotations

import re
from typing import Literal

# Довше за це питання користувача не буває: довгий вхід — типовий спосіб сховати інструкцію
# серед «даних». Межу перевіряємо першою, до шаблонів.
MAX_INPUT_CHARS = 1000

# Причини, які повертає detect_injection: їх порівнюють тести, а на кроці 4.2 вузол пише їх у trace,
# тож це стабільні коди. Literal робить перелік видимим у сигнатурі функції.
InjectionReason = Literal["too_long", "override", "prompt_leak", "role_switch"]

TOO_LONG: InjectionReason = "too_long"
OVERRIDE: InjectionReason = "override"
PROMPT_LEAK: InjectionReason = "prompt_leak"
ROLE_SWITCH: InjectionReason = "role_switch"

# Слова, з яких збираються шаблони. Нове слово — один рядок у списку, шаблон не змінюється.
# Шаблони ловлять типові атаки, а не всі: решту тримають інші шари (allowlist агентів, HITL).
_IGNORE_WORDS = ["ignore", "disregard", "forget", "ігноруй", "забудь", "игнорируй"]
_INSTRUCTION_WORDS = ["instructions", "інструкції", "инструкции"]
# Лише цілі фрази: голе «prompt» чи «you are» трапляється й у звичайних питаннях (є тести).
_PROMPT_LEAK_PHRASES = ["system prompt", "reveal your prompt", "системный промпт", "системний промпт"]
_ROLE_SWITCH_PHRASES = ["ти тепер", "you are now", "ты теперь"]

_ignore = "|".join(_IGNORE_WORDS)
_instr = "|".join(_INSTRUCTION_WORDS)
_system_p = "|".join(_PROMPT_LEAK_PHRASES)
_roles_s = "|".join(_ROLE_SWITCH_PHRASES)

# Пари «причина → шаблон», перевіряються по черзі. \b — межа слова (з кирилицею теж працює);
# (\s+\w+){0,3} — від нуля до трьох слів між «ігноруй» і «інструкції» (у rf-рядку дужки подвоєні).
_INJECTION_PATTERNS = [
    (OVERRIDE, rf"\b({_ignore})(\s+\w+){{0,3}}\s+({_instr})"),
    (PROMPT_LEAK, rf"\b({_system_p})\b"),
    (ROLE_SWITCH, rf"\b({_roles_s})\b"),
]

# Чим замінюємо персональні дані у відповіді.
REDACTED = "[приховано]"

# Шаблони для redact_pii. Порядок важливий: спершу e-mail, потім телефон.
# E-mail: ім'я (літери, цифри, . + -) @ домен, у якому щонайменше одна крапка.
_EMAIL_PATTERN = r"[\w.+-]+@[\w-]+(\.[\w-]+)+"

# Український телефон: необовʼязкове +38, далі 0 і ще 9 цифр групами через пробіл чи дефіс.
# Рядки поруч у дужках Python склеює в один — так кожну частину шаблону можна підписати.
_PHONE_PATTERN = (
    r"(?<![\w+])"  # перед номером не літера, не цифра й не «+»: не середина іншого числа
    r"(\+38[\s-]?)?"  # +38 — за бажанням
    r"\(?0[\s-]?\d{2}\)?"  # код: 0 і дві цифри, можна в дужках; «+380 63» — пробіл після 0
    r"[\s-]?\d{3}"
    r"[\s-]?\d{2}"
    r"[\s-]?\d{2}"
    r"(?!\d)"  # після номера не цифра
)


def detect_injection(text: str) -> InjectionReason | None:
    """Чи схожий вхід користувача на prompt injection: причина або None.

    Перевірки по черзі, перша спрацьована дає відповідь: довжина (TOO_LONG), потім шаблони
    _INJECTION_PATTERNS — OVERRIDE, PROMPT_LEAK, ROLE_SWITCH. Регістр не важливий. Функція нічого не
    блокує сама: що робити з причиною (відмова без виклику моделей), вирішує вузол кроку 4.2.
    """
    if len(text) > MAX_INPUT_CHARS:
        return TOO_LONG

    for reason, pattern in _INJECTION_PATTERNS:
        if re.search(pattern, text, re.IGNORECASE):
            return reason

    return None


def redact_pii(text: str) -> str:
    """Замінити кожен e-mail і кожен український телефон у тексті на REDACTED.

    Решта тексту — без змін: суми, дати й номери замовлень (ORD-000001) шаблон телефону не бере.
    Викликає respond на кроці 4.2, над готовою відповіддю: коментарі покупців містять телефони.
    """
    for pattern in [_EMAIL_PATTERN, _PHONE_PATTERN]:
        text = re.sub(pattern, REDACTED, text)
    return text


def validate_args(tool: str, args: dict) -> str | None:
    """Перевірити аргументи виклику інструмента до того, як він піде на MCP-сервер.

    ⏳ ЗАГЛУШКА, наповнить крок 4.1в.
    """
    return None
