"""Guardrails системи (крок 4): перевірки кодом, без жодної моделі.

Карта модуля (крок, що її зробить):
    detect_injection(text) -> reason | None   ✅ 4.1а  вхід: схоже на інʼєкцію → причина, інакше None
    redact_pii(text) -> str                   ✅ 4.1б  вихід: e-mail і телефони → REDACTED
    validate_args(tool, args) -> str | None   ✅ 4.1в  аргументи інструмента → помилка, інакше None
    check_tool_call(agent, tool, args)        ✅ 4.2б  allowlist агента + validate_args → помилка, інакше None

Де працюють у графі (крок 4.2, langgraph_mas.py): detect_injection — вузол input_guard перед
супервізором; check_tool_call — make_tool_guard перед кожним інструментом; redact_pii — у respond.
"""

from __future__ import annotations

import re
from typing import Literal

import permissions
import validation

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


# Для validate_args: які аргументи в кожного інструмента сервера, у порядку сигнатури (тест звіряє
# з mcp_server). Інструмент поза цим словником — не MCP-інструмент: перевірку не пройде.
TOOL_ARGS = {
    "load_sales_data": ("period", "region"),
    "calculate_kpis": ("period", "metric", "group_by"),
    "detect_sales_anomalies": ("period", "metric"),
    "export_dashboard": ("report_name", "format", "period"),
}

# Найдовше значення аргументу: на сервері довшого не буває (назва звіту — до 60), а довгий рядок —
# спосіб протягнути в аргумент цілий текст.
MAX_ARG_CHARS = 60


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
    """Перевірити аргументи виклику інструмента до того, як він піде на MCP-сервер: None або помилка.

    Перевірки по черзі, перша знайдена помилка — відповідь (текст для моделі):
    1. інструмент є в TOOL_ARGS;
    2. аргументи рівно ті, що в TOOL_ARGS[tool], — називаємо відсутні й зайві;
    3. кожне значення — рядок до MAX_ARG_CHARS символів (довгий рядок — спосіб протягнути текст);
    4. зміст — спільними перевірками з validation, тими самими, що на сервері.
    Регіон без бази не перевірити: для нього лише пункт 3, решту скаже сервер.
    """
    if tool not in TOOL_ARGS:
        # Перелік допустимих інструментів не віддаємо: у кожного агента свій allowlist,
        # і повний список підказав би моделі те, чого цьому агенту не можна.
        return f"Помилка: невірна назва інструмента {tool}"

    unknown_args = []
    tool_args = TOOL_ARGS[tool]
    for arg in args:
        if arg not in tool_args:
            unknown_args.append(arg)
    missing_args = []
    for arg in tool_args:
        if arg not in args:
            missing_args.append(arg)
    if missing_args or unknown_args:
        error = ""
        if missing_args:
            error += f"Бракує аргументів: {', '.join(missing_args)}"
        if unknown_args:
            error += "\n" if missing_args else ""
            error += f"Невідомі аргументи: {', '.join(unknown_args)}"
        return error

    for arg, value in args.items():
        if not isinstance(value, str) or len(value) > MAX_ARG_CHARS:
            return f"Аргумент {arg}: має бути рядком до {MAX_ARG_CHARS} символів."

    # Кожна перевірка validation кидає ValueError з текстом для моделі — його й повертаємо.
    for arg, value in args.items():
        try:
            match arg:
                case "period":
                    validation.parse_period(value)
                case "metric":
                    if tool == "detect_sales_anomalies":
                        validation.parse_choice(value, validation.ANOMALY_METRICS, "метрики")
                    else:
                        validation.parse_choice(value, validation.METRIC_NAMES, "метрики")
                case "group_by":
                    validation.parse_choice(value, validation.GROUP_BY_NAMES, "групування")
                case "format":
                    validation.parse_choice(value, validation.EXPORT_FORMATS, "формату")
                case "report_name":
                    validation.parse_report_name(value)
        except ValueError as e:
            return str(e)
    return None


def check_tool_call(agent: str, tool: str, args: dict) -> str | None:
    """Tool guardrail для одного виклику: чи можна агенту цей інструмент із цими аргументами.

    Спершу allowlist (permissions.is_allowed), потім — для інструментів MCP — validate_args.
    Порядок важливий: на чужий інструмент — відмова в доступі, навіть із хибними аргументами,
    інакше помилка аргументів підказала б моделі, як правильно кликати те, що їй не можна.
    Локальні інструменти (format_numbers) — лише allowlist: їхні аргументи перевіряє ToolNode.
    Від фреймворку не залежить: ним користуються і LangGraph (крок 4.2в), і CrewAI (крок 7).
    """
    if not permissions.is_allowed(agent, tool):
        return f"Інструмент {tool} не дозволений для агента {agent}"
    if tool in TOOL_ARGS:
        return validate_args(tool, args)
    return None
