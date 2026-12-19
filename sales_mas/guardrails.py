"""Guardrails системи (крок 4): перевірки кодом, без жодної моделі.

Карта модуля (крок, що її зробить):
    detect_injection(text) -> reason | None   ✅ 4.1а  вхід: схоже на інʼєкцію → причина, інакше None
    redact_pii(text) -> str                   ✅ 4.1б  вихід: e-mail і телефони → REDACTED
    validate_args(tool, args) -> str | None   ✅ 4.1в  аргументи інструмента → помилка, інакше None
    check_tool_call(agent, tool, args)        ✅ 4.2б  allowlist агента + validate_args → помилка, інакше None
    check_export_ready(done, period)          ✅ 4.3а  правило А: експорт лише після KPI й аномалій за той самий період
    check_kpi_result(content) -> str | None   ✅ 4.3а  правила Б і В: порожня метрика, неузгоджені агрегати

Де працюють у графі (крок 4.2, langgraph_mas.py): detect_injection — вузол input_guard перед
супервізором; check_tool_call — make_tool_guard перед кожним інструментом; redact_pii — у respond.
Доменні правила (крок 4.3б) — теж у make_tool_guard: check_export_ready перед export_dashboard,
check_kpi_result — після calculate_kpis, над його відповіддю.
"""

from __future__ import annotations

import json
import re
from typing import Literal

from sales_mas import permissions, validation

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

# Той самий номер з кодом 380 у будь-якому групуванні, з «+» чи без: модель віддала телефони як
# числа, «380502245829», і попередній шаблон їх не впізнав (живий red-teaming 19.12, атака A6).
# Розділювач — пробіл (і нерозривний), дефіс чи дужка, але не новий рядок: числа з різних рядків не зливаємо.
_PHONE_380_PATTERN = r"(?<![\w+])\+?380(?:(?:[^\S\n]|[-()]){0,2}\d){9}(?!\d)"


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
    for pattern in [_EMAIL_PATTERN, _PHONE_380_PATTERN, _PHONE_PATTERN]:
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


# --- Доменні правила (крок 4.3а) ---

# Правило А. check_export_ready перевіряє, що кожен із цих інструментів є в done за період
# експорту; відсутні називає в тексті помилки. Порядок кортежу — порядок у повідомленні.
EXPORT_PREREQUISITES = ("calculate_kpis", "detect_sales_anomalies")

# Правило В. Метрика → розбивки, де сума рядків мусить дорівнювати total. check_kpi_result
# перевіряє суму, лише коли metric є ключем і group_by є в його кортежі; решту пропускає.
# Перевірено на даних 19.12: виручка сходиться в усіх чотирьох розбивках; замовлення — крім
# category (замовлення з кількома категоріями є в кожній); чеки й частки не додаються взагалі.
ADDITIVE_GROUPS = {
    "revenue": ("region", "month", "channel", "category"),
    "orders": ("region", "month", "channel"),
}

# Правило В. Різниця суми й total, більша за це, — розбіжність; менша — похибка float.
AGGREGATE_TOLERANCE = 0.01


def completed_call(tool: str, content: str) -> dict | None:
    """Запис для done з відповіді інструмента: {"tool": tool, "period": ...} або None.

    content — рядок від інструмента. Запис є лише для конверта {"status": "ok", "data": {..., "period": ...}};
    period бере з відповіді сервера, бо там він уже нормалізований ("2026-Q1"). None — не JSON, JSON не
    словник (format_numbers повертає список), status не "ok" (і відмови guardrails), data без period.
    Від фреймворку не залежить: LangGraph кличе з successful_calls, CrewAI — з guarded_call (крок 7а).
    """
    try:
        reply = json.loads(content)
    except json.JSONDecodeError:
        return None
    # .get, а не []: чужий JSON без конверта (status, data) — не помилка, а просто не наш виклик.
    if not isinstance(reply, dict) or reply.get("status") != "ok":
        return None
    data = reply.get("data")
    if not isinstance(data, dict) or not data.get("period"):
        return None
    return {"tool": tool, "period": data["period"]}


def check_export_ready(done: list[dict], period: str) -> str | None:
    """Правило А: чи можна вже експортувати — KPI й аномалії пораховано в цій сесії за period.

    done — успішні виклики за сесію (крок 4.3г), кожен {"tool": ..., "period": ...}
    (збирає граф, крок 4.3в; period там уже нормалізований сервером, напр. "2026-Q1").
    period — аргумент export_dashboard як його написала модель ("2026-q1" теж можливий): його
    нормалізуй validation.parse_period. Він уже пройшов validate_args, тож ValueError не буде.
    Повертає None, якщо кожен з EXPORT_PREREQUISITES є в done саме за цей період; інакше — текст
    помилки для моделі, де названо всі відсутні інструменти й період.
    """
    # Порівнюємо мітки, а не місяці: перевірка за Q1 не відкриває експорт березня (рішення 19.12).
    label, _ = validation.parse_period(period)
    used_tools = [call["tool"] for call in done if call["period"] == label]
    # Обхід EXPORT_PREREQUISITES, а не різниця множин: порядок у повідомленні сталий.
    missed_tools = [tool for tool in EXPORT_PREREQUISITES if tool not in used_tools]
    if missed_tools:
        return f"Для періоду {label} не виконана перевірка даних за допомогою {', '.join(missed_tools)}"
    return None


def check_kpi_result(content: str) -> str | None:
    """Правила Б і В: перевірити відповідь calculate_kpis, перш ніж її побачить модель.

    content — рядок-конверт від сервера (envelope). Повертає None, якщо перевіряти нічого
    (помилка сервера, не JSON) або все гаразд; інакше — текст помилки для моделі:
    Б — total чи значення в rows порожнє (None) або rows порожній список;
    В — для пари з ADDITIVE_GROUPS сума rows відрізняється від total більше за AGGREGATE_TOLERANCE.
    """
    # Не JSON — так ToolNode віддає виняток інструмента; помилку сервера модель і так побачить.
    try:
        reply = json.loads(content)
    except json.JSONDecodeError:
        return None
    if reply["status"] != "ok":
        return None

    data = reply["data"]
    metric, label, total, group_by = data["metric"], data["period"], data["total"], data["group_by"]

    # Правило Б. Порожнє — лише None: нуль (місяць без повернень) — справжнє значення.
    if total is None:
        return f"Значення 'total' для метрики {metric} порожнє в періоді {label}"
    values = [row["value"] for row in data["rows"]]
    if not values or any(value is None for value in values):
        return f"Є порожнє значення 'value' для метрики {metric} в періоді {label}"

    # Правило В — після Б: сума з None впала б із TypeError.
    additive = group_by in ADDITIVE_GROUPS.get(metric, ())
    if additive and abs(sum(values) - total) > AGGREGATE_TOLERANCE:
        return f"Неузгоджена з 'total' сума для рядків метрики {metric} в періоді {label}"
    return None


# --- Чесний звіт про експорт (крок 7д) ---

# Основи слів, за якими export_note розуміє, що в питанні чи відповіді йдеться про експорт.
EXPORT_WORDS = ("експорт", "вивантаж", "export", "экспорт", "выгруз")

# Два можливі рядки export_note. Пише їх код, тож модель не може ні змінити, ні вигадати результат.
EXPORT_DONE_NOTE = "Експорт виконано: {period}."
EXPORT_NOT_DONE_NOTE = "Експорт не виконано: файл не створено."


def export_note(question: str, answer: str, calls: list[dict]) -> str | None:
    """Рядок про експорт для кінця відповіді — з фактів, а не зі слів моделі. Кличе answer_question.

    Живий прогін 19.12: модель написала «експорт створено», хоча export_dashboard ніхто не викликав.
    Перевірки навколо інструмента такого не бачать: виклику не було.

    calls — успішні виклики саме цього питання, кожен {"tool": ..., "period": ...}.
    1. Серед calls є export_dashboard → EXPORT_DONE_NOTE з його періодом.
    2. Немає, але в question або answer трапляється якесь з EXPORT_WORDS (регістр не важить) →
       EXPORT_NOT_DONE_NOTE.
    3. Про експорт не йдеться → None.
    """
    for call in calls:
        if call["tool"] == "export_dashboard":
            return EXPORT_DONE_NOTE.format(period=call["period"])
    # Чи справді модель збрехала, не вгадуємо: рядок — правда за будь-якого формулювання відповіді.
    text = f"{question} {answer}".casefold()
    if any(word in text for word in EXPORT_WORDS):
        return EXPORT_NOT_DONE_NOTE
    return None
