"""Human-in-the-Loop для export_dashboard (крок 5): що показати людині й як прочитати її відповідь.

Карта модуля (крок, що її зробить):
    export_request(args, done) -> dict   ✅ 5а  що саме експортуємо — дані для interrupt(); ✅ 5в checks — лише перевірки
    describe(request) -> str             ✅ 5а  текст запиту на підтвердження для терміналу
    is_approved(answer) -> bool          ✅ 5а  чи відповідь людини — згода
    зупинка в make_tool_guard            ✅ 5б  interrupt() після правил, відмова — конверт помилки
    checkpointer і цикл підтвердження    ✅ 5в  AsyncSqliteSaver, thread_id на питання, resume у main

Людину питають лише про експорт, який код уже дозволив (allowlist, аргументи, правило А): про відмову
коду питати нема чого. Модель тут нічого не вирішує — і запит, і відповідь розбирає код.
"""

from __future__ import annotations

from sales_mas import config, guardrails, validation

# Слова згоди — у нижньому регістрі; будь-що інше, зокрема порожній рядок, — відмова.
APPROVE_WORDS = ("так", "т", "yes", "y")
# Що отримує ревʼюер у конверті помилки, коли людина відмовила (крок 5б).
REJECTED = (
    "Користувач відхилив експорт: файл не створено. Не повторюй експорт у цьому питанні — "
    "так вирішила людина; скажи, що експорт не зроблено за її рішенням."
)


def export_request(args: dict, done: list[dict]) -> dict:
    """Що саме експортуємо — дані, які interrupt() покаже людині й збереже в checkpoint.

    args — аргументи виклику export_dashboard, уже перевірені guard (report_name, format, period).
    Повертає словник із ключами:
        tool — "export_dashboard";
        period — канонічна мітка періоду (validation.parse_period: " 2026-q1 " → "2026-Q1");
        format — канонічний формат (validation.parse_choice з validation.EXPORT_FORMATS);
        report_name — нормалізована назва (validation.parse_report_name);
        path — str(config.export_dir() / f"{report_name}.{format}") з нормалізованих значень;
        checks — перевірки з done за цей період: лише інструменти з guardrails.EXPORT_PREREQUISITES
            (не сам export_dashboard, не load_sales_data), без повторів, відсортовані.
    """
    label, _ = validation.parse_period(args["period"])
    fmt = validation.parse_choice(args["format"], validation.EXPORT_FORMATS, "формату")
    name = validation.parse_report_name(args["report_name"])

    path = str(config.export_dir() / f"{name}.{fmt}")
    # Множина прибирає повтори: calculate_kpis за період часто кличуть кілька разів (виручка, середній чек).
    # Лише передумови експорту: після першого експорту в done є й сам export_dashboard (живий прогін 19.12).
    prerequisites = guardrails.EXPORT_PREREQUISITES
    checks = sorted({call["tool"] for call in done if call["period"] == label and call["tool"] in prerequisites})

    return {
        "tool": "export_dashboard",
        "period": label,
        "format": fmt,
        "report_name": name,
        "path": path,
        "checks": checks,
    }


def describe(request: dict) -> str:
    """Текст запиту на підтвердження для терміналу — рядки через "\\n", без переносу в кінці:

    Підтвердіть експорт dashboard:
      період: {period}
      файл: {path}
      перевірки за період: {checks через ", "}
    Експортувати? (так/ні)
    """
    return (
        "Підтвердіть експорт dashboard:\n"
        f"  період: {request['period']}\n"
        f"  файл: {request['path']}\n"
        f"  перевірки за період: {', '.join(request['checks'])}\n"
        "Експортувати? (так/ні)"
    )


def is_approved(answer: str) -> bool:
    """Згода — answer без пробілів довкола й без урахування регістру є в APPROVE_WORDS; інакше відмова."""
    return answer.strip().casefold() in APPROVE_WORDS
