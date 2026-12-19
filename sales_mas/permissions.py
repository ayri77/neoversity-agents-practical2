"""Allowlist агентів: хто з агентів які інструменти може викликати.

Без LangChain: ту саму таблицю читають граф LangGraph (крок 3), tool guardrail (крок 4) і CrewAI
(крок 7). Рішення про ролі — у docs/plan.md, розділ «Крок 3 — рішення 16.12».
"""

from __future__ import annotations

# frozenset, а не set: під час роботи агент не може «дописати собі» інструмент.
TOOL_PERMISSIONS: dict[str, frozenset[str]] = {
    # Супервізор лише маршрутизує й пише фінальну відповідь: до даних доступу немає.
    "supervisor": frozenset({"format_numbers"}),
    "data_loader": frozenset({"load_sales_data"}),
    "sales_analyst": frozenset({"calculate_kpis"}),
    "anomaly_detector": frozenset({"detect_sales_anomalies"}),
    # Ревʼюер перераховує числа інструментами й готує експорт; випускають його код і людина (HITL).
    "report_reviewer": frozenset({"load_sales_data", "calculate_kpis", "detect_sales_anomalies", "export_dashboard"}),
}


def is_allowed(agent: str, tool: str) -> bool:
    """Чи може агент викликати інструмент.

    Перевірка під час роботи: імʼя може прийти ззовні, тож незнайомий агент чи інструмент — це
    просто «ні», без винятку. Виняток повалив би граф, і будь-хто міг би покласти систему дивним
    імʼям. Імена порівнюються точно, без зведення регістру: «майже збіглося» доступу не дає.
    """
    if agent not in TOOL_PERMISSIONS:
        return False
    return tool in TOOL_PERMISSIONS[agent]


def tools_for(agent: str, tools: list) -> list:
    """Відібрати з повного списку інструменти, дозволені агенту, у порядку списку.

    Від інструмента потрібен лише атрибут .name, тож підходять і інструменти LangChain, і CrewAI.
    Викликається один раз під час збирання графа, імена агентів пише наш код. Тому помилка тут —
    вада програми, і ми падаємо одразу, а не віддаємо агенту неповний набір.

    Raises:
        ValueError: агента немає в таблиці (описка) або в списку бракує його інструмента
            (наприклад, сервер перейменував інструмент). Відсутність чужих інструментів не заважає.
    """
    if agent not in TOOL_PERMISSIONS:
        raise ValueError(f"Невідомий агент {agent!r}")
    allowed_tools = TOOL_PERMISSIONS[agent]
    given_tools = {t.name for t in tools}

    missing_tools = []
    for name in allowed_tools:
        if name not in given_tools:
            missing_tools.append(name)
    if missing_tools:
        # sorted: порядок frozenset від запуску до запуску різний, а повідомлення має бути сталим
        raise ValueError(f"Агенту {agent!r} бракує інструментів: {', '.join(sorted(missing_tools))}")

    agent_tools = []
    for t in tools:
        if t.name in allowed_tools:
            agent_tools.append(t)
    return agent_tools
