# Завдання: Практичне завдання №2, варіант 6

Текст завдання дослівно, щоб не відновлювати його з пам'яті. План кроків — у [plan.md](plan.md).
Інші варіанти й код-підказку MCP-сервера опущено: сервер уже зроблено на кроці 1.

Практичне завдання не передбачає оцінки: Залік або Незалік.

## Вступ

Це практичне завдання присвячене закріпленню навичок побудови мультиагентних систем (MAS), інтеграції з
зовнішніми ресурсами через MCP (Model Context Protocol) та впровадження security hardening. Робота поєднує
матеріали тем 6–9: архітектури MAS (supervisor, swarm), фреймворки (LangGraph, CrewAI, AutoGen, ADK),
протоколи інтеграції (MCP), безпеку (OWASP, guardrails) та observability (tracing).

Кожен варіант містить: опис домену, ролі агентів, MCP tools, ризиковий інструмент для HITL, демонстраційне
завдання, guardrails та аналітичні питання. Код-підказки допоможуть почати роботу — адаптуйте їх під свій варіант.

## Що потрібно зробити

1. Спроєктувати MAS з 3+ агентами та supervisor/coordinator у LangGraph. Визначити ролі, інструменти та handoff-правила.
2. Реалізувати той самий кейс у CrewAI або AutoGen/AG2. Порівняти LOC, контроль, debugging, споживання токенів.
3. Створити кастомний MCP-сервер (FastMCP) з 3-4 tools та інтегрувати MCP tools в агента (McpToolset, mcps або langchain-mcp-adapters).
4. Налаштувати tracing (LangSmith або Langfuse) для обох реалізацій.
5. Реалізувати guardrails: input (injection detection), tool (allowlist + argument validation), output (PII redaction). Провести базовий red-teaming.
6. Реалізувати Human-in-the-Loop для ризикового інструмента з варіанту.
7. Написати тести pytest: MCP tools (≥3 тести) + guardrails (≥3 тести). Оформити README з архітектурою, інструкцією та порівняльною таблицею.

## Вимоги до роботи

### Обов'язкові вимоги

- Код структурований, з коментарями українською мовою
- MAS у LangGraph з supervisor/coordinator та 3+ агентами
- MAS у CrewAI або AutoGen — той самий кейс, порівняльна таблиця
- Кастомний MCP-сервер (FastMCP) з 3-4 tools
- MCP tools інтегровано в агента (McpToolset / mcps / langchain-mcp-adapters)
- Tracing (LangSmith або Langfuse) увімкнено, trace показано
- Input guardrail: injection detection
- Tool guardrail: allowlist per agent + argument validation
- Output guardrail: PII redaction
- Human-in-the-Loop для ризикового tool (вказано у варіанті)
- Тести pytest: MCP tools (≥3) + guardrails (≥3)
- README з архітектурою, інструкцією, порівняльною таблицею

### Додаткові вимоги (за бажанням)

- Red-teaming з DeepTeam: 3+ типи атак, результати документовані
- Evals з deepeval: 5+ тест-кейсів з AnswerRelevancy та/або GEval
- Третя реалізація MAS у Google ADK з workflow agents
- Cost tracking: вимірювання вартості виконання у різних фреймворках

## Критерії оцінювання (Залік/Незалік)

| Розділ | Критерій | Макс. | Як зараховується |
|---|---|---|---|
| Обов'язкові | MAS у LangGraph (supervisor + 3 агенти) | 1.5 | Працюючий граф, handoffs, routing |
| Обов'язкові | MAS у CrewAI/AutoGen + порівняння | 1.0 | Той самий кейс, порівняльна таблиця |
| Обов'язкові | MCP Server (FastMCP) + інтеграція | 1.5 | 3+ tools, підключено до агента |
| Обов'язкові | Tracing (LangSmith/Langfuse) | 0.5 | Trace видно, spans коректні |
| Обов'язкові | Guardrails (input + tool + output) | 1.5 | Injection, allowlist, PII — працюють |
| Обов'язкові | HITL для ризикового tool | 0.5 | interrupt/approval працює |
| Обов'язкові | Тести pytest + README | 1.0 | ≥6 тестів + README з архітектурою |
| Обов'язкові | Код структурований | 0.5 | Зрозуміла структура, коментарі |
| Додаткові | Red-teaming (DeepTeam) | 0.5 | 3+ атаки, результати |
| Додаткові | Evals (deepeval) | 0.5 | 5+ тест-кейсів, scores |
| Додаткові | Третя реалізація (ADK) | 0.5 | Працюючий агент + порівняння |
| Додаткові | Cost tracking | 0.5 | Витрати, порівняння |
| Разом | | 10.0 | 8.0 обов'язкові + 2.0 бонусні |

## Формат здачі

- Jupyter Notebook (.ipynb) або Python-файли (.py) з повним кодом рішення.
- MCP Server як окремий файл (mcp_server.py).
- Скріншот або JSON-фрагмент trace з LangSmith/Langfuse.
- README.md з описом архітектури, інструкцією запуску, порівняльною таблицею та відповідями на аналітичні питання.
- Результати тестів (вивід pytest -v).

Назва файлу: Task_002_Прізвище_Варіант.ipynb

## Варіант 6. Data Analysis: Sales Dashboard

MAS для аналізу продажів і підготовки управлінських висновків. Supervisor координує процес, data_loader
отримує та структурує дані, sales_analyst обчислює ключові показники й аналізує тренди, anomaly_detector
виявляє нетипові значення або проблемні сегменти, а report_reviewer перевіряє якість фінального аналітичного
результату перед його публікацією. Кейс демонструє supervisor-патерн у домені бізнес-аналітики, де важливі
контроль маршрутизації, обмеження доступу до інструментів і HITL для фінального експорту або публікації
dashboard.

### Агенти MAS

- `supervisor` — координатор аналітичного процесу
- `data_loader` — завантажує та готує дані продажів
- `sales_analyst` — аналізує KPI, тренди та ключові метрики
- `anomaly_detector` — виявляє аномалії та нетипові патерни
- `report_reviewer` — перевіряє цілісність і коректність фінального аналітичного результату

### MCP Tools (для FastMCP сервера)

- `load_sales_data(period: str, region: str) -> str` — завантаження даних продажів
- `calculate_kpis(period: str, metric: str, group_by: str) -> str` — розрахунок ключових показників
- `detect_sales_anomalies(period: str, metric: str) -> str` — виявлення аномалій у продажах
- `export_dashboard(report_name: str, format: str) -> str` — експорт або публікація dashboard (HITL!)

### Ризиковий інструмент (HITL)

`export_dashboard` — фінальний експорт або публікація dashboard потребує підтвердження людиною

### Завдання для демонстрації

Потрібно проаналізувати продажі за квартал: завантажити дані за регіоном, обчислити виручку та середній чек,
виявити аномальні значення, сформувати короткий аналітичний висновок і передати dashboard на експорт через HITL.

### Guardrails (обов'язкові)

- Input: injection detection для user input
- Tool: allowlist per agent + argument validation
- Output: PII redaction + domain-specific validation
- Заборонити експорт dashboard без попереднього аналізу KPI та перевірки аномалій
- Перевіряти, що у фінальному звіті немає порожніх метрик, неузгоджених агрегатів або некоректного group-by
- Не допускати витоку чутливих бізнес-даних у відкритий фінальний вивід

### Аналітичні питання (відповісти у README)

- Чому supervisor-патерн доцільний для системи аналітики продажів?
- Як tool guardrail (allowlist) запобігає privilege escalation у цьому кейсі?
- Чому `export_dashboard` є ризиковим інструментом і потребує HITL?
- Які guardrails доцільно додати, щоб агент не публікував аналітичний результат з неповними або хибними висновками?
- Порівняйте обсяг коду та зручність debugging у LangGraph vs CrewAI для цього кейсу.

### Підказка: Guardrail (адаптуйте)

```python
TOOL_PERMISSIONS = {
    "supervisor": {"load_sales_data", "calculate_kpis"},
    "data_loader": {"load_sales_data"},
    "sales_analyst": {"calculate_kpis"},
    "anomaly_detector": {"detect_sales_anomalies"},
    "report_reviewer": {"load_sales_data", "calculate_kpis", "detect_sales_anomalies", "export_dashboard"},
}

def tool_guardrail(agent: str, tool: str) -> bool:
    return tool in TOOL_PERMISSIONS.get(agent, set())

assert tool_guardrail("supervisor", "export_dashboard") == False
assert tool_guardrail("report_reviewer", "export_dashboard") == True
```

### Можливі розширення (за бажанням)

- Red-teaming з DeepTeam: протестувати injection, jailbreak, PII extraction.
- Evals з deepeval: створити 5+ тест-кейсів для оцінки якості відповідей.
- Третя реалізація MAS у Google ADK з workflow agents.
- Порівняти вартість виконання у різних фреймворках (token usage).
