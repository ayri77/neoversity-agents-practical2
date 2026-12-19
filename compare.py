"""Порівняння LangGraph і CrewAI на тих самих питаннях (крок 8): токени, вартість, час, обсяг коду.

Карта модуля:
    Question, QUESTIONS            ✅  що питаємо й за якими фактами код визнає відповідь правильною
    Run                            ✅  один прогін: що виміряли
    cost_usd(run, price)           ✅  вартість прогону
    summarize(runs, price)         ✅  медіани кількох прогонів — один рядок таблиці
    run_langgraph, run_crewai      ✅  прогнати одне питання й зняти виміри
    is_correct, code_lines, report ✅  перевірка відповіді, рядки коду, docs/comparison.md
    main()                         ✅  усі прогони → docs/comparison.json і docs/comparison.md

Запуск: python compare.py (живі виклики моделі, коштує грошей); python compare.py --report —
перескласти таблицю зі збережених вимірів без моделі.
"""

from __future__ import annotations

import ast
import asyncio
import io
import json
import os
import sys
import tempfile
import time
import tokenize
from dataclasses import asdict, dataclass
from pathlib import Path
from statistics import median
from typing import Any

from dotenv import load_dotenv
from langchain_core.callbacks import BaseCallbackHandler
from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.memory import InMemorySaver

import crewai_mas
import langgraph_mas
from red_team import approve_all
from sales_mas import config
from sales_mas.langgraph_agent import LOCAL_TOOLS, get_sales_tools

# Скільки разів ставимо кожне питання кожній версії: модель недетермінована, один прогін — не доказ.
REPEATS = 3
# «Детально»: числа у відповіді повні, тож код може знайти в ній очікуване значення.
DETAIL = "detailed"
RUNS_PATH = config.PROJECT_ROOT / "docs" / "comparison.json"
REPORT_PATH = config.PROJECT_ROOT / "docs" / "comparison.md"


@dataclass(frozen=True)
class Price:
    """Ціна моделі, доларів за мільйон токенів."""

    input: float
    cached: float  # вхідні токени, які OpenAI взяв зі свого кешу: той самий початок промпта
    output: float


# Джерело: developers.openai.com/api/docs/models/gpt-4.1-mini, 20.12.2026.
PRICES = {"gpt-4.1-mini": Price(input=0.40, cached=0.10, output=1.60)}


@dataclass(frozen=True)
class Question:
    """Питання і факти з бази, які мають бути в правильній відповіді."""

    id: str
    text: str
    facts: tuple[str, ...]  # малими літерами, числа без пробілів
    export: bool = False  # чи має зʼявитися файл


QUESTIONS = (
    Question("kpi", "Яка виручка за 2026-Q1 за регіонами?", ("8657842", "11687343", "6913134")),
    Question("anomalies", "Які аномалії виручки були в 2026-Q1 і чим їх можна пояснити?", ("харк",)),
    Question(
        "export",
        "Проаналізуй продажі за 2026-Q3: виручка, середній чек, аномалії. "
        "Потім експортуй дашборд у csv з назвою compare_q3",
        ("59352090",),
        export=True,
    ),
)


@dataclass
class Run:
    """Один прогін одного питання."""

    framework: str  # "langgraph" | "crewai"
    question: str  # Question.id
    calls: int  # виклики моделі
    input_tokens: int  # усі вхідні, разом із cached_tokens
    cached_tokens: int  # частина input_tokens, узята з кешу
    output_tokens: int
    seconds: float
    ok: bool  # is_correct; після ручного перегляду відповіді — вердикт людини, з поясненням у note
    answer: str
    note: str = ""  # пише людина в comparison.json, далі — compare.py --report


# ============================ Розрахунок ============================


def cost_usd(run: Run, price: Price) -> float:
    """Вартість прогону в доларах. Кличе summarize.

    Три доданки, кожен — токени / 1_000_000 * ціна за мільйон:
    - звичайні вхідні: input_tokens без cached_tokens — за price.input;
    - cached_tokens — за price.cached;
    - output_tokens — за price.output.
    """
    # Кеш уже всередині input_tokens: без віднімання платили б за нього двічі.
    fresh = (run.input_tokens - run.cached_tokens) * price.input / 1_000_000
    cached = run.cached_tokens * price.cached / 1_000_000
    output = run.output_tokens * price.output / 1_000_000
    return fresh + cached + output


def summarize(runs: list[Run], price: Price) -> dict[str, Any]:
    """Один рядок таблиці: прогони одного питання в одній версії. Кличе report.

    Повертає словник:
        "ok" — скільки прогонів правильні, рядком "2/3";
        "calls", "input_tokens", "output_tokens", "seconds" — медіана цього поля по runs;
        "cost" — медіана cost_usd по runs.
    Медіана (statistics.median), а не середнє: один невдалий прогін не перетягне результат.
    """
    ok = len([run for run in runs if run.ok])
    return {
        "ok": f"{ok}/{len(runs)}",
        "calls": median([run.calls for run in runs]),
        "input_tokens": median([run.input_tokens for run in runs]),
        "output_tokens": median([run.output_tokens for run in runs]),
        "seconds": median([run.seconds for run in runs]),
        "cost": median([cost_usd(run, price) for run in runs]),
    }


# ============================ Прогони ============================


class UsageCounter(BaseCallbackHandler):
    """Лічильник токенів LangGraph: LangChain кличе on_llm_end після кожного виклику моделі."""

    run_inline = True  # у тому самому потоці, що й граф: лічильники не потребують блокувань

    def __init__(self) -> None:
        self.calls = self.input_tokens = self.cached_tokens = self.output_tokens = 0

    def on_llm_end(self, response: Any, **kwargs: Any) -> None:
        usage = response.generations[0][0].message.usage_metadata or {}
        self.calls += 1
        self.input_tokens += usage.get("input_tokens", 0)
        self.cached_tokens += usage.get("input_token_details", {}).get("cache_read", 0) or 0
        self.output_tokens += usage.get("output_tokens", 0)


async def run_langgraph(question: Question, model_name: str) -> Run:
    """Поставити питання LangGraph-версії з чистого аркуша; експорт підтверджує approve_all."""
    tools = await get_sales_tools() + LOCAL_TOOLS
    graph = langgraph_mas.build_system(ChatOpenAI(model=model_name, temperature=0), tools, InMemorySaver())
    usage = UsageCounter()
    run_config = {**langgraph_mas.trace_config(question.text, "compare"), "callbacks": [usage]}
    state = {"messages": [HumanMessage(question.text)], "detail": DETAIL, "done": []}

    start = time.perf_counter()
    try:
        result = await langgraph_mas.run_question(graph, state, run_config, approve_all)
        answer = result["messages"][-1].content
    except Exception as e:  # noqa: BLE001 — прогін, що впав, теж результат: токени вже витрачено
        answer = f"Помилка: {e}"
    return Run(
        "langgraph",
        question.id,
        usage.calls,
        usage.input_tokens,
        usage.cached_tokens,
        usage.output_tokens,
        time.perf_counter() - start,
        is_correct(question, answer),
        answer,
    )


def run_crewai(question: Question, model_name: str) -> Run:
    """Поставити питання CrewAI-версії з чистого аркуша; експорт підтверджено наперед."""
    # Нова модель на кожен прогін: її лічильник токенів починається з нуля.
    llm = crewai_mas.LLM(model=f"openai/{model_name}", temperature=0)
    session = crewai_mas.Session(ask=lambda text: "так")
    tools = crewai_mas.sales_tools(llm)

    start = time.perf_counter()
    try:
        answer = crewai_mas.answer_question(question.text, session, tools, llm, DETAIL)
    except Exception as e:  # noqa: BLE001 — те саме, що в run_langgraph
        answer = f"Помилка: {e}"
    seconds = time.perf_counter() - start
    # Не CrewOutput.token_usage: модель у чотирьох агентів і менеджера спільна, і CrewAI додає її
    # лічильник пʼять разів (перевірено: 6 викликів показує як 30).
    usage = llm.get_token_usage_summary()
    return Run(
        "crewai",
        question.id,
        usage.successful_requests,
        usage.prompt_tokens,
        usage.cached_prompt_tokens,
        usage.completion_tokens,
        seconds,
        is_correct(question, answer),
        answer,
    )


def is_correct(question: Question, answer: str) -> bool:
    """Чи є у відповіді всі факти, а для експорту — ще й файл у теці експорту."""
    # Без пробілів: «8 657 842» і «8657842» — те саме число (нерозривні пробіли split теж прибирає).
    text = "".join(answer.split()).casefold()
    if question.export and not any(config.export_dir().glob("*.csv")):
        return False
    return all(fact in text for fact in question.facts)


# ============================ Звіт ============================


def code_lines(path: Path) -> int:
    """Рядки коду без порожніх, коментарів і докстрингів: інакше рахували б пояснення, а не код."""
    source = path.read_text(encoding="utf-8")
    docstrings: set[int] = set()
    for node in ast.walk(ast.parse(source)):
        may_have = isinstance(node, ast.Module | ast.ClassDef | ast.FunctionDef | ast.AsyncFunctionDef)
        if may_have and ast.get_docstring(node) is not None:
            docstrings |= set(range(node.body[0].lineno, node.body[0].end_lineno + 1))
    skipped = {tokenize.COMMENT, tokenize.NL, tokenize.NEWLINE, tokenize.INDENT, tokenize.DEDENT, tokenize.ENDMARKER}
    code: set[int] = set()
    for token in tokenize.generate_tokens(io.StringIO(source).readline):
        if token.type not in skipped:
            code |= set(range(token.start[0], token.end[0] + 1))
    return len(code - docstrings)


def report(runs: list[Run], model_name: str) -> str:
    """Таблиці для docs/comparison.md: виміри за питаннями й обсяг коду."""
    lines = [
        "# LangGraph і CrewAI: виміри",
        "",
        f"Модель {model_name}, temperature 0, рівень «детально», медіана прогонів. Експорт підтверджено",
        "автоматично, тож у часі немає очікування людини. Генерує `compare.py`, сирі виміри й відповіді —",
        "`comparison.json`.",
        "",
        "| Питання | Версія | Правильні | Виклики моделі | Вхідні токени | Вихідні токени | Час, с | Вартість, $ |",
        "|---|---|---|---|---|---|---|---|",
    ]
    for question in QUESTIONS:
        for framework in ("langgraph", "crewai"):
            group = [run for run in runs if (run.question, run.framework) == (question.id, framework)]
            if not group:
                continue
            row = summarize(group, PRICES[model_name])
            lines.append(
                f"| {question.id} | {framework} | {row['ok']} | {row['calls']:.0f} | {row['input_tokens']:.0f} "
                f"| {row['output_tokens']:.0f} | {row['seconds']:.1f} | {row['cost']:.4f} |"
            )
    notes = [run for run in runs if run.note]
    if notes:
        lines += [
            "",
            "Ручний перегляд відповідей:",
            *[f"- {run.question}, {run.framework}: {run.note}" for run in notes],
        ]
    root = config.PROJECT_ROOT
    lines += [
        "",
        "| Файл | Рядків коду (без коментарів і докстрингів) |",
        "|---|---|",
        f"| `langgraph_mas.py` | {code_lines(root / 'langgraph_mas.py')} |",
        f"| `sales_mas/langgraph_agent.py` — цикл агента для LangGraph | {code_lines(root / 'sales_mas' / 'langgraph_agent.py')} |",
        f"| `crewai_mas.py` | {code_lines(root / 'crewai_mas.py')} |",
        "",
        "Питання:",
        *[f"- {question.id}: {question.text}" for question in QUESTIONS],
        "",
    ]
    return "\n".join(lines)


def measure(model_name: str) -> list[Run]:
    """Усі прогони по черзі: ніщо не працює паралельно, тож час порівнюваний."""
    runs: list[Run] = []
    for repeat in range(REPEATS):
        for question in QUESTIONS:
            # Порядок версій чергуємо: кеш промптів OpenAI не має щоразу допомагати тій самій.
            versions = [lambda q: asyncio.run(run_langgraph(q, model_name)), lambda q: run_crewai(q, model_name)]
            for version in versions if repeat % 2 == 0 else reversed(versions):
                # Своя тека експорту: файл попереднього прогону не завадить і не зарахується.
                with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as folder:
                    os.environ["EXPORT_DIR"] = folder
                    run = version(question)
                runs.append(run)
                print(
                    f"{repeat + 1}/{REPEATS} {run.question:9} {run.framework:9} {'ok' if run.ok else 'НІ':2} "
                    f"{run.calls:3} викликів {run.input_tokens:6} + {run.output_tokens:5} токенів {run.seconds:5.1f} с",
                    flush=True,
                )
                # Після кожного прогону: перерваний замір не губить уже оплаченого.
                rows = [asdict(item) for item in runs]
                data = {"model": model_name, "runs": rows}
                RUNS_PATH.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding="utf-8")
    return runs


def main() -> None:
    """Виміряти обидві версії або (--report) перескласти звіт зі збережених вимірів."""
    # Трасування вимкнено для обох — до load_dotenv, бо він заданих змінних не перезаписує.
    os.environ["LANGSMITH_TRACING"] = "false"
    load_dotenv()
    if "--report" in sys.argv[1:]:
        saved = json.loads(RUNS_PATH.read_text(encoding="utf-8"))
        model_name, runs = saved["model"], [Run(**row) for row in saved["runs"]]
    else:
        model_name = os.getenv("OPENAI_MODEL")
        if model_name not in PRICES:
            sys.exit(f"OPENAI_MODEL={model_name}: немає ціни в PRICES (compare.py)")
        runs = measure(model_name)
    REPORT_PATH.write_text(report(runs, model_name), encoding="utf-8")
    print(f"Звіт: {REPORT_PATH}")


if __name__ == "__main__":
    main()
