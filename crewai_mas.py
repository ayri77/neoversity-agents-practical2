"""Той самий кейс продажів у CrewAI (крок 7): менеджер, чотири агенти, той самий MCP-сервер.

Правила — ті самі, що в LangGraph-версії, і з тих самих модулів (guardrails, hitl, permissions,
validation): тут лише спосіб, яким їх підключено до CrewAI.

Карта модуля (крок, що її зробить):
    Session                                            ✅ 7а   памʼять діалогу: done, відмова людини, ask; 7в — history
    guarded_call(agent, tool, args, session, execute)  ✅ 7а   усі перевірки навколо одного виклику інструмента
    GuardedTool                                        ✅ 7а   інструмент CrewAI, що працює через guarded_call; 7г — через traced_call
    guarded_tools(agent, tools, session)               ✅ 7б   інструменти агента, кожен в обгортці
    make_agent(name, tools, session, llm) -> Agent     ✅ 7б   один робочий агент
    build_crew(tools, session, llm, detail) -> Crew    ✅ 7б   чотири агенти, менеджер і завдання
    format_history(history) -> str                     ✅ 7в   попередні питання й відповіді текстом для завдання
    answer_question(question, session, ...) -> str     ✅ 7в   одне питання: перевірка входу → Crew → redact_pii
    sales_tools(llm)                                   ✅ 7в   інструменти MCP-сервера через CrewAI
    main()                                             ✅ 7в   чат у консолі
    setup_tracing()                                    ✅ 7г   CrewAI і виклики OpenAI → LangSmith
    trace_attributes(question, *tags) -> dict          ✅ 7г   підпис запуску: назва, мітки, питання
    traced_call(agent, tool, args, session, execute)   ✅ 7г   guarded_call із записом у trace

Чому обгортка, а не хук before_tool_call: заборону хука модель бачить як «Tool execution blocked by
hook» без причини, а наш конверт помилки пояснює, що виправити.

Запуск діалогу: python crewai_mas.py (потрібен .env з OPENAI_API_KEY і OPENAI_MODEL).
"""

from __future__ import annotations

import json
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from dotenv import load_dotenv
from langsmith.integrations.otel import OtelSpanProcessor
from opentelemetry import trace
from opentelemetry.instrumentation.crewai import CrewAIInstrumentor
from opentelemetry.instrumentation.openai import OpenAIInstrumentor
from opentelemetry.sdk.trace import TracerProvider

# До імпорту crewai: інакше фреймворк надсилає власну телеметрію розробникам CrewAI.
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
# Власний trace CrewAI теж вимкнено: трасуємо в LangSmith (крок 7г).
os.environ["CREWAI_TRACING_ENABLED"] = "false"

from crewai import LLM, Agent, Crew, Process, Task
from crewai.events.event_listener import EventListener
from crewai.llms.base_llm import BaseLLM
from crewai.mcp import MCPServerStdio
from crewai.tools import BaseTool

import config
import envelope
import guardrails
import hitl
import permissions
import prompts
import validation
from terminal import greeting, handle_command

# Стеля кроків менеджера: останній запобіжник від нескінченних доручень, двійник MAX_HOPS.
MANAGER_MAX_ITER = 12

# Звідси беремо відрізки trace (span). Поки setup_tracing не викликано, нічого нікуди не записується.
TRACER = trace.get_tracer("practical-2-sales-mas")


@dataclass
class Session:
    """Те, що в LangGraph лежить у стані графа: у CrewAI спільного стану немає, тож тримаємо самі.

    Один обʼєкт на діалог, його бачать усі обгортки інструментів.
    """

    # Запитати людину: отримує текст запиту, повертає її відповідь. У терміналі — input (крок 7в).
    ask: Callable[[str], str]
    # Успішні виклики за діалог: {"tool": ..., "period": ...} — для правила А.
    done: list[dict] = field(default_factory=list)
    # Людина вже сказала «ні» в цьому питанні; answer_question скидає на початку кожного (крок 7в).
    export_rejected: bool = False
    # Попередні (питання, відповідь) — у LangGraph це messages у стані. Відхилених питань тут немає.
    history: list[tuple[str, str]] = field(default_factory=list)


def guarded_call(agent: str, tool: str, args: dict, session: Session, execute: Callable[[dict], str]) -> str:
    """Один виклик інструмента з усіма перевірками — CrewAI-двійник make_tool_guard.

    execute(args) -> str виконує справжній інструмент. Будь-яка відмова — envelope.error(причина),
    і execute тоді не викликається (крім кроку 4: там відповідь уже є, але моделі її не показуємо).

    1. guardrails.check_tool_call(agent, tool, args) — allowlist і аргументи.
    2. Лише для export_dashboard, по черзі:
       а) session.export_rejected → відмова hitl.REJECTED: «ні» остаточне, вдруге не питаємо;
       б) guardrails.check_export_ready(session.done, args["period"]) — правило А;
       в) request = hitl.export_request(args, session.done); файл request["path"] уже є →
          validation.export_exists_error(імʼя файлу);
       г) відповідь людини — session.ask(hitl.describe(request)); якщо не hitl.is_approved →
          session.export_rejected = True і відмова hitl.REJECTED.
    3. reply = execute(args).
    4. Лише для calculate_kpis: guardrails.check_kpi_result(reply).
    5. guardrails.completed_call(tool, reply) — якщо не None, дописати в session.done. Повернути reply.
    """
    problem = guardrails.check_tool_call(agent, tool, args)
    if problem:
        return envelope.error(problem)

    if tool == "export_dashboard":
        if session.export_rejected:
            return envelope.error(hitl.REJECTED)
        problem = guardrails.check_export_ready(session.done, args["period"])
        if problem:
            return envelope.error(problem)
        request = hitl.export_request(args, session.done)
        target = Path(request["path"])
        if target.exists():
            return envelope.error(validation.export_exists_error(target.name))
        # HITL: програма просто чекає на цьому рядку. Паузу ніде не збережено — на відміну від
        # interrupt() з checkpointer у LangGraph, Ctrl+C тут губить запит.
        answer = session.ask(hitl.describe(request))
        if not hitl.is_approved(answer):
            session.export_rejected = True
            return envelope.error(hitl.REJECTED)

    reply = execute(args)

    # Після виклику: замість порожніх чи неузгоджених чисел модель бачить причину, а в done їх немає.
    if tool == "calculate_kpis":
        problem = guardrails.check_kpi_result(reply)
        if problem:
            return envelope.error(problem)

    call = guardrails.completed_call(tool, reply)
    if call is not None:
        session.done.append(call)
    return reply


def setup_tracing() -> None:
    """Увімкнути trace у LangSmith, якщо LANGSMITH_TRACING=true. Кличе main, після load_dotenv.

    LangGraph пише в LangSmith сам, а CrewAI — ні: його кроки записує стандарт OpenTelemetry, а
    OtelSpanProcessor відправляє їх у той самий проєкт, що й LangGraph-версія.
    """
    if os.getenv("LANGSMITH_TRACING", "").lower() != "true":
        return
    api_key = os.getenv("LANGSMITH_API_KEY")
    if not api_key:
        sys.exit("LANGSMITH_TRACING=true, але не задано LANGSMITH_API_KEY у .env")

    provider = TracerProvider()
    provider.add_span_processor(
        OtelSpanProcessor(
            api_key=api_key,
            project=os.getenv("LANGSMITH_PROJECT") or None,
            url=os.getenv("LANGSMITH_ENDPOINT") or None,
        )
    )
    trace.set_tracer_provider(provider)
    # Перший записує Crew, завдання й агентів, другий — виклики моделі з токенами.
    # Викликів інструментів не записує жоден — для них traced_call.
    CrewAIInstrumentor().instrument(tracer_provider=provider)
    OpenAIInstrumentor().instrument(tracer_provider=provider)


def trace_attributes(question: str, *tags: str) -> dict[str, str]:
    """Підпис запуску для LangSmith — двійник trace_config. Кличе main для кореневого відрізка.

    Повертає словник із трьох рядків:
        "langsmith.trace.name" — перші config.RUN_NAME_CHARS символів питання (назва в списку);
        "langsmith.span.tags"  — "crewai" і всі tags через кому без пробілів: "crewai,terminal";
        "input.value"          — питання повністю.
    """
    return {
        "langsmith.trace.name": question[: config.RUN_NAME_CHARS],
        "langsmith.span.tags": ",".join(["crewai", *tags]),
        "input.value": question,
    }


def traced_call(agent: str, tool: str, args: dict, session: Session, execute: Callable[[dict], str]) -> str:
    """guarded_call із записом у trace: що просила модель і що отримала, зокрема причину відмови.

    Кличе GuardedTool; аргументи — ті самі, що в guarded_call.
    1. Відкрити відрізок: with TRACER.start_as_current_span(tool, attributes={...}) as span:
       attributes: "langsmith.span.kind" — "tool"; "input.value" — args рядком JSON (ensure_ascii=False).
    2. Усередині: reply = guarded_call(...); span.set_attribute("output.value", reply).
    3. Повернути reply без змін.
    """
    attributes = {"langsmith.span.kind": "tool", "input.value": json.dumps(args, ensure_ascii=False)}
    with TRACER.start_as_current_span(tool, attributes=attributes) as span:
        reply = guarded_call(agent, tool, args, session, execute)
        # Відмова теж потрапляє сюди: у trace видно причину, а не лише те, що модель спробувала ще раз.
        span.set_attribute("output.value", reply)
    return reply


class GuardedTool(BaseTool):
    """Інструмент для агента CrewAI: назва, опис і схема — від справжнього, виклик — через traced_call і guarded_call."""

    agent_name: str
    # Any: pydantic інакше перевіряв би ці обʼєкти, а session має лишитися тим самим обʼєктом для всіх.
    session: Any
    inner: Any

    def _run(self, **kwargs: Any) -> str:
        return traced_call(self.agent_name, self.name, kwargs, self.session, lambda args: str(self.inner.run(**args)))


def guarded_tools(agent: str, tools: list[BaseTool], session: Session) -> list[BaseTool]:
    """Інструменти, дозволені агенту, кожен в обгортці GuardedTool. Кличе make_agent.

    tools — інструменти MCP від CrewAI. Їхній .name має довгий префікс із шляхом до сервера, а
    справжнє імʼя ("calculate_kpis") — в .original_tool_name; обгортці даємо саме його.
    1. Обгорнути кожен: GuardedTool(name=..., description=..., args_schema=..., agent_name=agent,
       session=session, inner=<сам інструмент>); description й args_schema — від інструмента.
    2. Повернути permissions.tools_for(agent, <обгорнуті>): лише дозволені цьому агенту.
    """
    wrapped = []
    for tool in tools:
        wrapped.append(
            GuardedTool(
                name=tool.original_tool_name,
                description=tool.description,
                args_schema=tool.args_schema,
                agent_name=agent,
                session=session,
                inner=tool,
            )
        )

    return permissions.tools_for(agent, wrapped)


def make_agent(name: str, tools: list[BaseTool], session: Session, llm: BaseLLM | str) -> Agent:
    """Робочий агент CrewAI. Кличе build_crew — по разу на кожного з чотирьох.

    Agent(role=name, goal=prompts.CREW_GOALS[name],
          backstory=prompts.AGENT_PROMPTS[name] з підставленим today=config.today(),
          tools=guarded_tools(...), llm=llm, allow_delegation=False)
    role — саме імʼя: за ним менеджер знаходить, кому доручити.
    """
    return Agent(
        role=name,
        goal=prompts.CREW_GOALS[name],
        backstory=prompts.AGENT_PROMPTS[name].format(today=config.today()),
        tools=guarded_tools(name, tools, session),
        llm=llm,
        allow_delegation=False,
    )


def build_crew(tools: list[BaseTool], session: Session, llm: BaseLLM | str, detail: str) -> Crew:
    """Зібрати систему на одне питання; kickoff кличе answer_question.

    1. agents — make_agent для кожного імені з prompts.AGENT_PROMPTS.
    2. manager — Agent(role="supervisor", goal=prompts.CREW_GOALS["supervisor"],
       backstory=prompts.CREW_MANAGER_PROMPT з today=config.today() і
       detail=prompts.DETAIL_LEVELS[detail], llm=llm, allow_delegation=True,
       max_iter=MANAGER_MAX_ITER). Без tools: CrewAI менеджеру власних не дозволяє.
    3. task — Task(description=prompts.CREW_TASK, expected_output=prompts.CREW_EXPECTED_OUTPUT).
       Без agent: тоді менеджер обирає, кому доручити, з усіх чотирьох.
    4. Crew(agents=agents, tasks=[task], process=Process.hierarchical, manager_agent=manager).
    """
    agents = [make_agent(name, tools, session, llm) for name in prompts.AGENT_PROMPTS]
    manager = Agent(
        role="supervisor",
        goal=prompts.CREW_GOALS["supervisor"],
        backstory=prompts.CREW_MANAGER_PROMPT.format(today=config.today(), detail=prompts.DETAIL_LEVELS[detail]),
        llm=llm,
        allow_delegation=True,
        max_iter=MANAGER_MAX_ITER,
    )
    task = Task(
        description=prompts.CREW_TASK,
        expected_output=prompts.CREW_EXPECTED_OUTPUT,
    )
    return Crew(
        agents=agents,
        tasks=[task],
        process=Process.hierarchical,
        manager_agent=manager,
    )


def format_history(history: list[tuple[str, str]]) -> str:
    """Попередня розмова текстом — для {history} у prompts.CREW_TASK. Кличе answer_question.

    На кожну пару (питання, відповідь) — два рядки:
        Користувач: <питання>
        Асистент: <відповідь>
    Усі рядки — через "\\n", без переносу в кінці. Порожня історія → "немає".
    """
    if not history:
        return "немає"
    lines = [f"Користувач: {question}\nАсистент: {answer}" for question, answer in history]
    return "\n".join(lines)


def answer_question(question: str, session: Session, tools: list[BaseTool], llm: BaseLLM | str, detail: str) -> str:
    """Одне питання від входу до відповіді. Кличе main.

    1. guardrails.detect_injection(question) знайшов причину → повернути prompts.INJECTION_REFUSAL.
       Crew не збираємо і в session.history нічого не пишемо: інакше наступне питання понесло б
       атаку моделі разом з історією.
    2. session.export_rejected = False: «ні» діяло лише в попередньому питанні.
    3. crew = build_crew(tools, session, llm, detail)
       result = crew.kickoff(inputs={"history": format_history(session.history), "question": question})
    4. answer = guardrails.redact_pii(result.raw) — текст відповіді без контактів покупців.
    5. note = guardrails.export_note(question, answer, <виклики цього питання>) — якщо не None, дописати
       до answer через порожній рядок ("\\n\\n"). Виклики цього питання — хвіст session.done: те, що
       зʼявилося після kickoff; довжину списку запамʼятай до нього (крок 7д).
    6. Дописати (question, answer) у session.history; повернути answer.
    """
    # Причину відмови користувачу не показуємо: вона підказала б, як обійти перевірку.
    if guardrails.detect_injection(question):
        return prompts.INJECTION_REFUSAL
    session.export_rejected = False
    crew = build_crew(tools, session, llm, detail)
    history = format_history(session.history)
    # done — за весь діалог; виклики саме цього питання — те, що зʼявиться після цієї позиції.
    known = len(session.done)
    result = crew.kickoff(inputs={"history": history, "question": question})
    # В історію — вже без контактів: інакше наступне питання знову понесло б їх моделі.
    answer = guardrails.redact_pii(result.raw)
    note = guardrails.export_note(question, answer, session.done[known:])
    if note:
        answer += f"\n\n{note}"
    session.history.append((question, answer))
    return answer


def sales_tools(llm: BaseLLM | str) -> list[BaseTool]:
    """Інструменти MCP-сервера продажів як інструменти CrewAI. Кличе main, один раз за діалог."""
    # Без цього CrewAI друкує рамку про кожне підключення до сервера; далі те саме робить Crew(verbose=False).
    EventListener().formatter.verbose = False
    # Серверу — лише системний мінімум (його додає CrewAI) і наші змінні, без OPENAI_API_KEY.
    server = MCPServerStdio(command=sys.executable, args=[config.SERVER_PATH], env=config.server_env())
    # У CrewAI інструменти MCP видає агент, тож беремо тимчасового: список далі ділить guarded_tools.
    loader = Agent(role="tools", goal="tools", backstory="tools", llm=llm)
    return loader.get_mcp_tools([server])


def ask_in_terminal(text: str) -> str:
    """Session.ask для терміналу: показати запит людині й прочитати відповідь."""
    print(text)
    return input("> ").strip()


def main() -> None:
    """Діалог із CrewAI-версією в консолі: порожній рядок або exit — вихід."""
    load_dotenv()
    model_name = os.getenv("OPENAI_MODEL")
    if not model_name:
        sys.exit("Не задано OPENAI_MODEL у .env (див. .env.example)")

    setup_tracing()
    llm = LLM(model=f"openai/{model_name}", temperature=0)
    session = Session(ask=ask_in_terminal)
    tools = sales_tools(llm)

    mode = prompts.DEFAULT_DETAIL
    print(greeting("CrewAI, без версії", mode))
    while True:
        question = input("> ").strip()
        if question.startswith("/"):
            mode, message = handle_command(question, mode)
            print(message)
            continue
        if question in ("", "exit"):
            break
        known = len(session.done)
        # Кореневий відрізок: усе, що Crew зробить для цього питання, вкладеться в нього одним деревом.
        with TRACER.start_as_current_span("question", attributes=trace_attributes(question, "terminal")) as span:
            answer = answer_question(question, session, tools, llm, mode)
            span.set_attribute("output.value", answer)
        # Хто й що успішно викликав: у LangGraph ту саму роль грають підписані репліки агентів.
        for call in session.done[known:]:
            print(f"  · {call['tool']} {call['period']}")
        print(answer)


if __name__ == "__main__":
    main()
