"""Той самий кейс продажів у CrewAI (крок 7): менеджер, чотири агенти, той самий MCP-сервер.

Правила — ті самі, що в LangGraph-версії, і з тих самих модулів (guardrails, hitl, permissions,
validation): тут лише спосіб, яким їх підключено до CrewAI.

Карта модуля (крок, що її зробить):
    Session                                            ✅ 7а   памʼять діалогу: done, відмова людини, ask
    guarded_call(agent, tool, args, session, execute)  ✅ 7а   усі перевірки навколо одного виклику інструмента
    GuardedTool                                        ✅ 7а   інструмент CrewAI, що працює через guarded_call
    guarded_tools(agent, tools, session)               ✅ 7б   інструменти агента, кожен в обгортці
    make_agent(name, tools, session, llm) -> Agent     ✅ 7б   один робочий агент
    build_crew(tools, session, llm, detail) -> Crew    ✅ 7б   чотири агенти, менеджер і завдання
    main()                                             ⏳ 7в
    trace у LangSmith                                  ⏳ 7г

Чому обгортка, а не хук before_tool_call: заборону хука модель бачить як «Tool execution blocked by
hook» без причини, а наш конверт помилки пояснює, що виправити.
"""

from __future__ import annotations

import os
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# До імпорту crewai: інакше фреймворк надсилає власну телеметрію розробникам CrewAI.
os.environ["CREWAI_DISABLE_TELEMETRY"] = "true"
# Власний trace CrewAI теж вимкнено: трасуємо в LangSmith (крок 7г).
os.environ["CREWAI_TRACING_ENABLED"] = "false"

from crewai import Agent, Crew, Process, Task
from crewai.llms.base_llm import BaseLLM
from crewai.tools import BaseTool

import config
import envelope
import guardrails
import hitl
import permissions
import prompts
import validation

# Стеля кроків менеджера: останній запобіжник від нескінченних доручень, двійник MAX_HOPS.
MANAGER_MAX_ITER = 12


@dataclass
class Session:
    """Те, що в LangGraph лежить у стані графа: у CrewAI спільного стану немає, тож тримаємо самі.

    Один обʼєкт на діалог, його бачать усі обгортки інструментів.
    """

    # Запитати людину: отримує текст запиту, повертає її відповідь. У терміналі — input (крок 7в).
    ask: Callable[[str], str]
    # Успішні виклики за діалог: {"tool": ..., "period": ...} — для правила А.
    done: list[dict] = field(default_factory=list)
    # Людина вже сказала «ні» в цьому питанні; main скидає перед наступним (крок 7в).
    export_rejected: bool = False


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


class GuardedTool(BaseTool):
    """Інструмент для агента CrewAI: назва, опис і схема — від справжнього, виклик — через guarded_call."""

    agent_name: str
    # Any: pydantic інакше перевіряв би ці обʼєкти, а session має лишитися тим самим обʼєктом для всіх.
    session: Any
    inner: Any

    def _run(self, **kwargs: Any) -> str:
        return guarded_call(self.agent_name, self.name, kwargs, self.session, lambda args: str(self.inner.run(**args)))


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
    """Зібрати систему на одне питання; main далі кличе crew.kickoff(inputs={"history", "question"}).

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
