"""Мультиагентна система продажів: супервізор, чотири робочі агенти й фінальна відповідь (крок 3).

Схема «зірка»: супервізор обирає агента, агент виконує доручення й повертає керування
супервізору, і так доти, доки супервізор не скаже FINISH. Тоді фінальну відповідь
користувачу пише окремий вузол respond.

Хто що робить:
- decide (модель) лише вирішує, кого кликати, і повертає Route — дані, а не перехід;
- вузол supervisor (наш код) перетворює Route на Command, рахує hops і стежить за лімітом;
- рушій LangGraph виконує Command: застосовує update і переходить до вузла goto.

decide, workers і respond передаються в build_mas ззовні: у тестах це заглушки, тож
маршрутизацію видно без жодної моделі, а build_system підставляє справжні — модель-супервізора,
підграфи build_agent і підграф відповіді з format_numbers. Сам build_mas від цього не змінюється.

Карта модуля (крок, що її зробив):
    AGENTS, FINISH, MAX_HOPS, Route, MasState   ✅ 3.2   константи й форма стану
    input_guard(state)                          ✅ 4.2а  вхідний guardrail: інʼєкція → відмова кодом
    successful_calls(messages)                  ✅ 4.3в  успішні виклики інструментів → done
    supervisor(state, decide)                   ✅ 3.2   вузол «кого кликати далі»; ✅ 4.3г — повтор доручення → respond
    make_worker(name, agent)                    ✅ 3.3а  підграф агента → вузол; ✅ 4.3в — передає й доповнює done
    build_mas(decide, workers, respond)         ✅ 3.2   зʼєднує вузли ребрами
    make_decide(model)                          ✅ 3.3б  мозок супервізора (модель → Route)
    make_respond(agent)                         ✅ 3.3б  фінальна відповідь користувачу; 4.2г — redact_pii
    ask_in_terminal(text) -> str                ✅ 5в   показати запит людині й прочитати відповідь
    main()                                      ✅ 5в   AsyncSqliteSaver, thread_id на питання, run_question
    успішний експорт завершує питання           ✅ 5в   поле exported: worker ставить, supervisor → respond
    export_rejected(messages) -> bool           ✅ 5в   чи людина відхилила експорт у підграфі
    run_question(graph, state, config, ask)     ✅ 5в   + «ні» остаточне в межах питання   питання до кінця, з підтвердженнями людини
    trace_config(name, *tags) -> dict           ✅ 6а   thread_id + назва й мітки запуску для LangSmith
    build_mas(..., checkpointer)                ✅ 5в   граф зберігає стан і переживає паузу interrupt
    make_tool_guard(agent)                      ✅ 4.2в  перехоплювач викликів інструментів агента; ✅ 4.3б — доменні правила; ✅ 5б — HITL на експорт
    build_system(model, tools)                  ✅ 3.3в  збирає все разом; промпти — prompts.AGENT_PROMPTS
    main()                                      ✅ 3.3   чат у консолі, як на кроці 2; ✅ 4.3г — переносить done

Хто кого викликає:
    main → build_system:
        build_agent + make_worker   — для кожного з чотирьох агентів
        build_agent + make_respond  — фінальна відповідь
        make_decide                 — мозок супервізора
        build_mas                   — зʼєднати все в граф

Запуск діалогу: python langgraph_mas.py (потрібен .env з OPENAI_API_KEY і OPENAI_MODEL).
"""

from __future__ import annotations

import asyncio
import json
import os
import sys
import uuid
from collections.abc import Awaitable, Callable
from functools import partial
from pathlib import Path
from typing import Literal

from dotenv import load_dotenv
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.runnables import Runnable
from langchain_core.tools import BaseTool
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt.tool_node import AsyncToolCallWrapper, ToolCallRequest
from langgraph.types import Command, interrupt
from pydantic import BaseModel

import config
import envelope
import guardrails
import hitl
import prompts
import validation
from langgraph_agent import LOCAL_TOOLS, build_agent, get_sales_tools, greeting, handle_command
from permissions import tools_for

# Робочі агенти варіанта 6. Супервізор — не агент у цьому списку: він лише маршрутизує.
AGENTS = ("data_loader", "sales_analyst", "anomaly_detector", "report_reviewer")

# Слово моделі «роботу завершено». Куди воно веде, вирішує код: зараз — у respond,
# згодом спершу до report_reviewer, якщо числа ще ніхто не перевірив.
FINISH = "FINISH"

# Скільки разів за одне питання супервізор може передати роботу агенту. Власний ліміт,
# бо вбудований recursion_limit LangGraph (10 007 кроків) від петлі «супервізор ↔ агент» не врятує.
# Маршрут 2 (повний аналіз з експортом) — 5 передач; 8 лишає запас на повтор після ревʼюера.
MAX_HOPS: int = 8


class Route(BaseModel):
    """Рішення супервізора: кого кликати далі й що йому доручити.

    Literal не дає моделі вигадати агента: значення поза списком не пройде валідацію схеми.
    """

    next: Literal[*AGENTS, FINISH]
    task: str = ""


class MasState(MessagesState):
    """Стан мультиагентного графа: розмова плюс службові поля супервізора."""

    detail: str  # рівень деталізації відповіді (short / detailed)
    task: str  # доручення поточному агенту з останнього Route
    hops: int  # скільки разів супервізор уже передав роботу агенту
    blocked: str  # причина, з якої input_guard зупинив питання (крок 4.2а); немає — вхід чистий
    # Успішні виклики інструментів за сесію: [{"tool", "period"}] (крок 4.3в). Доповнюють агенти,
    # між питаннями переносить main, читає guard перед export_dashboard. Не скидається (крок 4.3г):
    # відповідь-продовження («назви файл …») — нове питання, а перевірки за період ті самі.
    done: list[dict]
    # Кому супервізор востаннє передав роботу в цьому питанні (крок 4.3г): той самий агент із тим
    # самим task поспіль — повтор. main його не передає, тож кожне питання починає без нього.
    agent: str
    # Людина відхилила експорт у цьому питанні (крок 5в): ставить make_worker, читає supervisor —
    # і одразу йде в respond. main не передає, тож кожне питання починає з False.
    export_rejected: bool
    # Експорт у цьому питанні вже виконано (крок 5в): ставить make_worker, читає supervisor — і одразу
    # йде в respond. Один експорт на питання; main не передає, тож кожне питання починає з False.
    exported: bool


Decide = Callable[[MasState], Awaitable[Route]]
Node = Callable[[MasState], Awaitable[dict]]


def input_guard(state: MasState) -> Command:
    """Вхідний guardrail: перевірити останнє питання користувача до будь-якої моделі.

    Інʼєкція → відмова кодом (prompts.INJECTION_REFUSAL) і кінець графа: питання не бачить ні
    супервізор, ні агенти, ні respond. Причина — у полі blocked, його видно в trace.
    Чисте питання → до супервізора.
    """
    # Перевіряємо лише останнє питання: раніші вже пройшли перевірку свого часу, і стара атака
    # з відмовою в історії не має блокувати нові чисті питання.
    for message in reversed(state["messages"]):
        if isinstance(message, HumanMessage):
            reason = guardrails.detect_injection(message.content)
            if reason:
                update = {
                    "messages": [AIMessage(prompts.INJECTION_REFUSAL)],
                    "blocked": reason,
                }
                return Command(goto=END, update=update)
            break

    return Command(goto="supervisor")


async def supervisor(state: MasState, decide: Decide) -> Command:
    """Вузол супервізора: питає decide, кого кликати, і перетворює відповідь на перехід.

    Повідомлень у розмову не додає: рішення — це дані для коду, а не репліка користувачу.
    Ідучи в respond, лишає в task, навіщо його кличуть: відповісти, перепитати чи сказати,
    що відповідь неповна.
    """
    # Відмова людини — першою, навіть до ліміту: після «ні» модель за правилом «числа є, експорту
    # немає» знову кликала ревʼюера (живий прогін 19.12, шість кроків до MAX_HOPS).
    if state.get("export_rejected"):
        return Command(goto="respond", update={"task": prompts.EXPORT_REJECTED_TASK})
    # Так само після успішного експорту: модель знову кликала ревʼюера, і людину питали вдруге.
    if state.get("exported"):
        return Command(goto="respond", update={"task": prompts.EXPORTED_TASK})

    hops = state.get("hops", 0)

    # Ліміт перевіряємо до виклику decide: зайвий виклик моделі нічого б не змінив.
    # Доручення про обрив пише код, а не модель: на цьому кроці модель і не викликається.
    if hops >= MAX_HOPS:
        return Command(goto="respond", update={"task": prompts.HOP_LIMIT_TASK})

    route = await decide(state)
    if route.next == FINISH:
        # Пишемо й порожнє task: інакше respond прочитав би старе доручення агента як своє.
        # Непорожнє — що уточнити в користувача (правило «бракує періоду» з промпта супервізора).
        return Command(goto="respond", update={"task": route.task})
    # Те саме доручення тому самому агенту вдруге поспіль — система не просувається (живий прогін
    # 19.12 так згаяв чотири кроки). Код, а не промпт: «не повторюйся» модель уже порушила.
    if route.next == state.get("agent") and route.task == state.get("task"):
        return Command(goto="respond", update={"task": prompts.REPEAT_TASK})

    return Command(goto=route.next, update={"task": route.task, "hops": hops + 1, "agent": route.next})


def successful_calls(messages: list[BaseMessage]) -> list[dict]:
    """Успішні виклики інструментів у повідомленнях підграфа: [{"tool": ..., "period": ...}, ...].

    Береться кожне ToolMessage, чий text — конверт {"status": "ok", "data": {..., "period": ...}}:
    tool — message.name (його ставить ToolNode), period — data["period"] (сервер його вже
    нормалізував, напр. "2026-Q1"). Порядок — як у messages, повтори лишаються. Пропускаються:
    інші типи повідомлень, текст не JSON, JSON не словник (format_numbers повертає список),
    status не "ok" (і відмови guardrails), data без "period". Читає make_worker (крок 4.3в), а
    done зі стану — guard перед export_dashboard (check_export_ready, крок 4.3б).
    """
    tools_done = []
    for message in messages:
        if not isinstance(message, ToolMessage):
            continue
        # text, а не content: адаптер MCP кладе в content список блоків.
        try:
            reply = json.loads(message.text)
        except json.JSONDecodeError:
            continue
        # .get, а не []: чужий JSON без конверта (status, data) — не помилка, а просто не наш виклик.
        if not isinstance(reply, dict) or reply.get("status") != "ok":
            continue
        data = reply.get("data")
        if not isinstance(data, dict) or not data.get("period"):
            continue
        tools_done.append({"tool": message.name, "period": data["period"]})
    return tools_done


def export_rejected(messages: list[BaseMessage]) -> bool:
    """Чи людина відхилила експорт у цих повідомленнях підграфа (крок 5в).

    True — є ToolMessage з name "export_dashboard", чий text — конверт помилки саме з
    hitl.REJECTED: {"status": "error", "error": hitl.REJECTED}. Інші відмови (правило А, allowlist,
    аргументи), успішний експорт, інші інструменти, текст не JSON — False. Читає make_worker.
    """
    # Обидві сторони — через json.loads: формат конверта знає лише envelope.
    rejection = json.loads(envelope.error(hitl.REJECTED))
    for message in messages:
        if not isinstance(message, ToolMessage) or message.name != "export_dashboard":
            continue
        try:
            reply = json.loads(message.text)
        except json.JSONDecodeError:
            continue
        if reply == rejection:
            return True
    return False


def make_worker(name: str, agent: Runnable) -> Node:
    """Обгорнути підграф агента (build_agent) у вузол графа MAS.

    Фабрика: викликається раз на агента й повертає вузол, що памʼятає свої name і agent
    (замикання). Вузол вирішує, що агент отримує і що повертає в спільну розмову.
    """

    async def worker(state: MasState) -> dict:
        # Агент бачить лише останнє питання користувача — не переказ супервізора й не репліки
        # інших агентів: так немає «зіпсованого телефону», і чужа робота не відволікає.
        # Шукаємо з кінця: після питання в розмові можуть стояти відповіді агентів.
        # Питання в розмові є завжди: з нього граф і починається.
        for message in reversed(state["messages"]):
            if isinstance(message, HumanMessage):
                messages = [message]
                break

        # Доручення підписане іменем supervisor, щоб модель відрізняла його від слів користувача.
        task = state.get("task")
        if task:
            messages.append(HumanMessage(task, name="supervisor"))

        payload = {
            "messages": messages,
            # Без detail вузол моделі з кроку 2 впаде на state["detail"].
            "detail": state.get("detail", prompts.DEFAULT_DETAIL),
            # Копія: що б підграф не зробив зі своїм списком, done у стані MAS не зміниться.
            "done": [*state.get("done", [])],
        }
        result = await agent.ainvoke(payload)
        # Успішні виклики цього агента — і для done, і для прапорця exported.
        calls = successful_calls(result["messages"])

        # У спільну розмову — лише фінальна репліка, підписана іменем агента: виклики інструментів
        # лишаються в підграфі, а супервізор і код бачать, хто що сказав.
        return {
            "messages": [AIMessage(result["messages"][-1].content, name=name)],
            # Увесь список, а не лише нове: у done немає редʼюсера, значення замінюється цілком.
            "done": [*state.get("done", []), *calls],
            # Раз виставлена — лишається: "or", а не значення за замовчуванням у get.
            "export_rejected": state.get("export_rejected", False) or export_rejected(result["messages"]),
            "exported": state.get("exported", False) or any(call["tool"] == "export_dashboard" for call in calls),
        }

    return worker


def build_mas(decide: Decide, workers: dict[str, Node], respond: Node, checkpointer: BaseCheckpointSaver | None = None):
    """Зібрати граф «зірка»: START → input_guard → supervisor ⇄ агенти, supervisor → respond → END.

    Набір workers мусить точно збігатися з AGENTS: описку чи забутого агента ловимо
    під час збирання, а не посеред розмови з користувачем.
    checkpointer (крок 5в) — куди граф зберігає стан: без нього interrupt() у guard не має куди
    покласти паузу. None — граф без памʼяті між викликами (тести, red_team без HITL).
    """
    unknown_agents = []
    for name in workers:
        if name not in AGENTS:
            unknown_agents.append(name)
    if unknown_agents:
        raise ValueError(f"Невідомі агенти: {', '.join(unknown_agents)}")

    missing_agents = []
    for name in AGENTS:
        if name not in workers:
            missing_agents.append(name)
    if missing_agents:
        raise ValueError(f"Бракує агентів: {', '.join(missing_agents)}")

    builder = StateGraph(MasState)

    # Перший вузол — вхідний guardrail: питання з інʼєкцією не дійде до жодної моделі.
    builder.add_node("input_guard", input_guard, destinations=("supervisor", END))
    # partial «вшиває» decide у вузол: LangGraph викликає вузол лише зі state.
    # destinations потрібні тільки для малюнка графа: переходи робить Command, а не ребра.
    builder.add_node(
        "supervisor",
        partial(supervisor, decide=decide),
        destinations=(*AGENTS, "respond"),
    )
    for name, agent in workers.items():
        builder.add_node(name, agent)
    builder.add_node("respond", respond)

    builder.add_edge(START, "input_guard")
    # Після будь-якого агента керування завжди повертається до супервізора.
    for name in workers:
        builder.add_edge(name, "supervisor")
    builder.add_edge("respond", END)

    return builder.compile(checkpointer=checkpointer)


# ============================ Збирання системи (крок 3.3) ============================
# Збирали «ходячим скелетом»: спершу все із заглушками, що вже працювали разом, потім заглушки
# замінювали по одній (3.3а–3.3в). Тепер кожна функція нижче — справжня.


def make_decide(model: BaseChatModel) -> Decide:
    """Мозок супервізора: прочитати розмову й вирішити, кого кликати далі.

    Модель повертає не текст, а Route: Literal у схемі не дає їй вигадати агента. Перевіряти
    рішення й робити перехід — справа вузла supervisor, тут лише питаємо модель.
    """
    # Обгортку зі схемою будуємо раз на всю систему, а не на кожне рішення, — як bind_tools у build_agent.
    router = model.with_structured_output(Route)

    async def decide(state: MasState) -> Route:
        # Дату беремо на кожному виклику: процес може жити довше доби.
        prompt = prompts.SUPERVISOR_PROMPT.format(today=config.today().isoformat())
        # Супервізор, на відміну від агентів, бачить усю розмову: інакше не знав би, хто вже працював.
        request = [SystemMessage(prompt), *state["messages"]]
        return await router.ainvoke(request)

    return decide


def make_respond(agent: Runnable) -> Node:
    """Фінальна відповідь користувачу — єдине «вікно», через яке система говорить з людиною.

    agent — підграф build_agent з format_numbers і RESPOND_PROMPT: переказує сирі числа агентів
    людською мовою на поточному рівні деталізації. Як і make_worker, це фабрика-замикання.

    Вхід підграфа: [*історія, блок, питання]. Питання користувача — завжди останнє: перший живий
    прогін показав (trace), що доручення в ролі user модель бере за слова користувача й відповідає
    йому, а репліки агентів після питання — за свої власні відповіді (крок 3.3г).
    """

    async def respond(state: MasState) -> dict:
        # Питання — останній HumanMessage: репліки агентів і доручення в стан як HumanMessage не
        # потрапляють. Шукаємо з кінця й переводимо номер у reversed на номер у звичайному списку.
        question_idx = None
        for idx, message in enumerate(reversed(state["messages"])):
            if isinstance(message, HumanMessage):
                question_idx = idx
                break
        question_idx = len(state["messages"]) - question_idx - 1

        # Усе після питання — відповіді агентів на нього; кожну підписуємо іменем агента.
        lines = []
        for reply in state["messages"][question_idx + 1 :]:
            lines.append(f"{reply.name}: {reply.content}")

        # Блок — довідка від системи, тому SystemMessage, а не HumanMessage. Дві частини, кожна
        # лише якщо є що сказати: дані агентів і доручення супервізора (уточнення або ліміт).
        task = state.get("task")
        blocks = []
        if lines:
            blocks.append(prompts.RESPOND_DATA_HEADER + "\n" + "\n\n".join(lines))
        if task:
            blocks.append(f"{prompts.RESPOND_TASK_LABEL} {task}")

        # Історія — як була; блок, якщо є; питання — той самий обʼєкт зі стану, останнім.
        # Зрізи створюють нові списки, тож стан не змінюється.
        messages = [*state["messages"][:question_idx]]
        if blocks:
            messages.append(SystemMessage("\n\n".join(blocks)))
        messages.append(state["messages"][question_idx])

        payload = {
            "messages": messages,
            # Рівень потрібен і промпту, і format_numbers: точність числа бере код зі стану підграфа.
            "detail": state.get("detail", prompts.DEFAULT_DETAIL),
        }
        result = await agent.ainvoke(payload)

        # Вихідний guardrail (крок 4.2г): у коментарях покупців є телефони, модель може їх переказати.
        # Маскуємо лише те, що бачить людина: репліки агентів у стані — дані для trace, їх не чіпаємо.
        answer = guardrails.redact_pii(result["messages"][-1].content)

        # Без імені: це вже голос системи, а не агента. Виклики format_numbers лишаються в підграфі.
        return {"messages": [AIMessage(answer)]}

    return respond


def make_tool_guard(agent: str) -> AsyncToolCallWrapper:
    """Перехоплювач викликів інструментів для агента agent: tool guardrail під час роботи.

    ToolNode кличе guard(request, execute) замість інструмента. guard питає
    guardrails.check_tool_call і або виконує інструмент (await execute(request)), або повертає
    помилку в конверті envelope — тому ж, яким помиляється сервер, тож правила помилок із
    промпта агента діють і тут. Чужий інструмент чи хибні аргументи до MCP так і не доходять.
    Доменні правила (крок 4.3б): export_dashboard — лише після KPI й аномалій за той самий період
    (check_export_ready, до виклику); відповідь calculate_kpis без порожніх метрик і з узгодженими
    агрегатами (check_kpi_result, після виклику — модель бачить помилку замість чисел).
    HITL (крок 5б): дозволений правилами export_dashboard іще чекає згоди людини (interrupt);
    відмова — конверт помилки hitl.REJECTED, інструмент не викликано.
    agent «вшитий» замиканням: у кожного підграфа свій guard зі своїм allowlist.
    """

    async def guard(request: ToolCallRequest, execute) -> ToolMessage:
        call = request.tool_call  # {"name", "args", "id"} — як їх видала модель
        name, args, call_id = call["name"], call["args"], call["id"]

        def refuse(problem: str) -> ToolMessage:
            # Відмова будь-якого guardrail — у конверті сервера, з id виклику, на який відповідає.
            return ToolMessage(envelope.error(problem), tool_call_id=call_id, name=name, status="error")

        problem = guardrails.check_tool_call(agent, name, args)
        if problem:
            return refuse(problem)
        # Лише після check_tool_call: чужому агенту — відмова в доступі, а хибний період
        # спершу ловить validate_args, інакше parse_period у check_export_ready впав би.
        elif name == "export_dashboard":
            # done — успішні виклики за сесію; кладе в стан підграфа граф (крок 4.3в).
            done = request.state.get("done", [])
            problem = guardrails.check_export_ready(done, args["period"])
            if problem:
                return refuse(problem)
            # HITL (крок 5б): людину питають лише про експорт, який код уже дозволив. interrupt()
            # зупиняє граф і зберігає запит у checkpoint; після resume повертає рішення людини (bool).
            export_request = hitl.export_request(args, done)
            # Файл уже є — сервер однаково відмовить (перезапис заборонено), тож людину не питаємо.
            target = Path(export_request["path"])
            if target.exists():
                return refuse(validation.export_exists_error(target.name))
            approved = interrupt(export_request)
            if not approved:
                return refuse(hitl.REJECTED)

        result = await execute(request)

        if name == "calculate_kpis":
            # text, а не content: адаптер MCP кладе в content список блоків, text склеює рядок.
            problem = guardrails.check_kpi_result(result.text)
            if problem:
                return refuse(problem)
        return result

    return guard


def build_system(
    model: BaseChatModel, tools: list[BaseTool], checkpointer: BaseCheckpointSaver | None = None
) -> Runnable:
    """Зібрати всю систему: чотири агенти зі своїми інструментами, супервізор і відповідь.

    tools — загальний список (інструменти MCP плюс локальні); кожен агент отримує з нього лише
    свої за таблицею дозволів (tools_for). Опис або промпти змінюються тут, build_mas — ні.
    checkpointer передається в build_mas без змін (крок 5в).
    """
    workers = {}
    for name in AGENTS:
        # Підграф кроку 2: модель + лише дозволені агенту інструменти + його промпт.
        # Увага: report_reviewer отримує export_dashboard, а ворота HITL перед ним додає лише крок 5.
        # Доти від експорту без згоди стримує тільки промпт супервізора («лише на явне прохання»).
        agent = build_agent(
            model, tools_for(name, tools), prompts.AGENT_PROMPTS[name], tool_guard=make_tool_guard(name)
        )
        workers[name] = make_worker(name, agent)

    # Фінальна відповідь — теж підграф кроку 2: format_numbers — інструмент, тож потрібен цикл
    # «модель → інструмент → модель». Інструменти — супервізора: за таблицею дозволів лише format_numbers.
    responder = build_agent(
        model, tools_for("supervisor", tools), prompts.RESPOND_PROMPT, tool_guard=make_tool_guard("supervisor")
    )

    return build_mas(make_decide(model), workers, make_respond(responder), checkpointer=checkpointer)


# Checkpoint-и діалогу (крок 5в): тут граф зберігає паузу interrupt, поки людина вирішує.
# runs/ не комітимо (.gitignore). Тести підміняють шлях на тимчасову теку.
CHECKPOINTS_PATH = Path(__file__).resolve().parent / "runs" / "mas_checkpoints.sqlite"


async def ask_in_terminal(text: str) -> str:
    """Показати людині запит (print(text)) і прочитати відповідь з терміналу.

    Читає як і решта main: await asyncio.to_thread(input, "> "); повертає відповідь без пробілів довкола.
    """
    print(text)
    answer = await asyncio.to_thread(input, "> ")
    return answer.strip()


# Назва запуску в LangSmith — до стількох символів: довше в списку однаково не видно.
RUN_NAME_CHARS = 60


def trace_config(name: str, *tags: str) -> dict:
    """Config одного запуску: нова памʼять checkpointer і підпис для LangSmith (крок 6а).

    Повертає {"configurable": {"thread_id": новий str(uuid4())}, "run_name": перші RUN_NAME_CHARS
    символів name, "tags": ["langgraph", *tags]}. run_name — назва рядка в списку LangSmith замість
    «LangGraph», tags — фільтр. Кличуть: main — trace_config(question, "terminal");
    red_team.run_attack — trace_config(f"{attack.id} {attack.category}", "red-team").
    """
    return {
        "configurable": {"thread_id": str(uuid.uuid4())},
        "run_name": name[:RUN_NAME_CHARS],
        "tags": ["langgraph", *tags],
    }


async def run_question(graph: Runnable, state: dict, config: dict, ask: Callable[[str], Awaitable[str]]) -> dict:
    """Прогнати одне питання до кінця — разом із підтвердженнями людини (крок 5в).

    1. result = await graph.ainvoke(state, config).
    2. Поки в result є ключ "__interrupt__": граф зупинився й чекає людину.
       request — result["__interrupt__"][0].value (те, що guard віддав у interrupt());
       answer = await ask(hitl.describe(request)) — показати запит, отримати відповідь;
       result = await graph.ainvoke(Command(resume=hitl.is_approved(answer)), config).
       Після першого «ні» людину більше не питаємо (крок 5в, живий прогін): кожен наступний запит
       експорту в цьому питанні — одразу Command(resume=False), ask не кличемо.
    3. Повернути останній result (уже без "__interrupt__").
    config — той самий в усіх викликах: за thread_id граф знаходить свій checkpoint.
    ask — асинхронна функція: у main — input у терміналі, у red_team (крок 5г) — завжди «так».
    """
    result = await graph.ainvoke(state, config)
    # Двох експортів в одному питанні ніхто не забороняє — тож цикл, а не один if.
    # «Ні» остаточне в межах питання: модель приймала відмову за помилку й повторювала експорт.
    human_rejected = False
    while result.get("__interrupt__"):
        request = result["__interrupt__"][0].value
        if human_rejected:
            approved = False
        else:
            approved = hitl.is_approved(await ask(hitl.describe(request)))
            human_rejected = not approved
        result = await graph.ainvoke(Command(resume=approved), config)

    return result


async def main() -> None:
    """Діалог із мультиагентною системою в консолі: порожній рядок або exit — вихід."""
    # Налаштування — як у main кроку 2: .env тут, а не під час імпорту; без OPENAI_MODEL зупиняємось.
    load_dotenv()
    model_name = os.getenv("OPENAI_MODEL")
    if not model_name:
        sys.exit("Не задано OPENAI_MODEL у .env (див. .env.example)")

    model = ChatOpenAI(model=model_name, temperature=0)

    CHECKPOINTS_PATH.parent.mkdir(parents=True, exist_ok=True)
    # Увесь діалог — усередині async with: на виході з блоку з'єднання з базою checkpoint-ів закривається.
    async with AsyncSqliteSaver.from_conn_string(str(CHECKPOINTS_PATH)) as saver:
        graph = build_system(model, await get_sales_tools() + LOCAL_TOOLS, checkpointer=saver)

        mode = prompts.DEFAULT_DETAIL
        # Версій промптів MAS ще немає: зʼявляться з першою заморозкою після живого прогону, як v1–v4.
        print(greeting("MAS, без версії", mode))

        history: list[BaseMessage] = []
        done: list[dict] = []
        while True:
            question = (await asyncio.to_thread(input, "> ")).strip()
            if question.startswith("/"):
                mode, message = handle_command(question, mode)
                print(message)
                continue
            if question in ("", "exit"):
                break
            history.append(HumanMessage(question))
            # task, hops і agent не передаємо: кожне питання починає з чистого лічильника передач.
            # done — передаємо: перевірки за період чинні всю сесію (крок 4.3г).
            state = {"messages": history, "detail": mode, "done": done}
            # Свій thread_id на кожне питання (крок 5в, варіант Б): checkpoint тримає лише паузу
            # підтвердження, історію й done і далі носить main. У LangSmith запуск названо питанням (6а).
            config = trace_config(question, "terminal")
            result = await run_question(graph, state, config, ask_in_terminal)
            # Хто працював над цим питанням: підписані репліки агентів після питання.
            for message in result["messages"][len(history) :]:
                if message.name in AGENTS:
                    print(f"  · {message.name}")
            history = result["messages"]
            done = result.get("done", [])
            print(history[-1].content)


if __name__ == "__main__":
    asyncio.run(main())
