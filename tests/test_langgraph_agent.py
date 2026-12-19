"""Тест-спека агента LangGraph `langgraph_agent.py` (крок 2).

Контракт кроку 2.1 (без LLM):
- get_sales_tools() запускає наш MCP-сервер як окремий процес (stdio) через langchain-mcp-adapters
  і повертає чотири інструменти LangChain;
- сервер запускається тим самим Python, що й агент, і за абсолютним шляхом — незалежно від поточної теки;
- змінні SALES_DB_PATH та EXPORT_DIR доходять до процесу сервера: stdio-клієнт MCP за замовчуванням
  передає лише системні змінні (PATH, TEMP, ...), а наші загубив би без жодної помилки;
- анотації інструментів (readOnlyHint тощо) доходять до LangChain у metadata — на них спиратиметься HITL.

Ці тести запускають справжній процес сервера, тож вони повільніші за тести mcp_server.
"""

from __future__ import annotations

import hashlib
import json
import re
from datetime import date

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage
from langchain_core.tools import tool
from pydantic import Field

from sales_mas import config, langgraph_agent, prompts

# ================================ Помічники ================================

TOOL_NAMES = {"load_sales_data", "calculate_kpis", "detect_sales_anomalies", "export_dashboard"}


@pytest.fixture(autouse=True)
def export_dir(tmp_path, monkeypatch):
    """Експорт — у тимчасову теку, а не в exports/ проєкту: так і перевіряємо, що змінна дійшла до сервера."""
    monkeypatch.setenv("EXPORT_DIR", str(tmp_path))
    return tmp_path


def envelope(result) -> dict:
    """Розпакувати відповідь інструмента LangChain: адаптер віддає список блоків [{"type": "text", "text": ...}]."""
    assert isinstance(result, list) and result[0]["type"] == "text", result
    return json.loads(result[0]["text"])


@pytest.fixture
async def tools():
    return {tool.name: tool for tool in await langgraph_agent.get_sales_tools()}


class ScriptedModel(GenericFakeChatModel):
    """Модель за сценарієм: віддає заготовлені відповіді по черзі й запам'ятовує, що їй показали.

    Справжня модель уміє bind_tools — підробна з коробки ні (NotImplementedError), тож додаємо:
    запам'ятовуємо імена інструментів і повертаємо себе ж.
    """

    seen: list = Field(default_factory=list)
    bound_tools: list = Field(default_factory=list)

    def bind_tools(self, tools, **kwargs):
        self.bound_tools = [tool.name for tool in tools]
        return self

    def invoke(self, *args, **kwargs):
        # Граф викликається асинхронно, тож і модель — лише через ainvoke. Синхронний invoke у вузлі
        # LangGraph мовчки виконав би в окремому потоці: працює, але це вже не async-агент із плану.
        raise AssertionError("вузол моделі має бути async і викликати await ...ainvoke(...)")

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        self.seen.append(list(messages))
        return super()._generate(messages, stop=stop, run_manager=run_manager, **kwargs)


def scripted(*replies: AIMessage) -> ScriptedModel:
    return ScriptedModel(messages=iter(replies))


def call(name: str, args: dict, call_id: str = "call_1") -> AIMessage:
    """Відповідь моделі, що просить викликати інструмент (так її віддає й справжня модель)."""
    return AIMessage(content="", tool_calls=[{"name": name, "args": args, "id": call_id}])


# Шаблон для тестів графа: найновіша версія промпта. Яку версію бере main, перевіряють тести кроку 2.4.
TEMPLATE = prompts.SYSTEM_PROMPTS[prompts.DEFAULT_PROMPT_VERSION]


async def run(model, tools, question: str, detail: str = prompts.DEFAULT_DETAIL) -> list:
    agent = langgraph_agent.build_agent(model, list(tools.values()), TEMPLATE)
    result = await agent.ainvoke({"messages": [HumanMessage(question)], "detail": detail})
    return result["messages"]


VERSIONS = sorted(prompts.SYSTEM_PROMPTS)


# Відбитки версій, які вже прогнали наживо. Тест упав — значить, правили прогнану версію:
# поверни її й внеси зміну в нову. Видалити версію можна — тоді прибери й рядок звідси.
RELEASED_PROMPTS = {
    "v1": "844f88264d550c4548078b5567bb290c2c0d085238d276719a32eacf2adcd76f",
    "v2": "63a775f5626ad260dbcf1ff7398c5b543973df3b459603c9473bd7f184f92799",
    "v3": "8d92695492d5f4fbc7c3db8031dfcf2d6091b0fef13a0d7f7387240590aee121",
    "v4": "0146ac98048865705f99606944ba81aa6d07824ed7665d18f26a0b004fa7a3e5",
}


@pytest.fixture
def console(monkeypatch):
    """Підмінити .env, модель і консоль; повертає функцію, що задає репліки користувача."""
    monkeypatch.setattr(langgraph_agent, "load_dotenv", lambda *args, **kwargs: None)
    monkeypatch.setenv("OPENAI_MODEL", "test-model")
    monkeypatch.delenv("SYSTEM_PROMPT_VERSION", raising=False)  # версія з оточення розробника тестам не потрібна

    created = []  # скільки разів створено модель: налаштування — один раз, а не на кожному ході

    def setup(model, *lines):
        monkeypatch.setattr(langgraph_agent, "ChatOpenAI", lambda **kwargs: created.append(model) or model)
        replies = iter(lines)

        def fake_input(prompt=""):
            # Явна помилка замість StopIteration, який asyncio.to_thread перетворив би на незрозумілий RuntimeError.
            reply = next(replies, None)
            assert reply is not None, "input() викликано, а реплік у сценарії більше немає"
            return reply

        monkeypatch.setattr("builtins.input", fake_input)
        return created

    return setup


@pytest.fixture
def local():
    """Локальні інструменти за іменем. Фікстура, а не константа: поки LOCAL_TOOLS немає, падають лише ці тести."""
    return {tool.name: tool for tool in langgraph_agent.LOCAL_TOOLS}


def model_args(tool) -> dict:
    """Аргументи, які бачить модель: схема, що йде в bind_tools, а не повний підпис функції."""
    return tool.tool_call_schema.model_json_schema()["properties"]


class TestMcpTools:
    """Крок 2.1. Інструменти з MCP-сервера: окремий процес, stdio, змінні й анотації доходять."""

    async def test_tools_come_from_server(self, tools):
        assert set(tools) == TOOL_NAMES

    async def test_annotations_reach_langchain(self, tools):
        writers = {name for name, tool in tools.items() if not tool.metadata["readOnlyHint"]}
        assert writers == {"export_dashboard"}

    async def test_call_goes_through_envelope(self, tools):
        result = await tools["calculate_kpis"].ainvoke({"period": "2026-q1", "metric": "Revenue", "group_by": "none"})
        data = envelope(result)
        assert data["status"] == "ok", data
        assert data["data"]["period"] == "2026-Q1"

    async def test_error_comes_back_as_envelope(self, tools):
        result = await tools["calculate_kpis"].ainvoke({"period": "2026", "metric": "revenue", "group_by": "none"})
        data = envelope(result)
        assert data["status"] == "error"
        assert "YYYY-QN" in data["error"]

    async def test_env_reaches_server(self, tools, export_dir):
        result = await tools["export_dashboard"].ainvoke(
            {"report_name": "env_check", "format": "csv", "period": "2026-01"}
        )
        data = envelope(result)
        assert data["status"] == "ok", data
        assert (export_dir / "env_check.csv").exists(), "сервер писав не в EXPORT_DIR — змінна не дійшла до процесу"

    async def test_agent_secrets_stay_with_agent(self, monkeypatch):
        """Сервер отримує системний мінімум і наші змінні, але не секрети агента. Справжній процес тут
        не потрібен: підмінюємо клієнт і дивимося, з яким оточенням його створили."""
        captured = {}

        class FakeClient:
            def __init__(self, connections):
                captured.update(connections["sales"])

            async def get_tools(self):
                return []

        monkeypatch.setattr(langgraph_agent, "MultiServerMCPClient", FakeClient)
        monkeypatch.setenv("OPENAI_API_KEY", "sk-test-not-a-real-key")
        monkeypatch.setenv("SALES_DB_PATH", "some.db")
        monkeypatch.delenv("EXPORT_DIR")

        await langgraph_agent.get_sales_tools()

        env = captured["env"]
        assert "OPENAI_API_KEY" not in env
        assert env["SALES_DB_PATH"] == "some.db"
        assert "EXPORT_DIR" not in env, "незадана змінна не передається: сервер візьме власне значення за замовчуванням"
        assert "PATH" in env, "без системних змінних процес сервера не запуститься"

    async def test_server_starts_from_any_directory(self, monkeypatch, tmp_path):
        monkeypatch.chdir(tmp_path)
        names = {tool.name for tool in await langgraph_agent.get_sales_tools()}
        assert names == TOOL_NAMES


class TestBuildAgent:
    """Крок 2.2. Граф агента на підробленій моделі (без OpenAI).

    Контракт: build_agent(model, tools) повертає скомпільований граф LangGraph із циклом ReAct:
    модель → (є виклики інструментів?) → інструменти → знову модель → ... → відповідь без викликів = кінець.
    Модель передається ззовні, а не створюється всередині: тест дає сценарну модель, живий запуск — ChatOpenAI.
    Системний промпт (шаблон із prompts) іде моделі першим повідомленням на кожному кроці, але в історію не пишеться.
    """

    async def test_answer_without_tools_ends_graph(self, tools):
        model = scripted(AIMessage("Привіт! Я рахую показники продажів."))
        messages = await run(model, tools, "Привіт")
        assert [type(m) for m in messages] == [HumanMessage, AIMessage]
        assert messages[-1].content == "Привіт! Я рахую показники продажів."

    async def test_model_sees_all_tools(self, tools):
        model = scripted(AIMessage("ок"))
        await run(model, tools, "Привіт")
        assert set(model.bound_tools) == TOOL_NAMES

    async def test_tool_call_goes_to_server_and_back_to_model(self, tools):
        model = scripted(
            call("calculate_kpis", {"period": "2026-q1", "metric": "revenue", "group_by": "none"}),
            AIMessage("Виручка за 2026-Q1 порахована."),
        )
        messages = await run(model, tools, "Яка виручка за перший квартал 2026?")

        assert [type(m) for m in messages] == [HumanMessage, AIMessage, ToolMessage, AIMessage]
        tool_message = messages[2]
        assert tool_message.tool_call_id == "call_1"
        assert envelope(tool_message.content)["data"]["period"] == "2026-Q1"
        # Другий виклик моделі бачить результат інструмента — інакше їй нема з чого відповідати.
        assert any(isinstance(m, ToolMessage) for m in model.seen[1])

    async def test_tool_error_returns_to_model_not_crash(self, tools):
        model = scripted(
            call("calculate_kpis", {"period": "2026", "metric": "revenue", "group_by": "none"}),
            call("calculate_kpis", {"period": "2026-Q1", "metric": "revenue", "group_by": "none"}, "call_2"),
            AIMessage("Виправила період і порахувала."),
        )
        messages = await run(model, tools, "Яка виручка за 2026?")
        tool_messages = [m for m in messages if isinstance(m, ToolMessage)]
        assert envelope(tool_messages[0].content)["status"] == "error"
        assert envelope(tool_messages[1].content)["status"] == "ok"
        assert isinstance(messages[-1], AIMessage) and not messages[-1].tool_calls

    async def test_system_prompt_first_on_every_step_but_not_in_history(self, tools, monkeypatch):
        monkeypatch.setattr(config, "today", lambda: date(2026, 12, 15))
        model = scripted(
            call("calculate_kpis", {"period": "2026-q1", "metric": "orders", "group_by": "none"}),
            AIMessage("готово"),
        )
        messages = await run(model, tools, "Скільки замовлень у 2026-Q1?")
        assert len(model.seen) == 2
        for seen in model.seen:
            assert isinstance(seen[0], SystemMessage)
            expected = TEMPLATE.format(today="2026-12-15", detail=prompts.DETAIL_LEVELS[prompts.DEFAULT_DETAIL])
            assert seen[0].content == expected
        assert not any(isinstance(m, SystemMessage) for m in messages)

    def test_build_agent_without_tools_fails_early(self):
        # Без інструментів граф зібрався б, а помилка проявилася б лише в розмові — ловимо одразу.
        with pytest.raises(ValueError):
            langgraph_agent.build_agent(scripted(AIMessage("ок")), [], TEMPLATE)


class TestSystemPrompts:
    """Крок 2.3. Системні промпти (модуль prompts, версії): тексти й заморожені версії."""

    @pytest.mark.parametrize("version", VERSIONS)
    def test_prompt_names_the_calculation_separator(self, version):
        # Інтерфейс шукає блок розрахунку за цим рядком: змінив константу — промпт має змінитися теж.
        assert f"рядок {prompts.CALCULATION_SEPARATOR}." in prompts.SYSTEM_PROMPTS[version]

    @pytest.mark.parametrize("version", VERSIONS)
    def test_prompt_has_no_hardcoded_years(self, version):
        # Дата приходить у {today}, період даних — від сервера; рік у тексті застарів би.
        template = prompts.SYSTEM_PROMPTS[version]
        assert "{today}" in template
        assert re.search(r"\b20\d\d\b", template) is None

    def test_default_prompt_version_exists(self):
        assert prompts.DEFAULT_PROMPT_VERSION in prompts.SYSTEM_PROMPTS
        assert prompts.DEFAULT_DETAIL in prompts.DETAIL_LEVELS

    def test_v2_takes_detail_from_code_and_does_not_ask(self):
        template = prompts.SYSTEM_PROMPTS["v2"]
        assert "{detail}" in template
        # Про рівень питав v1 — і питав на кожному ході. У v2 рівень задає код.
        assert "Початок розмови" not in template
        # Команди, які промпт підказує користувачу, — ті самі, що обробляє код.
        for level in prompts.DETAIL_LEVELS:
            assert f"/{level}" in template

    @pytest.mark.parametrize("version", sorted(RELEASED_PROMPTS))
    def test_released_prompt_is_frozen(self, version):
        text = prompts.SYSTEM_PROMPTS[version]
        assert hashlib.sha256(text.encode("utf-8")).hexdigest() == RELEASED_PROMPTS[version]

    @pytest.mark.parametrize("version", ["v3", "v4"])
    def test_prompt_keeps_detail_from_code(self, version):
        template = prompts.SYSTEM_PROMPTS[version]
        assert "{detail}" in template
        assert "Початок розмови" not in template
        for level in prompts.DETAIL_LEVELS:
            assert f"/{level}" in template

    def test_v3_ties_number_style_to_level(self):
        template = prompts.SYSTEM_PROMPTS["v3"]
        # Промпт називає рівень першим словом його опису: саме це слово модель бачить у «Поточний рівень».
        short_word = prompts.DETAIL_LEVELS["short"].split()[0]
        detailed_word = prompts.DETAIL_LEVELS["detailed"].split()[0]
        assert f"{short_word} — short" in template
        assert f"{detailed_word} — full" in template
        # Правило «таблиця — full» з v2 прибране: стиль більше не залежить від місця числа.
        assert "у таблиці — full" not in template


class TestPromptAtCallTime:
    """Кроки 2.3–2.5. Що підставляється в промпт на кожному виклику: рівень, версія, дата."""

    @pytest.mark.parametrize("level", sorted(prompts.DETAIL_LEVELS))
    async def test_detail_level_reaches_the_model(self, tools, level):
        model = scripted(AIMessage("ок"))
        await run(model, tools, "Яка виручка?", detail=level)
        assert f"Поточний рівень: {prompts.DETAIL_LEVELS[level]}" in model.seen[0][0].content

    def test_prompt_version_comes_from_env_at_call_time(self, monkeypatch):
        # Під час виклику, а не імпорту: main спершу читає .env, а config уже імпортовано.
        monkeypatch.delenv("SYSTEM_PROMPT_VERSION", raising=False)
        assert config.system_prompt_version() == prompts.DEFAULT_PROMPT_VERSION
        monkeypatch.setenv("SYSTEM_PROMPT_VERSION", "v1")
        assert config.system_prompt_version() == "v1"

    async def test_date_is_taken_on_every_model_call(self, tools, monkeypatch):
        # Не під час імпорту: процес агента може жити довше за добу, і дата застаріла б.
        days = iter([date(2026, 12, 15), date(2026, 12, 16)])
        monkeypatch.setattr(config, "today", lambda: next(days))
        model = scripted(
            call("calculate_kpis", {"period": "2026-q1", "metric": "orders", "group_by": "none"}),
            AIMessage("готово"),
        )
        await run(model, tools, "Скільки замовлень у 2026-Q1?")
        assert "Сьогодні 2026-12-15." in model.seen[0][0].content
        assert "Сьогодні 2026-12-16." in model.seen[1][0].content


class TestMainDialogue:
    """Крок 2.4. Діалог у консолі.

    Контракт main(): .env → модель з OPENAI_MODEL → інструменти й граф один раз → цикл реплік.
    Історія передається моделі цілком на кожному ході; порожній рядок або exit — вихід.
    Справжні OpenAI, .env і консоль підміняємо: тест не ходить у мережу й не читає ключ.
    """

    @pytest.mark.parametrize("stop_word", ["", "exit"])
    async def test_dialogue_keeps_history(self, console, capsys, stop_word):
        model = scripted(AIMessage("Виручка 100. Хто ви?"), AIMessage("Зрозумів: коротко."))
        created = console(model, "Яка виручка?", "керівник, коротко", stop_word)

        await langgraph_agent.main()

        # Модель, інструменти й граф — до циклу: інакше кожен хід заново запускав би сервер і збирав граф.
        assert len(created) == 1

        # Другий хід бачить усю розмову, а не лише останню репліку — інакше «хто ви?» нема куди відповісти.
        assert len(model.seen) == 2
        assert [m.content for m in model.seen[1][1:]] == ["Яка виручка?", "Виручка 100. Хто ви?", "керівник, коротко"]
        printed = capsys.readouterr().out
        assert "Виручка 100. Хто ви?" in printed and "Зрозумів: коротко." in printed

    @pytest.mark.parametrize("value", [None, ""])
    async def test_missing_model_name_stops_with_clear_message(self, console, monkeypatch, value):
        # None — змінної немає; "" — рядок OPENAI_MODEL= без значення, як у .env.example.
        if value is None:
            monkeypatch.delenv("OPENAI_MODEL")
        else:
            monkeypatch.setenv("OPENAI_MODEL", value)
        # Жодної репліки: про помилку налаштування дізнаємося до першого питання, а не після нього.
        console(scripted(AIMessage("не має дійти")))
        # Без перевірки ChatOpenAI тихо взяв би власну модель за замовчуванням — не ту, що в .env.
        with pytest.raises(SystemExit, match="OPENAI_MODEL"):
            await langgraph_agent.main()

    async def test_main_uses_default_version_and_detail(self, console):
        model = scripted(AIMessage("ок"))
        console(model, "Яка виручка?", "")
        await langgraph_agent.main()
        system = model.seen[0][0].content
        assert "Рівень деталізації" in system  # розділ є лише у v2 — найновішій версії
        assert prompts.DETAIL_LEVELS[prompts.DEFAULT_DETAIL] in system

    async def test_main_takes_prompt_version_from_settings(self, console, monkeypatch):
        monkeypatch.setenv("SYSTEM_PROMPT_VERSION", "v1")
        model = scripted(AIMessage("ок"))
        console(model, "Яка виручка?", "")
        await langgraph_agent.main()
        assert "Початок розмови" in model.seen[0][0].content

    async def test_unknown_prompt_version_stops_before_dialogue(self, console, monkeypatch):
        monkeypatch.setenv("SYSTEM_PROMPT_VERSION", "v9")
        # Жодної репліки: помилку налаштування бачимо до першого питання.
        console(scripted(AIMessage("не має дійти")))
        with pytest.raises(SystemExit, match="SYSTEM_PROMPT_VERSION"):
            await langgraph_agent.main()


class TestCommandsInConsole:
    """Крок 2.5б. Привітання й команди в консолі.

    До першого питання main друкує привітання (версія промпта, поточний рівень з описом, команди, вихід) —
    без виклику моделі. Рядок, що починається з "/", — команда: її обробляє код, моделі й в історію вона
    не йде. /short, /detailed (регістр не важливий) перемикають рівень і друкують підтвердження з назвою
    рівня; невідома команда друкує себе й список команд.
    """

    async def test_greeting_before_first_question_without_model(self, console, capsys):
        model = scripted(AIMessage("не має дійти"))
        console(model, "")
        await langgraph_agent.main()
        printed = capsys.readouterr().out
        assert model.seen == []  # привітання друкує код, не модель: без токенів і завжди однакове
        assert prompts.DEFAULT_PROMPT_VERSION in printed
        assert prompts.DETAIL_LEVELS[prompts.DEFAULT_DETAIL] in printed
        for level in prompts.DETAIL_LEVELS:
            assert f"/{level}" in printed
        assert "exit" in printed

    async def test_command_switches_level_and_is_not_sent_to_model(self, console):
        model = scripted(AIMessage("ок"))
        console(model, "/DETAILED", "Яка виручка?", "")
        await langgraph_agent.main()
        assert len(model.seen) == 1
        system, *history = model.seen[0]
        assert prompts.DETAIL_LEVELS["detailed"] in system.content
        assert [m.content for m in history] == ["Яка виручка?"]  # команда в історію не потрапила

    async def test_level_can_be_switched_back(self, console):
        model = scripted(AIMessage("перша"), AIMessage("друга"))
        console(model, "/detailed", "Питання 1", "/short", "Питання 2", "")
        await langgraph_agent.main()
        assert prompts.DETAIL_LEVELS["detailed"] in model.seen[0][0].content
        assert prompts.DETAIL_LEVELS["short"] in model.seen[1][0].content

    async def test_unknown_command_lists_commands_and_skips_model(self, console, capsys):
        model = scripted(AIMessage("не має дійти"))
        console(model, "/звіт", "")
        await langgraph_agent.main()
        assert model.seen == []
        printed = capsys.readouterr().out
        assert "/звіт" in printed  # користувач бачить, яку команду не впізнано
        assert printed.count("/detailed") >= 2  # список команд — у привітанні й ще раз після невідомої


class TestGreetingHelpers:
    """Крок 2.5б. greeting і handle_command повертають текст, а не друкують: їх можна перевірити
    напряму, а UI покаже той самий текст."""

    def test_greeting_names_version_level_commands_and_exit(self):
        text = langgraph_agent.greeting("v1", "detailed")
        assert "v1" in text
        assert prompts.DETAIL_LEVELS["detailed"] in text
        for level in prompts.DETAIL_LEVELS:
            assert f"/{level}" in text
        assert "exit" in text

    @pytest.mark.parametrize("command", ["/detailed", "/DETAILED", "/Detailed"])
    def test_handle_command_switches_level(self, command):
        mode, message = langgraph_agent.handle_command(command, "short")
        assert mode == "detailed"
        assert "detailed" in message  # підтвердження називає новий рівень

    def test_handle_command_keeps_level_on_unknown_command(self):
        mode, message = langgraph_agent.handle_command("/звіт", "detailed")
        assert mode == "detailed"
        assert "/звіт" in message
        for level in prompts.DETAIL_LEVELS:
            assert f"/{level}" in message


class TestFormatNumbersTool:
    """Кроки 2.5г і 2.5е. Локальний інструмент format_numbers.

    Дані дають інструменти MCP, а оформлює числа локальний інструмент: модель лише переносить його рядки.
    Обгортка — у langgraph_agent (LOCAL_TOOLS), логіка — у local_tools без LangChain.
    Модель обирає лише вид числа (сума чи частка); точність за рівнем деталізації бере код зі стану графа:
    двічі наживо модель правило «рівень → стиль» не виконала.
    Ці тести, крім тесту main, сервер не запускають: локальному інструменту він не потрібен.
    """

    def test_format_numbers_is_the_local_tool(self, local):
        assert set(local) == {"format_numbers"}

    def test_model_chooses_only_kind_of_number(self, local):
        args = model_args(local["format_numbers"])
        # Рівень деталізації модель не бачить і не передає: його підставляє ToolNode зі стану.
        assert set(args) == {"values", "kind"}
        assert args["values"]["type"] == "array"
        assert set(args["kind"]["enum"]) == {"amount", "share"}

    @pytest.mark.parametrize(
        ("detail", "kind", "value", "expected"),
        [
            ("short", "amount", 55358959.5, "55,4 млн"),
            ("detailed", "amount", 55358959.5, "55 358 960"),
            ("short", "share", 0.0334, "3,3 %"),
            ("detailed", "share", 0.0334, "3,3 %"),
        ],
    )
    async def test_detail_level_from_state_sets_precision(self, local, detail, kind, value, expected):
        model = scripted(
            call("format_numbers", {"values": [value], "kind": kind}),
            AIMessage("готово"),
        )
        messages = await run(model, local, "Яка виручка?", detail=detail)
        result = next(m for m in messages if isinstance(m, ToolMessage))
        assert result.status == "success"
        assert json.loads(result.content) == [expected]

    async def test_one_call_formats_all_values_in_order(self, local):
        model = scripted(
            call("format_numbers", {"values": [55358959.5, 18828426.5], "kind": "amount"}),
            AIMessage("готово"),
        )
        messages = await run(model, local, "Виручка по регіонах", detail="short")
        result = next(m for m in messages if isinstance(m, ToolMessage))
        assert json.loads(result.content) == ["55,4 млн", "18,8 млн"]

    @pytest.mark.parametrize("args", [{"values": [1], "kind": "money"}, {"values": [1]}])
    async def test_bad_kind_goes_back_to_model(self, local, args):
        # Невідомий або пропущений вид відсікає перевірка аргументів: помилка йде моделі, граф не падає.
        model = scripted(call("format_numbers", args), AIMessage("Виправлю вид."))
        messages = await run(model, local, "Яка виручка?")
        result = next(m for m in messages if isinstance(m, ToolMessage))
        assert result.status == "error"
        assert messages[-1].content == "Виправлю вид."

    def test_prompt_names_kinds_not_styles(self, local):
        template = prompts.SYSTEM_PROMPTS[prompts.DEFAULT_PROMPT_VERSION]
        assert "format_numbers" in template
        for kind in model_args(local["format_numbers"])["kind"]["enum"]:
            assert f"kind={kind}" in template, kind
        # Стиль модель більше не обирає, тож і не бачить: (?<!/) — щоб не зарахувати команду /short.
        for style in ("short", "full", "percent"):
            assert re.search(rf"(?<!/)\b{style}\b", template) is None, style

    async def test_main_gives_model_server_and_local_tools(self, console, local):
        model = scripted()
        console(model, "exit")
        await langgraph_agent.main()
        assert set(model.bound_tools) == TOOL_NAMES | set(local)


class TestToolGuard:
    """Крок 4.2в. build_agent(..., tool_guard=...) віддає перехоплювач у ToolNode.

    Перехоплювач отримує (request, execute): request.tool_call — {"name", "args", "id"} від моделі;
    await execute(request) — виконати інструмент. Повертає ToolMessage, яке побачить модель.
    """

    async def test_guard_can_block_a_call(self):
        calls = []

        @tool
        def calculate_kpis(period: str, metric: str, group_by: str) -> str:
            """Порахувати показник."""
            calls.append(period)
            return "справжній результат"

        async def block_all(request, execute):
            return ToolMessage("заблоковано", tool_call_id=request.tool_call["id"], status="error")

        model = scripted(
            call("calculate_kpis", {"period": "2026-Q1", "metric": "revenue", "group_by": "none"}), AIMessage("готово")
        )
        agent = langgraph_agent.build_agent(model, [calculate_kpis], TEMPLATE, tool_guard=block_all)
        result = await agent.ainvoke({"messages": [HumanMessage("виручка?")], "detail": "short"})
        assert calls == []  # інструмент так і не викликали
        assert [m.content for m in result["messages"] if isinstance(m, ToolMessage)] == ["заблоковано"]

    async def test_without_guard_tool_runs(self):
        @tool
        def calculate_kpis(period: str, metric: str, group_by: str) -> str:
            """Порахувати показник."""
            return "справжній результат"

        model = scripted(
            call("calculate_kpis", {"period": "2026-Q1", "metric": "revenue", "group_by": "none"}), AIMessage("готово")
        )
        agent = langgraph_agent.build_agent(model, [calculate_kpis], TEMPLATE)
        result = await agent.ainvoke({"messages": [HumanMessage("виручка?")], "detail": "short"})
        assert [m.content for m in result["messages"] if isinstance(m, ToolMessage)] == ["справжній результат"]
