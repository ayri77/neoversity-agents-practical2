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

import json

import pytest

import langgraph_agent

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


async def test_tools_come_from_server(tools):
    assert set(tools) == TOOL_NAMES


async def test_annotations_reach_langchain(tools):
    writers = {name for name, tool in tools.items() if not tool.metadata["readOnlyHint"]}
    assert writers == {"export_dashboard"}


async def test_call_goes_through_envelope(tools):
    result = await tools["calculate_kpis"].ainvoke({"period": "2026-q1", "metric": "Revenue", "group_by": "none"})
    data = envelope(result)
    assert data["status"] == "ok", data
    assert data["data"]["period"] == "2026-Q1"


async def test_error_comes_back_as_envelope(tools):
    result = await tools["calculate_kpis"].ainvoke({"period": "2026", "metric": "revenue", "group_by": "none"})
    data = envelope(result)
    assert data["status"] == "error"
    assert "YYYY-QN" in data["error"]


async def test_env_reaches_server(tools, export_dir):
    result = await tools["export_dashboard"].ainvoke({"report_name": "env_check", "format": "csv", "period": "2026-01"})
    data = envelope(result)
    assert data["status"] == "ok", data
    assert (export_dir / "env_check.csv").exists(), "сервер писав не в EXPORT_DIR — змінна не дійшла до процесу"


async def test_agent_secrets_stay_with_agent(monkeypatch):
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


async def test_server_starts_from_any_directory(monkeypatch, tmp_path):
    monkeypatch.chdir(tmp_path)
    names = {tool.name for tool in await langgraph_agent.get_sales_tools()}
    assert names == TOOL_NAMES
