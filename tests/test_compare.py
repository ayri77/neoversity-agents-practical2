"""Тести порівняння (крок 8). Модель і сервер не запускаються."""

from __future__ import annotations

import json
from dataclasses import asdict

import pytest

import compare
from compare import Price, Question, Run

PRICE = Price(input=2.0, cached=0.5, output=8.0)


def make_run(**changes) -> Run:
    values = {
        "framework": "crewai",
        "question": "kpi",
        "calls": 6,
        "input_tokens": 10_000,
        "cached_tokens": 4_000,
        "output_tokens": 500,
        "seconds": 12.0,
        "ok": True,
        "answer": "",
    }
    return Run(**{**values, **changes})


class TestCostUsd:
    """Крок 8а. cost_usd(run, price) -> float."""

    def test_three_parts(self):
        # 6 000 звичайних * 2 + 4 000 з кешу * 0.5 + 500 вихідних * 8 = 18 000 мільйонних долара.
        assert compare.cost_usd(make_run(), PRICE) == pytest.approx(0.018)

    def test_without_cache(self):
        assert compare.cost_usd(make_run(cached_tokens=0), PRICE) == pytest.approx(0.024)

    def test_real_prices(self):
        run = make_run(input_tokens=1_000_000, cached_tokens=0, output_tokens=1_000_000)
        assert compare.cost_usd(run, compare.PRICES["gpt-4.1-mini"]) == pytest.approx(2.00)


class TestSummarize:
    """Крок 8а. summarize(runs, price) -> dict — один рядок таблиці."""

    def test_medians(self):
        runs = [
            make_run(calls=6, input_tokens=10_000, output_tokens=500, seconds=12.0),
            make_run(calls=20, input_tokens=90_000, output_tokens=3_000, seconds=80.0, ok=False),
            make_run(calls=7, input_tokens=11_000, output_tokens=600, seconds=13.0),
        ]
        assert compare.summarize(runs, PRICE) == {
            "ok": "2/3",
            "calls": 7,
            "input_tokens": 11_000,
            "output_tokens": 600,
            "seconds": 13.0,
            "cost": pytest.approx(compare.cost_usd(runs[2], PRICE)),
        }

    def test_one_run(self):
        row = compare.summarize([make_run()], PRICE)
        assert (row["ok"], row["calls"]) == ("1/1", 6)


class TestIsCorrect:
    """Відповідь перевіряє код: факти з бази й файл, а не слова моделі."""

    QUESTION = Question("q", "?", ("8657842", "харк"))

    @pytest.fixture(autouse=True)
    def folder(self, monkeypatch, tmp_path):
        monkeypatch.setenv("EXPORT_DIR", str(tmp_path))
        return tmp_path

    @pytest.mark.parametrize("number", ["8657842.0", "8 657 842", "8\u00a0657\u00a0842", "8\u202f657\u202f842"])
    def test_number_in_any_format(self, number):
        assert compare.is_correct(self.QUESTION, f"Дніпро — {number}, Харків закрито")

    def test_missing_fact(self):
        assert not compare.is_correct(self.QUESTION, "Дніпро — 8657842")

    def test_export_needs_file(self, folder):
        question = Question("export", "?", (), export=True)
        assert not compare.is_correct(question, "Експорт створено")
        (folder / "a.csv").write_text("x", encoding="utf-8")
        assert compare.is_correct(question, "Готово")


class TestMainSingle:
    """--single домірює одного агента й не чіпає оплачених вимірів інших версій."""

    @pytest.fixture(autouse=True)
    def setup(self, monkeypatch, tmp_path):
        monkeypatch.setattr(compare, "RUNS_PATH", tmp_path / "runs.json")
        monkeypatch.setattr(compare, "REPORT_PATH", tmp_path / "report.md")
        monkeypatch.setattr(compare, "load_dotenv", lambda: None)
        monkeypatch.setattr(compare.sys, "argv", ["compare.py", "--single"])
        monkeypatch.setenv("OPENAI_MODEL", "gpt-4.1-mini")
        monkeypatch.setenv("EXPORT_DIR", str(tmp_path))
        monkeypatch.setenv("LANGSMITH_TRACING", "false")
        fake = {"single": lambda question, model_name: make_run(framework="single", question=question.id)}
        monkeypatch.setattr(compare, "SINGLE_AGENT", fake)

    def save(self, model, *runs):
        data = {"model": model, "runs": [asdict(run) for run in runs]}
        compare.RUNS_PATH.write_text(json.dumps(data), encoding="utf-8")

    def test_keeps_other_versions_and_replaces_old_single(self):
        self.save("gpt-4.1-mini", make_run(note="людина"), make_run(framework="single", seconds=99.0))
        compare.main()
        _, runs = compare.load_runs()
        assert runs[0] == make_run(note="людина")
        assert len(runs) == 1 + compare.REPEATS * 2, "два питання без експорту"
        assert all(run.seconds != 99.0 for run in runs)
        assert "| kpi | single |" in compare.REPORT_PATH.read_text(encoding="utf-8")

    def test_other_model_stops(self):
        self.save("gpt-4.1", make_run())
        with pytest.raises(SystemExit, match="gpt-4.1"):
            compare.main()


class TestReport:
    """Звіт складається зі збережених вимірів, без моделі."""

    def test_rows_and_code_size(self):
        runs = [make_run(framework="langgraph"), make_run()]
        text = compare.report(runs, "gpt-4.1-mini")
        assert "| kpi | langgraph | 1/1 | 6 | 10000 | 500 | 12.0 |" in text
        assert "| kpi | crewai | 1/1 |" in text
        assert "| export |" not in text, "питання без прогонів рядка не має"

    def test_human_notes_are_shown(self):
        runs = [make_run(), make_run(ok=False, note="висновок хибний")]
        text = compare.report(runs, "gpt-4.1-mini")
        assert "| kpi | crewai | 1/2 |" in text
        assert "- kpi, crewai: висновок хибний" in text

    def test_single_agent_row(self):
        assert "| kpi | single | 1/1 |" in compare.report([make_run(framework="single")], "gpt-4.1-mini")

    def test_code_lines_skip_comments_and_docstrings(self, tmp_path):
        path = tmp_path / "a.py"
        path.write_text(
            '"""Док\nстринг."""\n\n# коментар\nX = """два\nрядки"""\n\n\ndef f():\n    """Док."""\n    return X  # 1\n',
            encoding="utf-8",
        )
        assert compare.code_lines(path) == 4
