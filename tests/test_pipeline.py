import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent

FAKE_CLIENT = '''
import json
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage
from langchain_core.outputs import ChatGeneration, ChatResult
from langchain_core.runnables import RunnableLambda

USAGE = {"input_tokens": 7, "output_tokens": 3, "total_tokens": 10}


class FakeChat(BaseChatModel):
    max_tokens: int = 600
    @property
    def _llm_type(self):
        return "fake"

    def bind_tools(self, tools, **kwargs):
        return self

    def _generate(self, messages, stop=None, run_manager=None, **kwargs):
        if messages[0].content.startswith("Ты Quant Agent"):
            call = {"name": "fetch_quant_metrics", "args": {"ticker": "lkoh"}, "id": "1"}
            message = AIMessage(content="", tool_calls=[call], usage_metadata=USAGE)
            return ChatResult(generations=[ChatGeneration(message=message)])
        message = AIMessage(content=answer(messages[0].content, messages[-1].content), usage_metadata=USAGE)
        return ChatResult(generations=[ChatGeneration(message=message)])

    def with_structured_output(self, schema, include_raw=False):
        def call(messages):
            raw = self.invoke(messages)
            return {"raw": raw, "parsed": schema(**json.loads(raw.content)), "parsing_error": None}
        return RunnableLambda(call)


def answer(system, user):
    if system.startswith("Проверь каждое утверждение"):
        checks = [{"id": entry["id"], "supported": True} for entry in json.loads(user)]
        return json.dumps({"checks": checks})
    if system.startswith("Роль: классификатор"):
        kind = "irrelevant" if "погода" in user else "information" if "сколько" in user else "choice"
        return json.dumps({"task": user, "task_type": kind}, ensure_ascii=False)
    if system.lower().startswith("роль: бык"):
        assert "LKOH" in user, "бык не получил данные биржи"
        return "БЫК: выручка 25 млрд"
    if system.lower().startswith("роль: медведь"):
        assert "БЫК" in user, "медведь не видит довод быка"
        return "МЕДВЕДЬ: акции упали на 3%"
    if "судья" in system:
        assert "БЫК" in user and "МЕДВЕДЬ" in user, "судья не получил аргументы"
        return json.dumps({"missing": "Нет данных о прибыли.", "arguments": [
            {"side": "bull", "text": "Выручка 25 млрд", "strength": 5, "evidence": "strong", "source": 1},
            {"side": "bull", "text": "Газпром получил 20 млрд", "strength": 5, "evidence": "strong", "source": 3},
            {"side": "bear", "text": "Акции упали на 3%", "strength": 2, "evidence": "strong", "source": 2},
        ]}, ensure_ascii=False)
    if "Утверждение" in user:
        return json.dumps({"supported": True})
    return "Выручка 25 млрд [1]."


def get_client(temperature=0.1):
    return FakeChat()
'''

FAKE_DATA_AGENT = '''
from langchain_core.messages import AIMessage
from src.client import USAGE

DATABASE = "Выручка Лукойла составила 25 млрд рублей. Однако акции Лукойла упали на 3%. Газпром получил 20 млрд рублей."


def data_agent_node(state):
    citations = ["Выручка Лукойла составила 25 млрд рублей", "акции Лукойла упали на 3%",
                 "Газпром получил 20 млрд рублей"]
    return {
        "data": citations[:1] if "мало" in state["task"] else citations,
        "messages": [AIMessage(content="цитаты", usage_metadata=USAGE)],
    }
'''

FAKE_MOEXALGO = '''
from datetime import date, timedelta


class Ticker:
    def __init__(self, ticker):
        self.ticker = ticker

    def candles(self, start, end, period=None, **kwargs):
        rows = []
        for i in range(250):
            close = 100.5 + i
            rows.append({"begin": date.today() - timedelta(days=249-i), "open": close, "high": close + 1,
                         "low": close - 1, "close": close, "volume": 1000})
        return rows
'''

RUNNER = '''
import contextlib, io, json, sys
from agents.synthesizer import get_judge_model
from agents.data_agent import DATABASE
from eval.pipeline import run_question
from src.state import initial_state
from src.graph import build_graph

question = sys.argv[1]
with contextlib.redirect_stdout(io.StringIO()):
    graph = build_graph()
    result = graph.invoke(initial_state(question, 3))
    row = run_question(graph, {"question": question, "task_type": "choice"}, get_judge_model(), DATABASE)
rounds = [(h["round"], h["side"]) for h in result.get("debate_history", [])]
print(json.dumps({"final": result["final"], "row": row, "rounds": rounds}, ensure_ascii=False))
'''


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    copy = tmp_path_factory.mktemp("project")
    for name in ("agents", "eval", "src", "main.py", "__init__.py"):
        source = ROOT / name
        if source.is_dir():
            shutil.copytree(source, copy / name, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy(source, copy / name)
    (copy / "src" / "client.py").write_text(FAKE_CLIENT, encoding="UTF-8")
    (copy / "agents" / "data_agent.py").write_text(FAKE_DATA_AGENT, encoding="UTF-8")
    (copy / "runner.py").write_text(RUNNER, encoding="UTF-8")
    (copy / "moexalgo.py").write_text(FAKE_MOEXALGO, encoding="UTF-8")
    return copy


def run(project, question):
    done = subprocess.run(
        [sys.executable, "runner.py", question], cwd=project, capture_output=True, text=True, encoding="UTF-8"
    )
    assert done.returncode == 0, done.stderr
    return json.loads(done.stdout.splitlines()[-1])


def test_debate_reaches_judge(project):
    result = run(project, "оцени компанию")
    assert result["rounds"] == [[1, "bull"], [1, "bear"], [2, "bull"], [2, "bear"], [3, "bull"], [3, "bear"]]
    final = result["final"]
    assert "Вердикт: Привлекательный" in final
    assert "Итог: Перевес на стороне быка." in final
    assert "Не хватает данных: Нет данных о прибыли." in final
    assert "Источники:" in final
    assert "[4] Данные биржи: ticker: LKOH" in final
    assert "current_price: 349.5" in final


def test_information_skips_debate(project):
    result = run(project, "сколько выручка")
    assert result["final"] == "Выручка 25 млрд [1]."
    assert result["rounds"] == []


def test_few_citations_give_neutral_verdict(project):
    final = run(project, "мало данных")["final"]
    assert "Вердикт: Нейтральный" in final
    assert "Подтверждён один факт" in final
    assert "Выручка 25 млрд [1]" in final
    assert "уверенность: низкая" in final


def test_irrelevant_stops_at_orchestrator(project):
    result = run(project, "какая погода")
    assert result["final"] == ""
    assert result["row"]["route_ok"] is False
    assert result["row"]["fidelity"] is None


def test_pipeline_metrics(project):
    row = run(project, "оцени компанию")["row"]
    assert row["route_ok"] is True
    assert row["fidelity"] == 1
    assert row["faithfulness"] == 1
    assert row["checked"] == row["supported"] == 3
    assert row["tokens"] == 100  # оркестратор, агент данных, 6 реплик, судья и проверка доводов
