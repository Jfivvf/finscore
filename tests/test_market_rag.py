import numpy as np
import pandas as pd

from eval.rag_eval import evaluate
from src import tool_log
from src.market import metrics_from_candles
from src.rag import Bm25Index, Chunk, split_text


def candles(n=300, start=100.0):
    close = start + np.arange(n, dtype=float)  # строго растущий ряд: ответ известен заранее
    return pd.DataFrame({"begin": pd.date_range(end=pd.Timestamp.now().normalize(), periods=n),
                         "open": close, "high": close + 1, "low": close - 1, "close": close, "volume": 1})


def test_metrics_on_known_series():
    m = metrics_from_candles("TEST", candles())
    assert m["current_price"] == 399.0
    assert m["technical_indicators"]["SMA_50"] == 374.5          # среднее 350..399
    assert m["technical_indicators"]["RSI_14"] == 100.0 or m["technical_indicators"]["RSI_14"] > 99
    assert m["technical_indicators"]["trend_signal"] == "Bullish"
    assert m["risk_metrics"]["max_drawdown_52w_pct"] < 0         # high = 400 > close


def test_empty_candles_give_error():
    assert "error" in metrics_from_candles("X", pd.DataFrame())


def test_tool_call_log_counts_failures():
    tool_log.reset()

    @tool_log.tool_call("t")
    def f(x):
        if x == 0:
            raise ValueError("boom")
        return {"ok": 1} if x == 1 else {"error": "bad"}

    f(1)
    f(2)
    try:
        f(0)
    except ValueError:
        pass
    assert tool_log.success_rate("t") == (1 / 3, 3)


def test_rag_returns_verbatim_chunks_and_metrics():
    text = "Выручка составила 410 млрд рублей за год.\n\nЧисленность персонала 14 тысяч человек на конец года."
    idx = Bm25Index([Chunk(t, "a.txt") for t in split_text(text)])
    hits = idx.search("какая выручка")
    assert hits and hits[0][1].text.startswith("Выручка составила 410")
    res = evaluate(idx, [{"question": "какая выручка", "relevant_if_contains": [["410 млрд"]]}])
    assert res["precision_at_k"] == 1 and res["hit_rate"] == 1
    assert idx.search("погода в Сочи") == []
