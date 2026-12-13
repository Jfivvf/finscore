"""Streamlit-интерфейс. Запуск: streamlit run app.py"""
import re
import time

import plotly.graph_objects as go
from plotly.subplots import make_subplots
import streamlit as st
from langchain_core.messages import HumanMessage

from agents.debate_utils import DEFAULT_ROUNDS, MAX_ROUNDS, MIN_ROUNDS
from src.graph import build_graph

# Откуда агенты берут данные. Если подключите реальный RAG по отчётам МСФО, поправьте этот текст.
DOCS_SOURCE = "Тестовая база агента данных (небольшой набор фактов в его промпте, реальные отчёты МСФО пока не подключены)."
MARKET_SOURCE = "Московская биржа, дневные свечи за последние 365 дней (библиотека moexalgo)."
LLM_SOURCE = "Языковая модель GigaChat-2 (агенты: оркестратор, данные, быки/медведи, судья)."

AVATAR = {"bull": "🐂", "bear": "🐻"}
TITLE = {"bull": "Бык", "bear": "Медведь"}


def initial_state(question, rounds):
    return {
        "messages": [HumanMessage(content=question)],
        "task": "",
        "task_type": "irrelevant",
        "ticker": "",
        "quant_data": {},
        "data": [],
        "bull_argument": "",
        "bear_argument": "",
        "final": "",
        "max_rounds": rounds,
        "debate_round": 0,
        "debate_history": [],
    }


def describe(node, payload):
    """Строка для панели трассировки по обновлению узла."""
    if node == "orchestrator":
        return f"Оркестратор: тип запроса «{payload.get('task_type')}», задача: {payload.get('task')}"
    if node == "data_agent":
        return f"Агент данных: найдено цитат — {len(payload.get('data', []))}"
    if node == "quant_agent":
        err = (payload.get("quant_data") or {}).get("error")
        return f"Quant: ошибка — {err}" if err else f"Quant: данные биржи по тикеру {payload.get('ticker')} получены"
    if node in ("bull", "bear"):
        entry = payload["debate_history"][-1]
        return f"{TITLE[node]}: раунд {entry['round']}"
    if node == "synthesizer":
        return "Судья: вердикт вынесен"
    return node


def show_turn(entry):
    with st.chat_message("assistant", avatar=AVATAR[entry["side"]]):
        st.markdown(f"**{TITLE[entry['side']]}, раунд {entry['round']}**")
        st.write(entry["text"])


def run_graph(question, rounds):
    """Запускает граф и показывает ход работы по мере выполнения."""
    result = {"trace": [], "history": [], "final": "", "error": "", "notice": "", "quant": {}, "ticker": "", "citations": []}
    started = time.time()
    with st.status("Агенты работают...", expanded=True) as status:
        try:
            for update in build_graph().stream(initial_state(question, rounds), stream_mode="updates"):
                for node, payload in update.items():
                    payload = payload or {}
                    line = f"{time.time() - started:5.1f} c | {describe(node, payload)}"
                    result["trace"].append(line)
                    st.write(line)
                    if node == "orchestrator" and payload.get("task_type") == "irrelevant":
                        result["notice"] = "Вопрос не относится к финансам и экономике, попробуйте переформулировать."
                    if node == "data_agent":
                        result["citations"] = payload.get("data") or []
                    if node == "quant_agent":
                        result["quant"] = payload.get("quant_data") or {}
                        result["ticker"] = payload.get("ticker", "")
                    if node in ("bull", "bear"):
                        entry = payload["debate_history"][-1]
                        result["history"].append(entry)
                        show_turn(entry)
                    if node == "synthesizer":
                        result["final"] = payload.get("final", "")
        except Exception as e:  # показываем ошибку в интерфейсе, а не роняем страницу
            result["error"] = f"{type(e).__name__}: {e}"
            status.update(label="Ошибка", state="error")
            return result
        status.update(label="Готово", state="complete")
    return result


def score_gauge(score):
    """Горизонтальная шкала балла: не ломается при изменении масштаба страницы."""
    fig = go.Figure(go.Indicator(
        mode="number+gauge",
        value=score,
        number={"valueformat": "+.2f", "font": {"size": 36}},
        title={"text": "Скоринговый балл", "font": {"size": 16}},
        gauge={
            "shape": "bullet",
            "axis": {"range": [-1, 1]},
            "bar": {"color": "#333", "thickness": 0.5},
            "steps": [
                {"range": [-1, -0.2], "color": "#f4a6a6"},
                {"range": [-0.2, 0.2], "color": "#e6e6e6"},
                {"range": [0.2, 1], "color": "#a6e3b0"},
            ],
        },
    ))
    fig.update_layout(height=180, margin=dict(l=40, r=40, t=60, b=30))
    return fig


@st.cache_data(ttl=3600, show_spinner=False)
def load_candles(ticker):
    """Дневные свечи MOEX за год и индикаторы (те же формулы, что в quant_agent)."""
    import pandas as pd
    from datetime import datetime, timedelta
    from moexalgo import Ticker

    start = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
    end = datetime.now().strftime("%Y-%m-%d")
    candles = Ticker(ticker.upper()).candles(start=start, end=end)
    df = candles if isinstance(candles, pd.DataFrame) else pd.DataFrame(candles)
    if df.empty:
        return df
    df = df[["begin", "open", "high", "low", "close", "volume"]].copy()
    df = df.sort_values("begin").reset_index(drop=True)
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(window=14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(window=14).mean()
    df["RSI_14"] = 100 - (100 / (1 + gain / loss))
    df["SMA_50"] = df["close"].rolling(window=50).mean()
    df["SMA_200"] = df["close"].rolling(window=200).mean()
    return df


def price_figure(df, ticker):
    """Свечи + SMA, объём и RSI."""
    fig = make_subplots(rows=3, cols=1, shared_xaxes=True, vertical_spacing=0.04,
                        row_heights=[0.6, 0.2, 0.2])
    fig.add_trace(go.Candlestick(x=df["begin"], open=df["open"], high=df["high"], low=df["low"],
                                 close=df["close"], name="Цена"), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["begin"], y=df["SMA_50"], name="SMA 50", line=dict(width=1.5)), row=1, col=1)
    fig.add_trace(go.Scatter(x=df["begin"], y=df["SMA_200"], name="SMA 200", line=dict(width=1.5)), row=1, col=1)
    fig.add_trace(go.Bar(x=df["begin"], y=df["volume"], name="Объём", showlegend=False), row=2, col=1)
    fig.add_trace(go.Scatter(x=df["begin"], y=df["RSI_14"], name="RSI 14", showlegend=False), row=3, col=1)
    fig.add_hline(y=70, line_dash="dot", row=3, col=1)
    fig.add_hline(y=30, line_dash="dot", row=3, col=1)
    fig.update_yaxes(title_text="Цена, ₽", row=1, col=1)
    fig.update_yaxes(title_text="Объём", row=2, col=1)
    fig.update_yaxes(title_text="RSI", range=[0, 100], row=3, col=1)
    fig.update_layout(title=f"{ticker}: котировки", height=650, xaxis_rangeslider_visible=False,
                      legend=dict(orientation="h", y=1.08), margin=dict(l=10, r=10, t=80, b=10))
    return fig


def render_prices(ticker):
    if not ticker or ticker == "UNKNOWN":
        return
    try:
        df = load_candles(ticker)
    except Exception as e:
        st.warning(f"Не удалось загрузить котировки {ticker}: {type(e).__name__}: {e}")
        return
    if df.empty:
        st.warning(f"Нет торговых данных по тикеру {ticker}.")
        return
    st.plotly_chart(price_figure(df, ticker), use_container_width=True)
    st.caption(f"Источник: {MARKET_SOURCE}")


def render_sources(result):
    with st.expander("Источники данных", expanded=False):
        st.markdown("**Документы.** " + DOCS_SOURCE)
        if result.get("citations"):
            for i, c in enumerate(result["citations"], 1):
                st.markdown(f"[{i}] {c}")
        quant = result.get("quant") or {}
        if quant and not quant.get("error"):
            st.markdown(f"**Рынок.** {MARKET_SOURCE} Метрики посчитаны на дату {quant.get('date')}.")
        st.markdown("**Модель.** " + LLM_SOURCE)
        st.caption("Автоматический анализ, не инвестиционная рекомендация.")


def render_quant(quant):
    """Метрики с биржи, если они есть."""
    if not quant or quant.get("error"):
        if quant.get("error"):
            st.warning(f"Данные биржи недоступны: {quant['error']}")
        return
    tech, risk = quant.get("technical_indicators", {}), quant.get("risk_metrics", {})
    st.subheader(f"Данные биржи: {quant.get('ticker')}")
    cols = st.columns(6)
    items = [
        ("Цена", quant.get("current_price")),
        ("RSI 14", tech.get("RSI_14")),
        ("SMA 50", tech.get("SMA_50")),
        ("SMA 200", tech.get("SMA_200")),
        ("Волатильность 30д, %", risk.get("historical_volatility_30d_pct")),
        ("Просадка от макс. 52н, %", risk.get("max_drawdown_52w_pct")),
    ]
    for col, (label, value) in zip(cols, items):
        col.metric(label, "—" if value is None else value)


def render_result(result):
    if result["error"]:
        st.error(result["error"])
    if result.get("notice"):
        st.info(result["notice"])
    render_quant(result.get("quant"))
    render_prices(result.get("ticker"))
    if result["trace"]:
        with st.expander("Траектория рассуждений агентов", expanded=False):
            st.code("\n".join(result["trace"]), language=None)
    if result["history"]:
        st.subheader("Дебаты")
        for entry in result["history"]:
            show_turn(entry)
    if result["final"]:
        st.subheader("Итоговый отчёт")
        match = re.search(r"Балл:\s*([+-]?\d+(?:\.\d+)?)", result["final"])
        if match:
            _, middle, _ = st.columns([1, 3, 1])
            middle.plotly_chart(score_gauge(float(match.group(1))), use_container_width=True)
        st.text(result["final"])
        st.download_button("Скачать отчёт", result["final"], file_name="report.txt", mime="text/plain")
    if result["trace"]:
        render_sources(result)


st.set_page_config(page_title="FinScore", page_icon="📈", layout="wide")
st.title("📈 FinScore: мультиагентный скоринг активов")

question = st.text_input("Что оценить?", placeholder="Например: сравни Сбербанк и ВТБ, SBER")
rounds = st.slider("Раундов дебатов", MIN_ROUNDS, MAX_ROUNDS, DEFAULT_ROUNDS)

if st.button("Запустить", type="primary", disabled=not question.strip()):
    st.session_state["result"] = run_graph(question.strip(), rounds)
    st.rerun()  # перерисовываем из session_state, чтобы кнопка скачивания не стирала результат
elif "result" in st.session_state:
    render_result(st.session_state["result"])
