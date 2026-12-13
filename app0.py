import re
import time

import plotly.graph_objects as go
import streamlit as st
from langchain_core.messages import HumanMessage
from agents.debate_utils import DEFAULT_ROUNDS, MAX_ROUNDS, MIN_ROUNDS
from src.graph import build_graph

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
    result = {"trace": [], "history": [], "final": "", "error": "", "notice": "", "quant": {}}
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
                    if node == "quant_agent":
                        result["quant"] = payload.get("quant_data") or {}
                    if node in ("bull", "bear"):
                        entry = payload["debate_history"][-1]
                        result["history"].append(entry)
                        show_turn(entry)
                    if node == "synthesizer":
                        result["final"] = payload.get("final", "")
        except Exception as e:
            result["error"] = f"{type(e).__name__}: {e}"
            status.update(label="Ошибка", state="error")
            return result
        status.update(label="Готово", state="complete")
    return result


def score_gauge(score):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=score,
        number={"valueformat": "+.2f"},
        title={"text": "Скоринговый балл"},
        gauge={
            "axis": {"range": [-1, 1]},
            "bar": {"color": "#333"},
            "steps": [
                {"range": [-1, -0.2], "color": "#f4a6a6"},
                {"range": [-0.2, 0.2], "color": "#e6e6e6"},
                {"range": [0.2, 1], "color": "#a6e3b0"},
            ],
        },
    ))
    fig.update_layout(height=260, margin=dict(l=20, r=20, t=50, b=10))
    return fig


def render_quant(quant):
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
            st.plotly_chart(score_gauge(float(match.group(1))), use_container_width=True)
        st.text(result["final"])
        st.download_button("Скачать отчёт", result["final"], file_name="report.txt", mime="text/plain")


st.set_page_config(page_title="FinScore", page_icon="📈", layout="wide")
st.title("FinScore: мультиагентный скоринг активов")

question = st.text_input("Что оценить?", placeholder="Например: сравни Сбербанк и ВТБ, SBER")
rounds = st.slider("Раундов дебатов", MIN_ROUNDS, MAX_ROUNDS, DEFAULT_ROUNDS)

if st.button("Запустить", type="primary", disabled=not question.strip()):
    st.session_state["result"] = run_graph(question.strip(), rounds)
    st.rerun()
elif "result" in st.session_state:
    render_result(st.session_state["result"])
