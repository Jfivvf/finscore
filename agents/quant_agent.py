import re
from pathlib import Path
import urllib3
from pydantic import BaseModel, Field
from typing import Dict, Any
from langchain_core.tools import tool
from langchain_core.messages import SystemMessage, HumanMessage
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from typing import Dict, Any
from moexalgo import Ticker
from langchain_core.tools import tool
from src.state import State
from src.client import get_client
from src.market import compute_metrics

# инженерные фиксы
urllib3.disable_warnings()
# os.environ["OPENBLAS_NUM_THREADS"] = "1"
# os.environ["MKL_NUM_THREADS"] = "1"

DIR = Path(__file__).parent
with open(DIR / "quant_prompt.txt", "r", encoding="UTF-8") as f:
    prompt = f.read()

@tool
def fetch_quant_metrics(ticker: str) -> Dict[str, Any]:
    """
    Инструмент для сбора жестких финансовых и рыночных данных с Московской биржи.
    Принимает тикер компании (например, 'SBER', 'LKOH').
    """
    # расчёт вынесен в src/market.py: тот же код и те же дневные свечи использует график в app.py
    return compute_metrics(ticker)


MAX_COMPANIES = 3

TICKERS_PROMPT = (
    "Из запроса пользователя выпиши тикеры Московской биржи всех компаний, о которых он спрашивает "
    "(например SBER, VTBR, LKOH, GAZP). Не больше 3. Если компании в запросе не названы, верни пустой список."
)


class QueryTickers(BaseModel):
    """Тикеры компаний из запроса"""
    tickers: list[str] = Field(description="Тикеры MOEX всех компаний из запроса")


def invoke_with_retry(model, messages):
    """Один повтор при сбое сети или токена."""
    for attempt in (1, 2):
        try:
            return model.invoke(messages)
        except Exception as e:
            print(f"[Quant Agent] попытка {attempt} не удалась: {e}")
            if attempt == 2:
                raise


def extra_tickers(task, first):
    """Другие компании из запроса. Нужно, потому что модель вызывает инструмент один раз за ответ."""
    try:
        model = get_client().with_structured_output(QueryTickers)
        res = invoke_with_retry(model, [SystemMessage(content=TICKERS_PROMPT), HumanMessage(content=task)])
        found = [str(t).strip().upper() for t in (res.tickers if res else [])]
    except Exception as e:
        print(f"[Quant Agent] не удалось определить остальные тикеры: {e}")
        return []
    result = []
    for t in found:
        if re.fullmatch(r"[A-Z0-9]{2,6}", t) and t != first and t not in result:
            result.append(t)
    return result[:MAX_COMPANIES - 1]


def quant_data_node(state: State) -> dict:
    """Узел графа: определяет тикеры из запроса и собирает данные биржи по каждому."""
    llm = get_client()
    quant_llm_with_tools = llm.bind_tools([fetch_quant_metrics])
    task = state['task']
    print(f"\n[Quant Agent] Получен запрос из графа: {task}")

    try:
        ai_response = invoke_with_retry(quant_llm_with_tools, [SystemMessage(content=prompt),
                                                              HumanMessage(content=task)])

        if not ai_response.tool_calls:
            print("[Quant Agent] Ошибка: ИИ не нашел тикер в запросе.")
            return {"quant_data": {"error": "ИИ не смог преобразовать промпт в вызов функции."}}

        tool_call = ai_response.tool_calls[0]
        first = str(tool_call['args'].get('ticker', 'UNKNOWN')).upper()
        print(f"[Quant Agent] ИИ извлек тикер '{first}' и запустил вычисления...")

        companies = {first: fetch_quant_metrics.invoke({"ticker": first})}
        for t in extra_tickers(task, first):
            print(f"[Quant Agent] дополнительный тикер '{t}'")
            companies[t] = fetch_quant_metrics.invoke({"ticker": t})
        print(companies, "\n\n")

        # одна компания: прежний плоский формат, несколько: {"companies": {тикер: метрики}}
        quant_data = companies[first] if len(companies) == 1 else {"companies": companies}
        return {"ticker": first, "quant_data": quant_data}

    except Exception as e:
        print(f"Сбой LLM: {str(e)}")
        return {"quant_data": {"error": f"Сбой LLM: {str(e)}"}}
