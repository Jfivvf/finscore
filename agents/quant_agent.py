from pathlib import Path
from typing import Any, Dict, List
import urllib3
import numpy as np
from langchain_core.tools import tool
from src.client import get_client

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

def _safe_round(val: Any) -> float | None:
    """Безопасное округление с конвертацией numpy-типов в стандартный float."""
    return float(round(val, 2)) if pd.notna(val) else None

class QueryTickers(BaseModel):
    """Тикеры компаний из запроса"""
    tickers: list[str] = Field(description="Тикеры MOEX всех компаний из запроса")

    try:
    except Exception as e:


def quant_data_node(state: State) -> dict:
    llm = get_client()
    quant_llm_with_tools = llm.bind_tools([fetch_quant_metrics])
    print(f"\n[Quant Agent] Получен запрос из графа: {task}")

    try:

        if not ai_response.tool_calls:




    except Exception as e:
