from pathlib import Path
from typing import Any, Dict, List
import urllib3

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from src.market import compute_metrics

from src.client import get_client
from src.state import State

urllib3.disable_warnings()

DIR = Path(__file__).parent
with open(DIR / "quant_prompt.txt", "r", encoding="UTF-8") as f:
    prompt = f.read()


@tool
def fetch_quant_metrics(tickers: List[str]) -> Dict[str, Any]:
    """
    Инструмент для сбора технических и рыночных данных с Московской биржи (MOEX).
    Принимает список тикеров компаний (например, ['SBER'] или ['SBER', 'LKOH', 'YDEX']).
    Возвращает словарь с метриками по каждому тикеру.
    """
    if isinstance(tickers, str):
        tickers = [tickers]

    # Очищаем и убираем дубликаты с сохранением порядка
    unique_tickers = list(dict.fromkeys(t.strip().upper() for t in tickers if t and t.strip()))

    if not unique_tickers:
        return {"error": "Передан пустой список тикеров."}

    return {ticker: compute_metrics(ticker) for ticker in unique_tickers}


def invoke_with_retry(model, messages):
    """Один повтор при сбое сети или токена."""
    for attempt in (1, 2):
        try:
            return model.invoke(messages)
        except Exception as e:
            print(f"[Quant Agent] попытка {attempt} не удалась: {e}")
            if attempt == 2:
                raise


def quant_data_node(state: State) -> dict:
    """Узел графа, извлекающий тикеры из запроса и собирающий по ним тех. метрики."""
    llm = get_client()
    quant_llm_with_tools = llm.bind_tools([fetch_quant_metrics])
    task = state["task"]
    print(f"\n[Quant Agent] Получен запрос из графа: {task}")

    try:
        ai_response = invoke_with_retry(quant_llm_with_tools, [SystemMessage(content=prompt),
                                                                       HumanMessage(content=task)])

        if not ai_response.tool_calls:
            print("[Quant Agent] Ошибка: ИИ не нашел тикеры в запросе.")
            return {
                "tickers": [],
                "quant_data": {"error": "ИИ не смог извлечь тикеры из запроса."},
            }

        extracted_tickers: List[str] = []
        all_metrics: Dict[str, Any] = {}

        # Поддерживаем как один вызов со списком тикеров, так и несколько параллельных вызовов
        for tool_call in ai_response.tool_calls:
            args = tool_call.get("args", {})
            raw_tickers = args.get("tickers") or args.get("ticker")

            if isinstance(raw_tickers, str):
                raw_tickers = [raw_tickers]
            if not raw_tickers:
                continue

            print(f"[Quant Agent] Запуск вычислений для тикеров: {raw_tickers}")
            batch_data = fetch_quant_metrics.invoke({"tickers": raw_tickers})

            if isinstance(batch_data, dict):
                for ticker, metrics in batch_data.items():
                    if ticker != "error" and ticker not in extracted_tickers:
                        extracted_tickers.append(ticker)
                    all_metrics[ticker] = metrics

        print(f"[Quant Agent] Готово. Обработаны тикеры: {extracted_tickers}\n")
        print(f"[Quant Agent] Данные: {all_metrics}\n")
        return {
            "tickers": extracted_tickers,
            "quant_data": all_metrics,
        }

    except Exception as e:
        print(f"[Quant Agent] Сбой LLM: {str(e)}")
        return {
            "tickers": [],
            "quant_data": {"error": f"Сбой LLM: {str(e)}"},
        }

