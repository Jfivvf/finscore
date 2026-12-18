"""Единый источник рыночных данных MOEX. Им пользуются и quant_agent, и график в app.py,
поэтому цифры над графиком и сам график всегда считаются по одним и тем же дневным свечам."""
from datetime import datetime, timedelta

import numpy as np
import pandas as pd

from src.tool_log import tool_call

PERIOD = "1D"          # ВАЖНО: без period moexalgo отдаёт минутные свечи -> цена/RSI/SMA считались бы не по дням
WARMUP_DAYS = 300      # запас истории для SMA-200
SOURCE = "Московская биржа (moexalgo), дневные свечи"


@tool_call("moex_candles")
def load_daily_candles(ticker: str, days: int = 365 + WARMUP_DAYS) -> pd.DataFrame:
    from moexalgo import Ticker  # ленивый импорт: расчёты тестируются без сети
    start = (datetime.now() - timedelta(days=days)).strftime("%Y-%m-%d")
    end = datetime.now().strftime("%Y-%m-%d")
    raw = Ticker(ticker.upper()).candles(start=start, end=end, period=PERIOD)
    df = raw if isinstance(raw, pd.DataFrame) else pd.DataFrame(raw)
    if df.empty:
        return df
    df = df[["begin", "open", "high", "low", "close", "volume"]].copy()
    df["begin"] = pd.to_datetime(df["begin"], errors="coerce")
    return df.dropna(subset=["begin"]).sort_values("begin").reset_index(drop=True)


def add_indicators(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    delta = df["close"].diff()
    gain = delta.where(delta > 0, 0).rolling(14).mean()
    loss = (-delta.where(delta < 0, 0)).rolling(14).mean()
    df["RSI_14"] = 100 - (100 / (1 + gain / loss))
    df["SMA_50"] = df["close"].rolling(50).mean()
    df["SMA_200"] = df["close"].rolling(200).mean()
    df["log_ret"] = np.log(df["close"] / df["close"].shift(1))
    return df


def last_year(df: pd.DataFrame) -> pd.DataFrame:
    cutoff = pd.Timestamp.now() - pd.Timedelta(days=365)
    return df[df["begin"] >= cutoff].reset_index(drop=True)


def metrics_from_candles(ticker: str, df: pd.DataFrame) -> dict:
    """Чистая функция (без сети): тестируется на искусственных данных."""
    if df.empty:
        return {"error": f"Нет торговых данных по тикеру {ticker}."}
    df = add_indicators(df)
    year = last_year(df)
    latest = df.iloc[-1]
    price = latest["close"]
    rnd = lambda v: round(float(v), 2) if pd.notna(v) else None
    trend = None
    if pd.notna(latest["SMA_50"]) and pd.notna(latest["SMA_200"]):
        trend = "Bullish" if latest["SMA_50"] > latest["SMA_200"] else "Bearish"
    return {
        "ticker": ticker,
        "date": str(latest["begin"])[:10],
        "current_price": rnd(price),
        "technical_indicators": {
            "RSI_14": rnd(latest["RSI_14"]),
            "SMA_50": rnd(latest["SMA_50"]),
            "SMA_200": rnd(latest["SMA_200"]),
            "trend_signal": trend,
        },
        "risk_metrics": {
            "historical_volatility_30d_pct": rnd(df["log_ret"].tail(30).std() * np.sqrt(252) * 100),
            "max_drawdown_52w_pct": rnd((price / year["high"].max() - 1) * 100),
        },
    }


def compute_metrics(ticker: str) -> dict:
    ticker = ticker.upper()
    try:
        return metrics_from_candles(ticker, load_daily_candles(ticker))
    except Exception as e:
        return {"error": f"Ошибка расчета метрик для {ticker}: {e}"}
