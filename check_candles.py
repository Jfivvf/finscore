"""Проверка, какие свечи отдаёт moexalgo. Запуск: python check_candles.py [ТИКЕР]"""
import inspect
import sys
from datetime import datetime, timedelta
from importlib.metadata import version

import pandas as pd
from moexalgo import Ticker

ticker = (sys.argv[1] if len(sys.argv) > 1 else "SBER").upper()
start = (datetime.now() - timedelta(days=365)).strftime("%Y-%m-%d")
end = datetime.now().strftime("%Y-%m-%d")

print("moexalgo", version("moexalgo"))
obj = Ticker(ticker)
print("тип объекта:", type(obj).__name__)
print("сигнатура candles:", inspect.signature(obj.candles))
print("описание:", (inspect.getdoc(obj.candles) or "нет")[:1500])
print(f"запрашиваем {ticker}: {start} .. {end}\n")


def report(name, **kwargs):
    try:
        c = Ticker(ticker).candles(start=start, end=end, **kwargs)
        df = c if isinstance(c, pd.DataFrame) else pd.DataFrame(c)
        if df.empty:
            print(f"{name}: пусто")
            return
        df["begin"] = pd.to_datetime(df["begin"])
        df = df.sort_values("begin")
        print(f"{name}: строк={len(df)}, первая={df['begin'].iloc[0]}, последняя={df['begin'].iloc[-1]}, "
              f"шаг={df['begin'].diff().median()}, последняя цена={df['close'].iloc[-1]}")
    except Exception as e:
        print(f"{name}: ошибка {type(e).__name__}: {e}")


report("по умолчанию (period=None)")
for p in ("1D", "1h", "10min"):
    report(f"period={p!r}", period=p)