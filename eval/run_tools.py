"""Tool Call Execution Rate + сверка цены с независимым источником (MOEX ISS).
Запуск: python -m eval.run_tools   (нужна сеть, ключ GigaChat не нужен)"""
import json
import urllib.request
from pathlib import Path

from src import tool_log
from src.market import compute_metrics

TICKERS = "SBER GAZP LKOH VTBR ROSN YDEX NVTK GMKN TATN MTSS MGNT ALRS CHMF NLMK PLZL SNGS AFLT MOEX PHOR OZON".split()
TOLERANCE = 0.01  # 1%: между двумя запросами цена успевает чуть измениться


def iss_last_price(ticker):
    url = (f"https://iss.moex.com/iss/engines/stock/markets/shares/boards/TQBR/securities/{ticker}.json"
           "?iss.only=marketdata&marketdata.columns=SECID,LAST")
    with urllib.request.urlopen(url, timeout=15) as r:
        rows = json.load(r)["marketdata"]["data"]
    return rows[0][1] if rows and rows[0][1] else None


@tool_log.tool_call("moex_iss_price")
def iss_check(ticker):
    price = iss_last_price(ticker)
    return {"price": price} if price else None


def sane(m):
    t, r = m["technical_indicators"], m["risk_metrics"]
    return (m["current_price"] or 0) > 0 and t["RSI_14"] is not None and 0 <= t["RSI_14"] <= 100 and r["max_drawdown_52w_pct"] <= 0


def main():
    tool_log.reset()
    rows = []
    for t in TICKERS:
        m = compute_metrics(t)
        ok = "error" not in m
        ref = None
        try:
            ref = (iss_check(t) or {}).get("price")
        except Exception:
            pass
        close = bool(ok and ref and abs(m["current_price"] - ref) / ref <= TOLERANCE)
        rows.append((t, ok, ok and sane(m), ref is not None, close, m.get("current_price"), ref))
    rate, n = tool_log.success_rate("moex_candles")
    checked = [r for r in rows if r[3]]
    lines = ["# Tool Call Execution Rate", "",
             f"- Вызовов moex_candles: {n}, успешных: **{rate:.0%}**",
             f"- Результат прошёл проверку здравого смысла: {sum(r[2] for r in rows)}/{len(rows)}",
             f"- Цена совпала с MOEX ISS (±{TOLERANCE:.0%}): {sum(r[4] for r in checked)}/{len(checked)}", "",
             "| Тикер | Вызов ок | Sanity | Цена агента | Цена ISS |", "|---|---|---|---|---|"]
    lines += [f"| {t} | {'да' if a else 'нет'} | {'да' if b else 'нет'} | {p} | {i} |" for t, a, b, _, _, p, i in rows]
    report = "\n".join(lines) + "\n"
    (Path(__file__).parent / "tools_report.md").write_text(report, encoding="UTF-8")
    print(report)


if __name__ == "__main__":
    main()
