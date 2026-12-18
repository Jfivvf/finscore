"""Лог внешних вызовов (API биржи и т.п.) для метрики Tool Call Execution Rate."""
import json
import os
import threading
import time
from functools import wraps
from pathlib import Path

_LOCK = threading.Lock()
CALLS: list[dict] = []
LOG_PATH = os.getenv("TOOL_LOG_PATH")  # необязательно: дублировать лог в jsonl


def record(name, ok, seconds, error=""):
    row = {"tool": name, "ok": bool(ok), "seconds": round(seconds, 3), "error": error, "ts": time.time()}
    with _LOCK:
        CALLS.append(row)
        if LOG_PATH:
            with open(Path(LOG_PATH), "a", encoding="UTF-8") as f:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")


def tool_call(name):
    """Декоратор: успех = нет исключения и непустой результат без ключа 'error'."""
    def deco(fn):
        @wraps(fn)
        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            try:
                result = fn(*args, **kwargs)
            except Exception as e:
                record(name, False, time.perf_counter() - start, f"{type(e).__name__}: {e}")
                raise
            empty = result is None or (hasattr(result, "empty") and result.empty)
            err = result.get("error") if isinstance(result, dict) else None
            record(name, not empty and not err, time.perf_counter() - start,
                   "пустой ответ" if empty else (err or ""))
            return result
        return wrapper
    return deco


def reset():
    with _LOCK:
        CALLS.clear()


def success_rate(tool=None):
    with _LOCK:
        rows = [c for c in CALLS if tool in (None, c["tool"])]
    return (sum(c["ok"] for c in rows) / len(rows) if rows else None), len(rows)
