"""Хранилище последних лучших состояний,
постоянная память best.json"""
import json
from pathlib import Path

FILE_PATH = Path(__file__).parent.resolve() / "best.json"
MAX_STATES = 4

def read():
    try:
        with FILE_PATH.open("r", encoding="utf-8") as f:
            cur = json.load(f)
        return cur
    except:
        with FILE_PATH.open("w", encoding="utf-8") as f:
            json.dump([], f, indent=2)
        return []


def save_best(result):
    best = read()
    print(best)
    if len(best) == MAX_STATES:
        best = best[1:]
    result = result.copy()
    result.pop("id")
    result.pop("trace")
    result.pop("notice")
    best.append(result)
    with FILE_PATH.open("w", encoding="utf-8") as f:
        json.dump(best, f, indent=2, ensure_ascii=False)
