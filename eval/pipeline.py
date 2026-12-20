import re
import statistics
import time
from pathlib import Path

from agents.debate_utils import DEFAULT_ROUNDS
from agents.synthesizer import MARKUP_RE, get_sources, get_tickers
from eval.faithfulness import aggregate_faithfulness, evaluate_faithfulness
from src.state import initial_state

DATA_PROMPT = Path(__file__).parent.parent / "agents" / "data_agent_prompt.txt"


def load_database():
    """Дословность измерима только при наличии исходной текстовой базы."""
    text = DATA_PROMPT.read_text(encoding="UTF-8")
    database = text.partition("База данных:")[2].partition("Пример:")[0].strip()
    return database or None


def normalize(text):
    """Текст без разметки, пробелов и регистра."""
    return re.sub(r"\s+", " ", MARKUP_RE.sub("", text)).strip(" .;,\"«»").lower()


def citation_fidelity(citations, database):
    """Доля цитат, дословно найденных в базе."""
    if not citations or not database:
        return None
    base = normalize(database)
    quotes = [normalize((c.get("text") if isinstance(c, dict) else c) or "") for c in citations]
    return sum(bool(q) and q in base for q in quotes) / len(quotes)


def count_tokens(messages):
    """Сумма токенов всех агентов."""
    total = 0
    for m in messages:
        usage = getattr(m, "usage_metadata", None) or {}
        total += usage.get("total_tokens", 0)
    return total


def run_question(graph, case, judge_model, database):
    """Прогоняет вопрос через граф и считает метрики."""
    expected = case.get("task_type") or case["expected_type"]
    start = time.perf_counter()
    result = graph.invoke(initial_state(case["question"], DEFAULT_ROUNDS))
    seconds = time.perf_counter() - start

    if result["task_type"] == "netError":
        raise ConnectionError("Нет связи с моделью. Замер остановлен, предыдущий отчёт сохранён.")
    sources = get_sources(result)
    check = evaluate_faithfulness(result["final"], sources, judge_model, case["question"])
    return {
        "question": case["question"],
        "sample": case.get("sample"),
        "expected": expected,
        "task_type": result["task_type"],
        "route_ok": result["task_type"] == expected,
        "tickers": get_tickers(result),
        "expected_tickers": [t.strip().upper() for t in case["expected_tickers"]] if "expected_tickers" in case else None,
        "fidelity": citation_fidelity(result.get("data"), database),
        "sources": sources,
        "details": check["details"],
        "answer": result["final"].partition("Источники:")[0].strip(),
        **aggregate_faithfulness([check]),
        "tokens": count_tokens(result["messages"]),
        "seconds": seconds,
    }


def mean(values):
    """Среднее без None."""
    values = [v for v in values if v is not None]
    return statistics.mean(values) if values else None


def percent(value):
    """Число в проценты или «нет данных»."""
    return "нет данных" if value is None else f"{value:.2%}"


def coverage(rows):
    topical = [r for r in rows if r["expected"] != "irrelevant"]
    covered = sum(r["supported"] > 0 for r in topical)
    if not topical:
        return "нет данных"
    return f"{covered} из {len(topical)} ({percent(covered / len(topical))})"


def to_markdown(rows, model_name):
    """Отчёт pipeline_report.md."""
    facts = aggregate_faithfulness(rows)
    relevant = [r for r in rows if r["expected"] != "irrelevant"]
    empty = sum(r["checked"] + r["unknown"] == 0 for r in relevant)
    labelled = [r for r in rows if r.get("expected_tickers") is not None]
    mismatches = [r for r in labelled if set(r["tickers"]) != set(r["expected_tickers"])]
    lines = [
        "# Отчёт по всему пайплайну",
        "",
        f"Вопросов: {len(rows)}, модель: {model_name}.",
        "",
        "| Метрика | Значение |",
        "|---|---|",
        f"| Точность маршрута (тип запроса) | {percent(mean([r['route_ok'] for r in rows]))} |",
        f"| Цитаты дословно из базы | {percent(mean([r['fidelity'] for r in rows]))} |",
        f"| Faithfulness итогового ответа | {percent(facts['faithfulness'])} |",
        f"| Подтверждено / проверено утверждений | {facts['supported']} / {facts['checked']} |",
        f"| Без оценки проверяющего | {facts['unknown']} |",
        f"| По теме, без проверяемых утверждений | {empty} из {len(relevant)} |",
        f"| Покрытие — вопросы по теме хотя бы с одним подтверждённым фактом | {coverage(rows)} |",
        f"| Токенов в сообщениях графа на запрос | {statistics.mean(r['tokens'] for r in rows):.0f} |",
        f"| Время на запрос, с | {statistics.mean(r['seconds'] for r in rows):.1f} |",
        f"| Медиана времени на запрос, с | {statistics.median(r['seconds'] for r in rows):.1f} |",
    ]
    if labelled:
        lines.append(f"| Точное совпадение набора тикеров | {len(labelled) - len(mismatches)} из {len(labelled)} |")
    if any(r.get("sample") for r in rows):
        lines += ["", "## Результаты по выборкам", "",
                  "| Выборка | Вопросов | Покрытие по теме | Подтверждено / проверено | Faithfulness |",
                  "|---|---|---|---|---|"]
        for sample in dict.fromkeys(r.get("sample") for r in rows):
            group = [r for r in rows if r.get("sample") == sample]
            counts = aggregate_faithfulness(group)
            lines.append(f"| {sample or 'Без группы'} | {len(group)} | {coverage(group)} "
                         f"| {counts['supported']} / {counts['checked']} | {percent(counts['faithfulness'])} |")
    lines += [
        "",
        "| Вопрос | Ожидался тип | Получен | Цитаты | Faithfulness | Токены | Время, с |",
        "|---|---|---|---|---|---|---|",
    ]
    for r in rows:
        lines.append(
            f"| {r['question']} | {r['expected']} | {r['task_type']} | {percent(r['fidelity'])} "
            f"| {percent(r['faithfulness'])} | {r['tokens']} | {r['seconds']:.1f} |"
        )
    if mismatches:
        lines += ["", "## Расхождения по тикерам", ""]
        for r in mismatches:
            expected = ", ".join(r["expected_tickers"]) or "—"
            actual = ", ".join(r["tickers"]) or "—"
            lines.append(f"- {r['question']} — ожидались {expected}, получены {actual}")
    if relevant:
        lines += ["", "## По фактическому маршруту для вопросов по теме", "",
                  "| Маршрут | Ответов | Без утверждений | Подтверждено / проверено | Faithfulness |",
                  "|---|---|---|---|---|"]
        for route in sorted({r["task_type"] for r in relevant}):
            group = [r for r in relevant if r["task_type"] == route]
            counts = aggregate_faithfulness(group)
            blank = sum(not r["details"] for r in group)
            lines.append(f"| {route} | {len(group)} | {blank} | {counts['supported']} / {counts['checked']} "
                         f"| {percent(counts['faithfulness'])} |")
    for status, title in ((False, "Неподтверждённые утверждения"), (None, "Без оценки проверяющего")):
        issues = [(r, d) for r in rows for d in r["details"] if d["supported"] is status]
        if not issues:
            continue
        lines += ["", f"## {title}", ""]
        for r, detail in issues:
            lines += [f"- {r['question']} — {detail['text']}", f"  - {detail['reason']}"]
            if not detail["refs"]:
                lines.append(f"  - Без ссылки. Доступно источников по вопросу — {len(r['sources'])}.")
            for ref in dict.fromkeys(detail["refs"]):
                source = r["sources"][ref - 1] if 1 <= ref <= len(r["sources"]) else "нет такой ссылки"
                lines.append(f"  - [{ref}] {source}")
    if empty:
        lines += ["", "## Ответы без проверяемых утверждений", ""]
        for r in relevant:
            if not r["details"]:
                answer = " ".join(r["answer"].split()) or "пустой ответ"
                lines.append(f"- {r['question']} (источников — {len(r['sources'])}) — {answer}")
    return "\n".join(lines) + "\n"
