import re
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from agents.synthesizer import (
    DISCLAIMER, cited_sources, evidence_error, exact_report_fact, extract_json, format_citations, missing_notice, statements,
)

prompt = Path(__file__).with_name("faithfulness_prompt.txt").read_text(encoding="UTF-8")

SKIP = ("Вердикт:", "Балл:", "Итог:", "Аргументы за:", "Аргументы против:",
        "Внимание:", "Сравнение:", "Балл ", DISCLAIMER, "В базе не нашлось данных по этому вопросу.")
HEADER_RE = re.compile(r"^([A-Z0-9]+) — (?:Привлекательный|Нейтральный|Непривлекательный|Недостаточно данных)$")
ARGUMENT_RE = re.compile(r"\s*\(сила \d+/5, доказательность: (strong|weak|none)(?:; [^)]*)?\)$")


def iter_claims(final):
    ticker = None
    for line in final.splitlines():
        line = line.strip()
        if line == "Источники:":
            break
        if line.startswith("Общие аргументы"):
            ticker = None
            continue
        if header := HEADER_RE.fullmatch(line):
            ticker = header[1]
            continue
        if not line or line.startswith(SKIP):
            continue
        meta = ARGUMENT_RE.search(line)
        if meta:
            if meta[1] == "none" or "не засчитан" in meta[0]:
                continue
            line = line[:meta.start()]
        # В отчёте судьи одна ссылка в конце относится ко всему аргументу.
        parts = list(statements(line))
        shared_refs = parts[-1][1] if parts and (meta or line.startswith("- ")) else []
        for claim, refs in parts:
            if claim.startswith(SKIP) or missing_notice(claim, refs or shared_refs):
                continue
            yield claim, refs or shared_refs, ticker


def split_claims(final):
    return [text for text, _, _ in iter_claims(final)]


def ask_judge(model, claim, citations, task=""):
    if model is None:
        return None, "проверяющий не задан"
    context = f"Вопрос пользователя: {task}\n" if task else ""
    response = model.invoke([
        SystemMessage(content=prompt),
        HumanMessage(content=f"{context}Утверждение: {claim}\n\n{format_citations(citations)}"),
    ])
    result = extract_json(response.content)
    if isinstance(result, dict) and isinstance(result.get("supported"), bool):
        reason = " ".join(str(result.get("reason") or "").split())
        return result["supported"], "Модель — " + (reason or "без пояснения")
    return None, "ответ проверяющего не разобран"


def evaluate_faithfulness(final, citations, model=None, task=""):
    """Проверяем факты по указанным источникам. Без ссылки доступен весь контекст."""
    supported = unknown = 0
    unsupported = []
    details = []
    for claim, refs, ticker in iter_claims(final):
        sources = cited_sources(citations, refs)
        contextual = f"{ticker} — {claim}" if ticker else claim
        if not sources:
            ok, reason = False, "нет источника по ссылке" if refs else "нет источников"
        elif error := evidence_error(claim, "\n".join(sources), ticker):
            ok, reason = False, "Проверка кода — " + error
        elif len(refs) == 1 and exact_report_fact(claim, sources[0], ticker):
            ok, reason = True, "Тикер и строка отчёта совпадают дословно"
        else:
            ok, reason = ask_judge(model, contextual, sources, "" if ticker else task)
        details.append({"text": contextual, "refs": refs, "supported": ok, "reason": reason})
        if ok is None:
            unknown += 1
        elif ok:
            supported += 1
        else:
            unsupported.append(claim)

    checked = supported + len(unsupported)
    return {
        "score": round(supported / checked, 3) if checked else None,
        "supported": supported,
        "checked": checked,
        "unsupported": unsupported,
        "unknown": unknown,
        "details": details,
    }


def evaluate_completeness(details, citations, required_sources, model):
    """По одному обязательному факту на цитату. Проверяем обратное следование."""
    covered, missed, unknown = [], [], []
    for ref in required_sources:
        fact = citations[ref - 1]
        linked = [d for d in details if ref in d["refs"]]
        claims = [d["text"] for d in linked if d["supported"]]
        if not claims:
            ok = None if any(d["supported"] is None for d in linked) else False
        elif evidence_error(fact, "\n".join(claims)):
            ok = False
        elif any(fact.casefold().strip(" .") == c.casefold().strip(" .") for c in claims):
            ok = True
        else:
            ok, _ = ask_judge(model, fact, claims)
        if ok is None:
            unknown.append(ref)
        elif ok:
            covered.append(ref)
        else:
            missed.append(ref)
    return {"covered": covered, "missed": missed, "unknown": unknown}


def aggregate_faithfulness(results):
    """Каждое проверенное утверждение имеет один голос независимо от длины ответа."""
    supported = sum(r["supported"] for r in results)
    checked = sum(r["checked"] for r in results)
    unknown = sum(r["unknown"] for r in results)
    return {
        "faithfulness": supported / checked if checked else None,
        "supported": supported,
        "checked": checked,
        "unknown": unknown,
        "unsupported": [text for r in results for text in r["unsupported"]],
    }
