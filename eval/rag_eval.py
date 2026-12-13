"""RAG Retrieval Precision. Кусок считается релевантным, если в нём есть ВСЕ фразы хотя бы одной
группы из relevant_if_contains (так разметка не зависит от того, как нарезан текст)."""
import json
import statistics
from pathlib import Path

from src.rag import Bm25Index, build_index

ROOT = Path(__file__).resolve().parent


def is_relevant(chunk_text, groups):
    t = chunk_text.lower()
    return any(all(p.lower() in t for p in g) for g in groups)


def evaluate(index: Bm25Index, cases: list[dict], k=5) -> dict:
    rows = []
    for c in cases:
        hits = [ch for _, ch in index.search(c["question"], k)]
        flags = [is_relevant(h.text, c["relevant_if_contains"]) for h in hits]
        first = next((i for i, f in enumerate(flags, 1) if f), None)
        rows.append({
            "question": c["question"], "retrieved": len(hits),
            "precision": sum(flags) / len(flags) if flags else 0.0,   # доля релевантных среди найденных
            "hit": any(flags),                                         # нашли хоть один нужный кусок
            "rr": 1 / first if first else 0.0,
        })
    return {"rows": rows, "k": k,
            "precision_at_k": statistics.mean(r["precision"] for r in rows),
            "hit_rate": statistics.mean(r["hit"] for r in rows),
            "mrr": statistics.mean(r["rr"] for r in rows)}


def to_markdown(res):
    lines = [f"# RAG Retrieval Precision (k={res['k']})", "",
             f"- Precision@k: **{res['precision_at_k']:.0%}**", f"- Hit rate: {res['hit_rate']:.0%}",
             f"- MRR: {res['mrr']:.2f}", "", "| Вопрос | Найдено | Precision | Hit |", "|---|---|---|---|"]
    lines += [f"| {r['question']} | {r['retrieved']} | {r['precision']:.0%} | {'да' if r['hit'] else 'нет'} |" for r in res["rows"]]
    return "\n".join(lines) + "\n"


def main(corpus=ROOT / "rag_corpus", cases_file=ROOT / "rag_cases.json"):
    res = evaluate(build_index(corpus), json.loads(Path(cases_file).read_text(encoding="UTF-8")))
    report = to_markdown(res)
    (ROOT / "rag_report.md").write_text(report, encoding="UTF-8")
    print(report)
