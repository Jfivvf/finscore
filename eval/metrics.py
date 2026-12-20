import statistics
from collections import Counter

from agents.synthesizer import format_final, judge
from eval.faithfulness import aggregate_faithfulness, evaluate_completeness, evaluate_faithfulness


def run_case(model, judge_model, case: dict, runs: int, measure=None) -> dict:
    """Прогоняет кейс N раз и считает метрики."""
    if runs < 1:
        raise ValueError("Нужен хотя бы один прогон")
    citations = case["citations"]
    required = case.get("required_sources", [])
    if (not isinstance(required, list)
            or any(type(i) is not int or not 1 <= i <= len(citations) for i in required)
            or len(required) != len(set(required))):
        raise ValueError(f"Некорректная разметка required_sources в кейсе {case['name']}")
    results = [judge(model, case["bull"], case["bear"], citations, task=case.get("task", "")) for _ in range(runs)]

    verdicts = Counter(r["verdict"] for r in results)
    top_verdict, top_count = verdicts.most_common(1)[0]
    scores = [r["score"] for r in results]
    answers = [format_final(result, citations) for result in results]
    checks = [evaluate_faithfulness(answer, citations, judge_model, case.get("task", "")) for answer in answers]
    deep = []
    if measure:
        for answer, check, result in zip(answers, checks, results):
            if result["failed"]:
                deep.append((None, None))
                continue
            faith, relevance = measure(case["task"], answer, citations)
            deep.append((faith if check["details"] else None, relevance))
    coverage = [evaluate_completeness(c["details"], citations, required, judge_model) for c in checks]
    covered = sum(len(c["covered"]) for c in coverage)
    total = runs * len(required)

    return {
        "name": case["name"],
        "task": case.get("task", ""),
        "source": case.get("source"),
        "deep": deep,
        "expected": case["expected"],
        "verdict": top_verdict,
        "correct": top_verdict == case["expected"],
        "reproducibility": top_count / runs,
        "score_std": statistics.pstdev(scores),
        **aggregate_faithfulness(checks),
        "covered": covered,
        "required": total,
        "completeness": covered / total if total else None,
        "coverage_unknown": sum(len(c["unknown"]) for c in coverage),
        "missed": Counter(citations[i - 1] for c in coverage for i in c["missed"]),
        "sample": checks[0]["details"],
        "citations": citations,
        "empty": sum(r["checked"] + r["unknown"] == 0 for r in checks),
        "json_first_try": sum(r["attempts"] == 1 for r in results) / runs,
        "failed": sum(r["failed"] for r in results) / runs,
    }


def summarize(rows: list[dict]) -> dict:
    covered = sum(r["covered"] for r in rows)
    total = sum(r["required"] for r in rows)
    return {
        "deep": [scores for r in rows for scores in r["deep"]],
        "accuracy": statistics.mean(r["correct"] for r in rows),
        "reproducibility": statistics.mean(r["reproducibility"] for r in rows),
        "score_std": statistics.mean(r["score_std"] for r in rows),
        **aggregate_faithfulness(rows),
        "covered": covered,
        "required": total,
        "completeness": covered / total if total else None,
        "coverage_unknown": sum(r["coverage_unknown"] for r in rows),
        "empty": sum(r["empty"] for r in rows),
        "json_first_try": statistics.mean(r["json_first_try"] for r in rows),
        "failed": statistics.mean(r["failed"] for r in rows),
    }


def format_completeness(row):
    if not row["required"]:
        return "—"
    return f"{row['completeness']:.0%} ({row['covered']}/{row['required']})"


def mean_score(scores):
    valid = [s for s in scores if s is not None]
    if not valid:
        return f"нет данных (0/{len(scores)})"
    return f"{statistics.mean(valid):.1%} ({len(valid)}/{len(scores)})"


def to_markdown(rows: list[dict], summary: dict, usage: dict, runs: int) -> str:
    """Отчёт report.md."""
    faithfulness = "нет данных" if summary["faithfulness"] is None else f"{summary['faithfulness']:.2%}"
    lines = [
        "# Отчёт по качеству судьи",
        "",
        f"Кейсов: {len(rows)}, прогонов на кейс: {runs}, модель: {usage['model']}.",
        "",
        "| Метрика | Значение | Цель |",
        "|---|---|---|",
        f"| Совпадение с ручной разметкой | {summary['accuracy']:.0%} | ≥ 80% |",
        f"| Воспроизводимость вердикта | {summary['reproducibility']:.0%} | ≥ 80% |",
        f"| Разброс балла (std) | {summary['score_std']:.3f} | ≤ 0.1 |",
        f"| Faithfulness по ссылкам | {faithfulness} | ≥ 90% |",
        f"| Completeness (полнота) | {format_completeness(summary)} | — |",
        f"| Обязательных фактов без оценки | {summary['coverage_unknown']} | — |",
        f"| Подтверждено / проверено утверждений | {summary['supported']} / {summary['checked']} | — |",
        f"| Без оценки проверяющего | {summary['unknown']} | — |",
        f"| Ответов без проверяемых утверждений | {summary['empty']} из {len(rows) * runs} | — |",
        f"| Разбор с первой попытки | {summary['json_first_try']:.0%} | ≥ 90% |",
        f"| Не разобрано даже после повтора | {summary['failed']:.0%} | 0% |",
        f"| Токенов на вызов судьи | {usage['tokens_per_call']:.0f} | — |",
        f"| Время вызова судьи, с | {usage['seconds_per_call']:.1f} | — |",
    ]
    if "calls_per_answer" in usage:
        calls = usage["calls_per_answer"]
        lines += [
            f"| Вызовов модели на ответ с учётом проверки | {calls:.2f} | — |",
            f"| Токенов на ответ с учётом проверки | {usage['tokens_per_call'] * calls:.0f} | — |",
            f"| Время модели на ответ с учётом проверки, с | {usage['seconds_per_call'] * calls:.1f} | — |",
        ]
    lines += [
        "",
        "## Результаты по выборкам", "",
        "| Данные | Кейсы | Верные вердикты | Faithfulness по ссылкам | Полнота | Без утверждений |",
        "|---|---|---|---|---|---|",
    ]
    groups = []
    for label, real in (("Отчётность", True), ("Синтетика", False)):
        subset = [r for r in rows if bool(r["source"]) == real]
        if not subset:
            continue
        group = summarize(subset)
        groups.append({"name": label, "deep": group["deep"]})
        facts = "—" if not group["checked"] else f"{group['faithfulness']:.2%} ({group['supported']}/{group['checked']})"
        lines.append(f"| {label} | {len(subset)} | {sum(r['correct'] for r in subset)}/{len(subset)} "
                     f"| {facts} | {format_completeness(group)} | {group['empty']}/{len(subset) * runs} |")
    lines += ["", "## Результаты по кейсам", "",
              "| Кейс | Ожидалось | Вердикт | Воспроизв. | Std | Faithfulness | Полнота |",
              "|---|---|---|---|---|---|---|"]
    for r in rows:
        value = "—" if r["faithfulness"] is None else f"{r['faithfulness']:.2%} ({r['supported']}/{r['checked']})"
        lines.append(
            f"| {r['name']} | {r['expected']} | {r['verdict']} | {r['reproducibility']:.0%} "
            f"| {r['score_std']:.3f} | {value} | {format_completeness(r)} |"
        )
    if summary["deep"]:
        lines += ["", "## DeepEval", "",
                  "Средняя оценка по ответам. В скобках указано число оценённых ответов из всех прогонов.", "",
                  "| Кейс | Faithfulness | Answer Relevancy |", "|---|---|---|"]
        for row in [*groups, *rows]:
            faith, relevance = zip(*row["deep"])
            lines.append(f"| {row['name']} | {mean_score(faith)} | {mean_score(relevance)} |")
    unsupported = Counter((r["name"], claim) for r in rows for claim in r["unsupported"])
    if unsupported:
        lines += ["", "## Неподтверждённые утверждения", ""]
        lines += [f"- {name} — {claim} (×{count})" for (name, claim), count in unsupported.items()]
    if any(r["missed"] for r in rows):
        lines += ["", "## Пропущенные обязательные факты", ""]
        for r in rows:
            lines += [f"- {r['name']} — {fact} (×{n})" for fact, n in r["missed"].items()]
    lines += ["", "## Для ручной сверки", "", "Первый прогон каждого кейса. Метрики выше учитывают все прогоны."]
    labels = {True: "подтверждено", False: "отклонено", None: "без оценки"}
    for r in rows:
        lines += ["", f"### {r['name']}", ""]
        if r["task"]:
            lines += [r["task"], ""]
        if r["source"]:
            lines += [r["source"], ""]
        if not r["sample"]:
            lines.append("Нет проверяемых утверждений.")
        for d in r["sample"]:
            lines.append(f"- {d['text']} ({labels[d['supported']]})")
            for ref in d["refs"]:
                source = r["citations"][ref - 1] if 1 <= ref <= len(r["citations"]) else "нет источника"
                lines.append(f"  - [{ref}] {source}")
    return "\n".join(lines) + "\n"
