import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from eval import pipeline
from eval.faithfulness import aggregate_faithfulness, evaluate_completeness, evaluate_faithfulness, split_claims
from eval.metrics import run_case, summarize, to_markdown
from eval.pipeline import citation_fidelity, load_database
from eval.tracking import TrackedModel

CITATIONS = ["Дивиденды 10%", "Долг вырос вдвое"]
FINAL = """Вердикт: Привлекательный
Балл: +0.50 (от -1 до +1), уверенность: средняя

Дивиденды высокие. Долг растёт.

Аргументы за:
- Дивиденды 10% [1] (сила 4/5, доказательность: strong)

Источники:
[1] Дивиденды 10%

Это автоматический анализ, а не инвестиционная рекомендация."""


class Answers:
    def __init__(self, answer):
        self.answer = answer
        self.calls = []

    def invoke(self, messages):
        self.calls.append(messages)
        if messages and messages[0].content.startswith("Проверь каждое утверждение"):
            items = json.loads(messages[-1].content)
            return SimpleNamespace(content=json.dumps({"checks": [{"id": e["id"], "supported": True} for e in items]}))
        return SimpleNamespace(content=self.answer, usage_metadata={"total_tokens": 100})


def test_split_claims_skips_service_lines():
    assert split_claims(FINAL) == ["Дивиденды высокие.", "Долг растёт.", "Дивиденды 10%"]


def test_invented_number_is_caught_without_llm():
    result = evaluate_faithfulness("Итог.\n- Дивиденды 50% [1] (сила 5/5, доказательность: strong)", CITATIONS)
    assert result["unsupported"] == ["Дивиденды 50%"]
    assert result["score"] == 0
    assert result["unknown"] == 1


def test_llm_judge_rejects_claims():
    result = evaluate_faithfulness(FINAL, CITATIONS, Answers('{"supported": false, "reason": "нет"}'))
    assert result["score"] == 0


def test_unreadable_judge_answer_is_not_counted():
    result = evaluate_faithfulness(FINAL, CITATIONS, Answers("не знаю"))
    assert result["score"] is None
    assert result["unknown"] == 3


def test_tracked_model_counts_usage():
    model = TrackedModel(Answers("ok"))
    model.invoke([])
    model.invoke([])
    assert (model.calls, model.tokens) == (2, 200)


def test_cases_file_is_valid():
    path = Path(__file__).resolve().parent.parent / "eval" / "cases.json"
    cases = json.loads(path.read_text(encoding="UTF-8"))
    assert len(cases) >= 24
    assert len({c["name"] for c in cases}) == len(cases)
    for case in cases:
        refs = case["required_sources"]
        assert len(refs) == len(set(refs))
        assert all(1 <= i <= len(case["citations"]) for i in refs)
        assert all(f"[{i}]" in case["bull"] + case["bear"] for i in refs)
    assert all({"name", "expected", "citations", "bull", "bear"} <= set(c) for c in cases)


def test_report_is_built_from_case_run():
    answer = json.dumps({
        "arguments": [
            {"side": "bull", "text": "Дивиденды 10%", "strength": 5, "evidence": "strong", "source": 1},
            {"side": "bull", "text": "Сильная выплата", "strength": 4, "evidence": "strong", "source": 1},
        ],
        "summary": "Перевес быка.",
    }, ensure_ascii=False)
    case = {"name": "Кейс", "expected": "Привлекательный", "citations": CITATIONS, "bull": "б", "bear": "м"}
    rows = [run_case(Answers(answer), Answers('{"supported": true}'), case, runs=3)]
    summary = summarize(rows)
    assert rows[0]["reproducibility"] == 1
    assert summary["accuracy"] == 1
    report = to_markdown(rows, summary, {"model": "fake", "tokens_per_call": 100, "seconds_per_call": 1}, 3)
    assert "Воспроизводимость вердикта | 100%" in report


def test_citation_fidelity_catches_invented_quote():
    database = "Выручка Лукойла составила 25 млрд рублей. Однако акции упали на 3%;"
    assert citation_fidelity(["Выручка Лукойла составила 25 млрд рублей."], database) == 1
    assert citation_fidelity(["Выручка Лукойла 30 млрд"], database) == 0
    assert citation_fidelity([], database) is None


def test_database_excludes_prompt_example(tmp_path, monkeypatch):
    prompt = tmp_path / "prompt.txt"
    monkeypatch.setattr(pipeline, "DATA_PROMPT", prompt)
    prompt.write_text("Инструкция\nБаза данных:\nВТБ\nПример:\nПроанализируй", encoding="utf-8")
    database = load_database()
    assert database == "ВТБ"
    prompt.write_text("Извлеки данные из PDF", encoding="utf-8")
    assert load_database() is None
    assert citation_fidelity(["Выручка 25 млн"], load_database()) is None


def test_rejected_arguments_and_service_lines_are_not_claims():
    final = (
        "Итог: Перевес на стороне медведя.\n"
        "Не хватает данных: нет отчётности.\n"
        "- Дивиденды 25% (сила 4/5, доказательность: none; не засчитан: числа не совпадают с цитатой)\n"
        "- Долг вырос вдвое [2] (сила 4/5, доказательность: strong)"
    )
    assert split_claims(final) == ["Долг вырос вдвое"]


def test_numbering_is_not_paraphrase():
    assert citation_fidelity(['1. "Альфа-банк - 12 % годовых;"'], "Альфа-банк - 12 % годовых, частная компания") == 1


def test_comparison_service_lines_are_not_claims():
    final = (
        "Сравнение: SBER, VTBR\nИтог: По балансу аргументов лучше выглядит SBER.\n\n"
        "SBER — Привлекательный\nБалл SBER: +1.00 (от -1 до +1), уверенность: высокая\n\n"
        "Аргументы за:\n- Дивиденды 10% [1] (сила 4/5, доказательность: strong)\n\n"
        "Общие аргументы (в баллы компаний не входят):\nАргументы против:\n"
        "- Долг вырос вдвое [2] (сила 3/5, доказательность: strong)\n\nИсточники:\n[1] Дивиденды 10%"
    )
    assert split_claims(final) == ["Дивиденды 10%", "Долг вырос вдвое"]


def test_argument_marked_as_unsupported_is_not_a_claim():
    final = "Аргументы за:\n- Рентабельность 60% (сила 2/5, доказательность: none)\n- Дивиденды 10% [1] (сила 4/5, доказательность: strong)"
    assert split_claims(final) == ["Дивиденды 10%"]


@pytest.mark.parametrize("text", [
    "Дивиденды 10% [2].",
    "Дивиденды 10% [0].",
    "Дивиденды 10% [1][3].",
    "Дивиденды −10% [1].",
    "Дивиденды 10 млн [1].",
])
def test_bad_evidence_is_rejected_before_llm(text):
    judge = Answers('{"supported": true}')
    result = evaluate_faithfulness(text, CITATIONS, judge)
    assert result["score"] == 0
    assert result["checked"] == 1
    assert judge.calls == []


def test_each_sentence_is_checked_against_its_own_reference():
    judge = Answers('{"supported": true}')
    final = "1. Дивиденды составили 10% [1]. Долг вырос вдвое. [2]"
    result = evaluate_faithfulness(final, CITATIONS, judge)
    assert result["supported"] == result["checked"] == 2
    first, second = [messages[-1].content for messages in judge.calls]
    assert CITATIONS[0] in first and CITATIONS[1] not in first
    assert CITATIONS[1] in second and CITATIONS[0] not in second


def test_no_judge_or_no_claims_cannot_produce_a_perfect_score():
    result = evaluate_faithfulness("Дивиденды 10% [1].", CITATIONS)
    assert result["unknown"] == 1 and result["score"] is None
    empty = evaluate_faithfulness("Вердикт: Нейтральный\nИсточники:\n[1] текст", CITATIONS)
    assert empty["checked"] == empty["unknown"] == 0 and empty["score"] is None
    assert evaluate_faithfulness("Долг вырос.", [], Answers('{"supported": true}'))["score"] == 0


def test_company_heading_is_kept_for_the_judge():
    judge = Answers('{"supported": true}')
    final = "SBER — Нейтральный\n- Цена 30 [1]\nVTBR — Нейтральный\n- Цена 30 [1]"
    result = evaluate_faithfulness(final, ["Данные биржи SBER: current_price: 30"], judge)
    assert result["score"] == 0.5
    assert len(judge.calls) == 1
    assert "SBER" in judge.calls[0][-1].content.split("Цитаты")[0]


def test_single_ticker_report_fact_is_independent_of_comparison_coverage(monkeypatch):
    monkeypatch.setattr("agents.synthesizer.report_tickers", lambda _: ["LKOH"])
    fact = "Чистые денежные средства, полученные от операционной деятельности — 1 414 523 млн рублей"
    source = f"ПАО «ЛУКОЙЛ», 2025 г. {fact}. Отчёт, reports/lukoil/2025/LKOH_2025.pdf, с. 9."
    final = f"LKOH — Нейтральный\n- {fact} [1]"
    task = "Сравни Лукойл и Газпром"
    judge = Answers('{"supported":false}')
    assert evaluate_faithfulness(final, [source], judge, task)["score"] == 1
    assert evaluate_faithfulness(final.replace("LKOH", "GAZP"), [source], judge, task)["score"] == 0
    assert evaluate_faithfulness(final.replace("523", "522"), [source], judge, task)["score"] == 0
    assert not judge.calls
    comparison = final.replace(" [1]", ", что выше, чем у Газпрома [1]")
    assert evaluate_faithfulness(comparison, [source], judge, task)["score"] == 0
    assert len(judge.calls) == 1
    assert task not in judge.calls[0][-1].content and "LKOH" in judge.calls[0][-1].content


def test_faithfulness_weights_claims_and_reports_unknown_separately():
    yes = Answers('{"supported": true}')
    checks = [
        evaluate_faithfulness("Дивиденды 10% [1]. Долг растёт [2].", CITATIONS, yes),
        evaluate_faithfulness("Дивиденды 7% [1]. Долг растёт [2].", CITATIONS, Answers("ошибка")),
    ]
    total = aggregate_faithfulness(checks)
    assert total["faithfulness"] == pytest.approx(2 / 3)
    assert total["checked"] == 3 and total["unknown"] == 1


def test_faithfulness_includes_later_runs():
    case = {"name": "Долг", "expected": "Нейтральный", "citations": CITATIONS, "bull": "б", "bear": "м"}
    argument = {"side": "bear", "text": "Долг вырос", "strength": 3, "evidence": "strong", "source": 2}
    synthesis = Answers(json.dumps({"arguments": [argument]}))
    responses = iter(['{"supported": true}', '{"supported": false}', "ошибка"])
    judge = SimpleNamespace(invoke=lambda _: SimpleNamespace(content=next(responses)))
    row = run_case(synthesis, judge, case, runs=3)
    assert row["faithfulness"] == 0.5 and row["unknown"] == 1
    assert row["unsupported"] == ["Долг вырос"]
    assert summarize([row])["checked"] == 2


def test_pipeline_uses_raw_text_for_fidelity_and_full_sources_for_judge():
    source = {"text": "Дивиденды 10%", "source": "отчёт", "page": 12}
    graph = SimpleNamespace(invoke=lambda _: {
        "final": "Дивиденды 10% [1].", "data": [source], "messages": [], "task_type": "information",
    })
    judge = Answers('{"supported": true}')
    row = pipeline.run_question(graph, {"question": "Выплаты?", "task_type": "information"}, judge, CITATIONS[0])
    assert row["fidelity"] == 1 and row["faithfulness"] == 1
    assert "отчёт, 12" in judge.calls[0][-1].content
    assert "1 / 1" in pipeline.to_markdown([row], "fake")


def test_grouped_references_select_only_the_listed_sources():
    judge = Answers('{"supported": true}')
    result = evaluate_faithfulness("Выплаты выросли, долг тоже. [1, 2]", [*CITATIONS, "посторонний текст"], judge)
    assert result["score"] == 1
    message = judge.calls[0][-1].content
    assert all(c in message for c in CITATIONS) and "посторонний текст" not in message


def test_pipeline_reports_missing_tickers_and_empty_answers():
    graph = SimpleNamespace(invoke=lambda _: {
        "final": "", "task_type": "choice", "tickers": ["SBER", "VTBR"], "messages": [],
    })
    case = {"question": "Сравни банки", "expected_type": "choice", "expected_tickers": ["vtbr", "SBER"]}
    ok = pipeline.run_question(graph, case, None, None)
    assert ok["route_ok"]
    missing = pipeline.run_question(graph, {**case, "expected_tickers": ["SBER", "T"]}, None, None)
    other = pipeline.run_question(graph, {"question": "Погода?", "expected_type": "irrelevant"}, None, None)
    report = pipeline.to_markdown([ok, missing, other], "fake")
    assert "Точное совпадение набора тикеров | 1 из 2" in report
    assert "ожидались SBER, T, получены SBER, VTBR" in report
    assert "без проверяемых утверждений | 2 из 2" in report


def test_complete_facts_require_more_than_a_valid_reference():
    judge = Answers('{"supported": true}')
    detail = evaluate_faithfulness("Дивиденды выплачены [1]. Долг вырос вдвое [2].", CITATIONS, judge)
    coverage = evaluate_completeness(detail["details"], CITATIONS, [1, 2], judge)
    assert detail["score"] == 1
    assert coverage == {"covered": [2], "missed": [1], "unknown": []}


def test_repeated_claim_does_not_replace_missing_facts():
    case = {"name": "Проверка", "expected": "Нейтральный", "citations": CITATIONS,
            "required_sources": [1, 2], "bull": "б", "bear": "м"}
    argument = {"side": "bull", "text": "Дивиденды 10%", "strength": 2, "evidence": "strong", "source": 1}
    model = Answers(json.dumps({"arguments": [argument, argument]}))
    row = run_case(model, Answers('{"supported": true}'), case, 3)
    assert row["faithfulness"] == 1 and row["completeness"] == 0.5
    assert (row["covered"], row["required"]) == (3, 6)
    assert row["missed"] == {"Долг вырос вдвое": 3}
    summary = summarize([row])
    report = to_markdown([row], summary, {"model": "fake", "tokens_per_call": 10, "seconds_per_call": 1}, 3)
    assert "50% (3/6)" in report and "[1] Дивиденды 10%" in report


def test_completeness_checks_paraphrases_in_reverse():
    details = [{"text": "Долг в два раза больше", "refs": [2], "supported": True}]
    judge = Answers('{"supported": true}')
    assert evaluate_completeness(details, CITATIONS, [2], judge)["covered"] == [2]
    question = judge.calls[0][-1].content
    assert "Утверждение: Долг вырос вдвое" in question and "1: Долг в два раза больше" in question
    assert evaluate_completeness(details, CITATIONS, [2], Answers("ошибка"))["unknown"] == [2]
    assert evaluate_completeness(details, CITATIONS, [2], Answers('{"supported": false}'))["missed"] == [2]


def test_empty_answer_has_zero_completeness_only_if_facts_are_required():
    case = {"name": "Пусто", "expected": "Нейтральный", "citations": CITATIONS,
            "required_sources": [1, 2], "bull": "", "bear": ""}
    empty = run_case(None, None, case, 1)
    assert empty["faithfulness"] is None and empty["completeness"] == 0
    no_facts = run_case(None, None, {**case, "required_sources": []}, 1)
    assert no_facts["completeness"] is None
    assert summarize([empty, no_facts])["required"] == 2


@pytest.mark.parametrize("refs", [[0], [3], [1, 1], ["1"], [True]])
def test_bad_required_sources_fail_before_model_call(refs):
    with pytest.raises(ValueError, match="required_sources"):
        run_case(None, None, {"name": "Тест", "citations": CITATIONS, "required_sources": refs}, 1)


def test_failed_fact_check_cannot_inflate_completeness():
    details = [{"text": CITATIONS[0], "refs": [1], "supported": False},
               {"text": CITATIONS[1], "refs": [2], "supported": None}]
    result = evaluate_completeness(details, CITATIONS, [1, 2], Answers('{"supported": true}'))
    assert result == {"covered": [], "missed": [1], "unknown": [2]}


def test_inline_disclaimer_is_not_a_claim():
    assert split_claims("Цена 12 [1]. Не хватает данных: период не указан.") == ["Цена 12."]


def test_market_date_period_and_word_minus():
    source = ("Данные биржи VTBR: date: 2026-12-19; SMA_50: 56.47; SMA_200: 59.99; "
              "historical_volatility_30d_pct: 29.18; max_drawdown_52w_pct: -47.43")
    final = ("На 19 декабря 2026 года средняя за 50 дней (SMA_50) равна 56.47, за 200 дней (SMA_200) — 59.99 [1]. "
             "Волатильность за 30 дней — 29.18%, отклонение от максимума за 52 недели — минус 47.43% [1].")
    judge = Answers('{"supported": true}')
    assert evaluate_faithfulness(final, [source], judge)["supported"] == 2
    assert evaluate_faithfulness(final.replace("19 декабря", "18 декабря"), [source], judge)["score"] == 0.5
    assert evaluate_faithfulness(final.replace("минус ", ""), [source], judge)["score"] == 0.5


def test_report_cases_point_to_actual_pdf_values():
    import pymupdf
    import re

    root = Path(__file__).resolve().parents[1]
    cases = json.loads((root / "eval/cases.json").read_text(encoding="utf-8"))
    assert all(c["task"].strip() for c in cases)
    real = [c for c in cases if c.get("source")]
    assert len(real) >= 6
    for case in real:
        path, page = case["source"].rsplit(", с. ", 1)
        with pymupdf.open(root / path) as document:
            text = " ".join(document[int(page) - 1].get_text().lower().split())
        for fact in case["citations"]:
            scale = "миллиард" if "млрд" in fact else "миллион"
            assert scale in text
            for value in re.findall(r"\d+(?: \d{3})*(?:,\d+)?", fact):
                assert value in text, (path, value)


def test_pipeline_cases_have_verifiable_sources():
    import pymupdf
    import re

    root = Path(__file__).resolve().parents[1]
    cases = json.loads((root / "eval/pipeline_cases.json").read_text(encoding="utf-8"))
    assert len({c["question"].strip().casefold() for c in cases}) == len(cases) == 50
    assert sum(c["task_type"] != "irrelevant" for c in cases) == 45
    assert sum(c["sample"] == "Исходные" for c in cases) == 15
    for case in cases:
        if case["sample"] != "Отчёты":
            continue
        assert {r["ticker"] for r in case["reference"]} == set(case["expected_tickers"])
        for ref in case["reference"]:
            path, page = ref["source"].rsplit(", с. ", 1)
            metadata = json.loads((root / path).parents[1].joinpath("company.json").read_text(encoding="utf-8"))
            assert ref["ticker"] in metadata["tickers"]
            with pymupdf.open(root / path) as document:
                text = " ".join(document[int(page) - 1].get_text().lower().split())
            value, scale, _ = ref["value"].rsplit(" ", 2)
            assert {"млн": "миллион", "млрд": "миллиард"}[scale] in text
            pattern = re.escape(ref["label"].lower()) + r" (?:\d{1,2} )?" + re.escape(value) + r"(?![\d,])"
            assert re.search(pattern, text), ref


def test_coverage_counts_questions_not_claims_and_excludes_irrelevant():
    rows = [{"expected": "information", "supported": 3},
            {"expected": "choice", "supported": 0},
            {"expected": "irrelevant", "supported": 1}]
    assert pipeline.coverage(rows) == "1 из 2 (50.00%)"
    assert pipeline.coverage(rows[-1:]) == "нет данных"


def test_deepeval_uses_same_answers_and_excludes_missing_scores():
    case = {"name": "Доходность", "task": "Сколько?", "expected": "Нейтральный", "citations": CITATIONS,
            "required_sources": [1], "bull": "б", "bear": "м", "source": "годовой отчёт"}
    arg = {"side": "bull", "text": "Дивиденды 10%", "strength": 4, "evidence": "strong", "source": 1}
    model = Answers(json.dumps({"arguments": [arg]}))
    scores = iter([(1, 0), (0, 0.5), (None, 1)])

    def measure(task, answer, sources):
        assert task == case["task"] and sources == CITATIONS
        assert "Дивиденды 10% [1]" in answer
        return next(scores)

    row = run_case(model, Answers('{"supported": true}'), case, 3, measure)
    assert len(model.calls) == 3
    report = to_markdown([row], summarize([row]), {"model": "fake", "tokens_per_call": 1, "seconds_per_call": 1}, 3)
    assert "| Отчётность | 50.0% (2/3) | 50.0% (3/3) |" in report


def test_real_deepeval_metrics_with_offline_client(tmp_path, monkeypatch):
    from eval.run_eval import build_deepeval

    monkeypatch.chdir(tmp_path)

    class Client:
        model = "offline"

        def with_structured_output(self, schema, method):
            assert method == "json_schema"
            def invoke(prompt):
                assert "СЛУЖЕБНЫЙ_БЛОК" not in str(prompt)
                labels = [{"verdict": "yes"}]
                if "answer_relevancy" in schema.__module__:
                    labels.append({"verdict": "no"})
                payload = {"Truths": {"truths": ["Дивиденды 10%"]}, "Claims": {"claims": ["Дивиденды 10%"]},
                           "Statements": {"statements": ["Дивиденды 10%", "Долг вырос"]}, "Verdicts": {"verdicts": labels}}
                return schema.model_validate(payload[schema.__name__])
            return SimpleNamespace(invoke=invoke)

    measure = build_deepeval(Client())
    answer = "Дивиденды 10%. Долг вырос.\nИсточники:\n[1] СЛУЖЕБНЫЙ_БЛОК"
    assert measure("Какие дивиденды?", answer, CITATIONS) == (1, 0.5)
    assert measure("Вопрос", "", CITATIONS) == (None, None)


def test_network_failure_is_not_a_wrong_route():
    graph = SimpleNamespace(invoke=lambda _: {"task_type": "netError"})
    with pytest.raises(ConnectionError):
        pipeline.run_question(graph, {"question": "Вопрос", "task_type": "choice"}, None, None)


def test_missing_data_notice_does_not_hide_neighbouring_facts():
    assert split_claims("Не хватает данных.") == []
    assert split_claims("Не хватает данных. Цена 51 [1]. Не хватает данных.") == ["Цена 51."]
    assert split_claims("Не хватает данных: нет периода. Прибыль выросла [1].") == ["Прибыль выросла."]
    assert split_claims("Компании не хватает данных о долге [1].") == ["Компании не хватает данных о долге."]
    assert split_claims("Не хватает данных о долге за 2025 год. Дивиденды 10% [1].") == ["Дивиденды 10%."]
    assert split_claims("Не хватает данных о долге, но прибыль выросла.")
    assert split_claims("Не хватает данных: цена упала на 15%.")
    assert split_claims("Не хватает данных о долге [1].")


def test_missing_market_context_is_an_abstention_and_reduces_coverage():
    judge = Answers('{"supported": true}')
    rows = []
    for answer in ("Не хватает данных о ситуации на нефтяном рынке.", "Дивиденды 10% [1].", "Дивиденды 99% [1]."):
        graph = SimpleNamespace(invoke=lambda _: {
            "task_type": "information", "final": answer, "data": CITATIONS, "messages": [],
        })
        case = {"question": "Что происходит на рынке?", "task_type": "information", "sample": "Исходные"}
        rows.append(pipeline.run_question(graph, case, judge, None))
    assert rows[0]["faithfulness"] is None and not rows[0]["details"]
    assert len(judge.calls) == 1
    report = pipeline.to_markdown(rows, "fake")
    assert "хотя бы с одним подтверждённым фактом | 1 из 3" in report
    assert "| Исходные | 3 | 1 из 3 (33.33%) | 1 / 2 | 50.00% |" in report
    assert "без проверяемых утверждений | 1 из 3" in report
    assert "| information | 3 | 1 | 1 / 2 | 50.00% |" in report


def test_comparison_notice_is_not_a_fact_but_mixed_statements_still_count():
    notice = ("Однако для точного сравнения необходима дополнительная информация "
              "о рыночной стоимости акций и других финансовых показателях")
    judge = Answers('{"supported": true}')
    result = evaluate_faithfulness(notice + ".", CITATIONS, judge)
    assert result["score"] is None and not result["checked"] and not judge.calls
    assert split_claims(notice + ". Долг вырос [1].") == ["Долг вырос."]
    for suffix in (" [1].", ", но долг вырос.", " и долг вырос.", " на 10%."):
        assert split_claims(notice + suffix)


def test_faithfulness_does_not_repair_the_raw_answer_or_trust_unrelated_quotes():
    judge = Answers('{"supported": true}')
    sources = ["Данные биржи VTBR: current_price: 52; RSI_14: 24.74", "Прибыль 152 048 млн рублей"]
    for claim in ("Прибыль 152,048 млн рублей [2].", "ВТБ обладает диверсифицированным бизнесом [1].",
                  "У ВТБ крупные активы [1].", "Прибыль ВТБ 52 [1]."):
        result = evaluate_faithfulness(claim, sources, judge)
        assert result["score"] == 0 and result["checked"] == 1
    assert not judge.calls
    for claim in ("Цена акции ВТБ 52 [1].", "Прибыль 152 048 млн рублей [2].",
                  "Цена 52 и прибыль 152 048 млн рублей [1, 2]."):
        assert evaluate_faithfulness(claim, sources, judge)["score"] == 1
    assert len(judge.calls) == 3


def test_sma_periods_are_not_prices_and_values_cannot_be_swapped():
    source = "Данные биржи VTBR: current_price: 51.95; SMA_50: 56.35; SMA_200: 59.8"
    text = "Цена ниже 50-дневной (SMA_50 = 56.35) и 200-дневной скользящих средних (SMA_200 = 59.8) [1]."
    judge = Answers('{"supported": true}')
    assert evaluate_faithfulness(text, [source], judge)["score"] == 1
    for wrong in (text.replace("56.35", "59.8"), text.replace("50-дневной", "60-дневной"),
                  text.replace("SMA_200", "SMA_100"), text.replace("ниже", "выше"), "Цена 50 [1]."):
        assert evaluate_faithfulness(wrong, [source], judge)["score"] == 0
    assert len(judge.calls) == 1


def test_decline_from_peak_is_not_an_annual_return_or_a_positive_gain():
    source = "Данные биржи VTBR: max_drawdown_52w_pct: -47.38"
    judge = Answers('{"supported": true}')
    for text in ("Цена на 47,38% ниже максимума за 52 недели", "Отклонение от годового максимума −47.38%"):
        assert evaluate_faithfulness(text + " [1].", [source], judge)["score"] == 1
    for text in ("Цена выросла на 47.38%", "Цена на 47,3% ниже максимума за 52 недели",
                 "Максимальное снижение стоимости за последний год составило 47.38%",
                 "Акции упали на 47,38% за последний год", "Изменение за год +47,38%",
                 "Изменение за 52 недели — минус 47.38%"):
        assert evaluate_faithfulness(text + " [1].", [source], judge)["score"] == 0
    assert len(judge.calls) == 2


def test_faithfulness_below_target_is_not_rounded_to_ninety():
    case = {"name": "Кейс", "expected": "Нейтральный", "citations": [], "bull": "", "bear": ""}
    row = run_case(None, None, case, 1)
    row.update(supported=310, checked=345, faithfulness=310 / 345)
    report = to_markdown([row], summarize([row]), {"model": "fake", "tokens_per_call": 1, "seconds_per_call": 1}, 1)
    assert "Faithfulness по ссылкам | 89.86%" in report
    assert pipeline.percent(310 / 345) == "89.86%"


def test_decline_relative_to_peak_still_needs_semantic_verification():
    source = "Данные биржи LKOH: max_drawdown_52w_pct: -15.42"
    claim = "Акции Лукойла упали на 15.42% относительно максимума за 52 недели [1]."
    judge = Answers('{"supported": true}')
    assert evaluate_faithfulness(claim, [source], judge)["score"] == 1
    assert evaluate_faithfulness(claim, [source], Answers('{"supported": false}'))["score"] == 0
    for bad in ("выросли на ", "упали на +", "оказались выше на "):
        assert evaluate_faithfulness(claim.replace("упали на ", bad), [source], judge)["score"] == 0
    assert len(judge.calls) == 1


def test_pipeline_reports_failure_reasons_references_and_route_coverage():
    graph = SimpleNamespace(invoke=lambda _: {
        "final": "Дивиденды 15% [1]. Долг снизился [2]. Долг вырос [3].",
        "data": CITATIONS, "task_type": "information", "messages": [],
    })
    judge = Answers('{"supported": false, "reason": "направление перепутано"}')
    case = {"question": "Что изменилось?", "task_type": "choice"}
    row = pipeline.run_question(graph, case, judge, None)
    assert not row["route_ok"] and row["checked"] == 3 and not row["supported"]
    assert len(judge.calls) == 1
    report = pipeline.to_markdown([row], "fake")
    assert "Проверка кода — числа не совпадают" in report and "[1] Дивиденды 10%" in report
    assert "Модель — направление перепутано" in report and "[2] Долг вырос вдвое" in report
    assert "[3] нет такой ссылки" in report
    assert "| information | 1 | 0 | 0 / 3 | 0.00% |" in report
