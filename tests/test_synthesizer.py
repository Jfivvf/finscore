import json
import re
from types import SimpleNamespace

from agents.synthesizer import (
    Argument,
    VERDICT_NEGATIVE,
    VERDICT_NEUTRAL,
    VERDICT_POSITIVE,
    compute_score,
    extract_numbers,
    get_citations,
    get_sources,
    judge,
    restore_grouping,
    synthesizer_node,
    verify_arguments,
)

CITATIONS = ["Дивиденды 10%", "Долг вырос вдвое"]


class FakeModel:

    def __init__(self, *answers):
        self.answers = list(answers)
        self.calls = []
        self.checks = []

    def invoke(self, messages):
        if messages[0].content.startswith("Проверь каждое утверждение"):
            batch = json.loads(messages[-1].content)
            self.checks.append(batch)
            checks = [{"id": item["id"], "supported": True} for item in batch]
            return SimpleNamespace(content=json.dumps({"checks": checks}))
        self.calls.append(messages)
        return SimpleNamespace(content=self.answers.pop(0))


def make_state(task_type="choice", **extra):
    state = {
        "task": "Оцени Лукойл",
        "task_type": task_type,
        "data": CITATIONS,
        "bull_argument": "Высокие дивиденды [1]",
        "bear_argument": "Растущий долг [2]",
        "final": "",
    }
    state.update(extra)
    return state


def judgement(*arguments):
    return json.dumps({"arguments": list(arguments), "missing": "Нет данных о прибыли"}, ensure_ascii=False)


def arg(side, strength, evidence, source=1, text=None):
    return {"side": side, "text": text or f"{side} аргумент", "strength": strength, "evidence": evidence, "source": source}


def args(*raw):
    return [Argument.model_validate(a) for a in raw]


def run_final(*answers, **state):
    return synthesizer_node(make_state(**state), model=FakeModel(*answers))["final"]


def test_score_bull_wins():
    assert compute_score(args(arg("bull", 5, "strong"), arg("bear", 1, "strong"))) > 0.2


def test_score_balanced_is_zero():
    assert compute_score(args(arg("bull", 3, "strong"), arg("bear", 3, "strong"))) == 0


def test_unsupported_arguments_do_not_move_score():
    assert compute_score(args(arg("bull", 5, "none"), arg("bear", 2, "strong"))) == -1


def test_numbers_are_normalized():
    assert extract_numbers("1 200,50 и 3.0 и 7") == {"1200.5", "3", "7"}


def test_citations_from_broken_data():
    assert get_citations({"data": "Wrong format"}) == []
    assert get_citations({"data": {"citations": ["a"]}}) == []
    assert get_citations({}) == []


def test_list_numbers_and_refs_are_not_facts():
    assert extract_numbers("2. Выручка 20 млрд [3]") == {"20"}
    assert extract_numbers("1) рост\n2) падение") == set()


def test_numbered_argument_from_thirdtry_keeps_evidence():
    citations = ["Выручка Лукойла составила 25 млрд рублей", "Газпром получил за второй квартал года 20 млрд рублей"]
    arguments = args(arg("bull", 4, "strong", 2, "2. Газпром получил 20 млрд рублей"))
    verify_arguments(arguments, citations)
    assert arguments[0].evidence == "strong"


def test_citations_from_dicts_keep_source():
    data = [{"text": "Долг 5", "source": "МСФО 2025", "page": 12}]
    assert get_citations({"data": data}) == ["Долг 5 (МСФО 2025, 12)"]


def test_positive_verdict():
    final = run_final(judgement(arg("bull", 5, "strong"), arg("bull", 4, "strong", 2), arg("bear", 1, "weak", 2)))
    assert f"Вердикт: {VERDICT_POSITIVE}" in final
    assert "уверенность: высокая" in final
    assert "не инвестиционная рекомендация" in final


def test_negative_verdict():
    final = run_final(judgement(arg("bull", 1, "weak"), arg("bear", 5, "strong", 2), arg("bear", 4, "strong")))
    assert f"Вердикт: {VERDICT_NEGATIVE}" in final


def test_single_supported_argument_is_not_enough():
    final = run_final(judgement(arg("bull", 5, "strong")))
    assert f"Вердикт: {VERDICT_NEUTRAL}" in final
    assert "уверенность: низкая" in final
    assert "bull аргумент [1]" in final and "Аргументы за:" not in final


def test_partial_facts_do_not_score_or_decide_a_comparison():
    sources = [
        "Группа Сбербанка, 2025 г. Итого активов — 68 814,5 млрд рублей. Отчёт, reports/sberbank/2025/Word_Rus_YE2025.pdf, с. 5.",
        "Данные биржи VTBR: ticker: VTBR; max_drawdown_52w_pct: -47.36",
    ]
    answer = judgement(
        ticker_arg("bull", 5, 1, "Итого активов 68,8145 триллиона рублей свидетельствует о стабильном спросе", "SBER"),
        ticker_arg("bear", 5, 2, "Максимальное снижение цены за 52 недели составило 47,36%", "VTBR"),
    )
    final = run_final(answer, data=sources, tickers=["SBER", "VTBR"], task="Сравни Сбер и ВТБ")
    body = final.partition("Источники:")[0]
    assert "Итого активов — 68 814,5 млрд рублей [1]" in body
    assert "VTBR на 47,36% ниже максимума за 52 недели [2]" in body
    assert "стабильном спросе" not in body and "Максимальное снижение" not in body
    assert "Явного лидера нет" in body and body.count("уверенность: низкая") == 2
    assert body.count("+0.00") == 2


def test_report_conversion_is_exact_and_keeps_source_scope():
    source = "ПАО «ЛУКОЙЛ», 2025 г. Итого капитал — 3 626 453 млн рублей. Отчёт, reports/lukoil/2025/LKOH_2025.pdf, с. 6."
    for amount in ("3,626453 трлн рублей", "3626.453 миллиарда рублей", "3 626 453 миллионов рублей"):
        assert restore_grouping(amount, [source]) == "3 626 453 млн рублей"
    for amount in ("3,626 трлн рублей", "−3,626453 трлн рублей", "3,626453 трлн долларов", "3 626 453 млрд рублей"):
        assert restore_grouping(amount, [source]) == amount
    for text in ("Итого капитал 3,626 трлн рублей", "Итого капитал ВТБ 3,626453 трлн рублей",
                 "Итого капитал в 2024 году 3,626453 трлн рублей", "Прибыль 3,626453 трлн рублей"):
        answer = judgement(arg("bull", 5, "strong", 1, text + " свидетельствует о стабильном спросе"))
        final = run_final(answer, data=[source], tickers=["LKOH"])
        assert "[1]" not in final.partition("Источники:")[0]


def test_information_retains_only_the_matching_report_row():
    source = "ПАО «ЛУКОЙЛ», 2025 г. Итого капитал — 3 626 453 млн рублей. Отчёт, reports/lukoil/2025/LKOH_2025.pdf, с. 6."
    text = "В 2025 г. Итого капитал 3,626453 трлн рублей свидетельствует о стабильном спросе [1]."
    final = run_final(text, task_type="information", data=[source], task="Каков капитал Лукойла?")
    assert "Итого капитал — 3 626 453 млн рублей [1]" in final and "спросе" not in final


def test_missing_deposit_rate_does_not_claim_a_rate_was_given():
    final = run_final("Не хватает данных: указан процент по депозиту в Сбере.", task_type="information",
                      data=["Прибыль Сбера за год"], task="Какой процент по депозиту в Сбере?")
    assert final == "Не хватает данных для ответа."


def test_invented_number_is_not_counted():
    verdict = judge(FakeModel(judgement(
        arg("bull", 5, "strong", 1, "Дивиденды 50%"),
        arg("bear", 3, "strong", 1, "Дивиденды 10%"),
        arg("bear", 3, "strong", 2, "Долг вырос"),
    )), "б", "м", CITATIONS)
    assert verdict["score"] == -1
    assert verdict["verdict"] == VERDICT_NEGATIVE
    assert verdict["arguments"][0]["evidence"] == "none"
    assert verdict["arguments"][0]["note"]


def test_reference_to_missing_citation_is_not_counted():
    verdict = judge(FakeModel(judgement(
        arg("bull", 5, "strong", 99), arg("bear", 3, "strong"), arg("bear", 2, "weak", 2),
    )), "б", "м", CITATIONS)
    assert verdict["arguments"][0]["evidence"] == "none"
    assert verdict["score"] == -1
    assert verdict["verdict"] == VERDICT_NEGATIVE


def test_retry_after_bad_json_tells_model_what_is_wrong():
    model = FakeModel("я не JSON", judgement(arg("bull", 5, "strong"), arg("bear", 5, "strong", 2)))
    verdict = judge(model, "б", "м", CITATIONS)
    assert len(model.calls) == 2
    assert len(model.calls[1]) > len(model.calls[0])
    assert verdict["attempts"] == 2


def test_invalid_arguments_are_dropped_and_counted():
    verdict = judge(FakeModel(judgement(
        arg("bull", 5, "strong"), arg("bear", 4, "strong", 2), arg("bull", 99, "strong"), {"side": "???"},
    )), "б", "м", CITATIONS)
    assert len(verdict["arguments"]) == 2
    assert verdict["dropped"] == 2


def test_fallback_when_model_never_returns_json():
    final = run_final("мусор", "снова мусор")
    assert f"Вердикт: {VERDICT_NEUTRAL}" in final
    assert "уверенность: низкая" in final


def test_json_without_last_brace_is_parsed():
    answer = judgement(arg("bull", 4, "strong"), arg("bull", 3, "strong")).rstrip("}")
    assert judge(FakeModel(answer), "б", "м", CITATIONS)["attempts"] == 1


def test_summary_follows_code_not_model():
    fake = arg("bull", 5, "strong", None, "Дивиденды 25%")
    bears = [arg("bear", 4, "strong", 2, "Долг вырос вдвое"), arg("bear", 3, "strong", 1, "Дивиденды 10%")]
    answer = json.dumps({"arguments": [fake, *bears], "missing": "Бык выигрывает"}, ensure_ascii=False)
    result = judge(FakeModel(answer), "б", "м", CITATIONS)
    assert result["verdict"] == VERDICT_NEGATIVE
    assert result["summary"] == "Перевес на стороне медведя. Не засчитано аргументов: 1."


def test_uncited_argument_is_not_counted():
    bulls = [arg("bull", 4, "strong", 1, "Дивиденды 10%"), arg("bull", 4, "strong", 2, "Долг вырос вдвое")]
    bears = [arg("bear", 3, "weak", None, "Высокий риск"), arg("bear", 3, "strong", None, "Инфляция съест 10%")]
    result = judge(FakeModel(judgement(*bulls, *bears)), "б", "м", CITATIONS)
    assert result["score"] == 1.0
    assert result["arguments"][2]["note"] == "нет ссылки на цитату"
    assert result["arguments"][3]["evidence"] == "none"


def test_uncited_argument_is_not_matched_by_number_alone():
    arguments = args(arg("bear", 4, "weak", None, "Инфляция съест 10%"))
    verify_arguments(arguments, CITATIONS)
    assert arguments[0].source is None
    assert arguments[0].evidence == "none"


def test_tokens_of_judge_reach_state():
    answer = judgement(arg("bull", 4, "strong"))
    result = synthesizer_node(make_state(), model=FakeModel(answer))
    assert len(result["messages"]) == 2
    assert json.loads(result["messages"][1].content)["checks"] == [{"id": 1, "supported": True}]


def test_no_model_call_without_citations():
    model = FakeModel()
    verdict = judge(model, "б", "м", [])
    assert verdict["verdict"] == VERDICT_NEUTRAL
    assert model.calls == []


def test_no_model_call_without_arguments():
    model = FakeModel()
    final = synthesizer_node(make_state(bull_argument="", bear_argument=""), model=model)["final"]
    assert f"Вердикт: {VERDICT_NEUTRAL}" in final
    assert model.calls == []


def test_information_mode():
    model = FakeModel("Дивиденды составляют 10% [1].")
    final = synthesizer_node(make_state(task_type="information"), model=model)["final"]
    assert final == "Дивиденды составляют 10% [1]."
    assert "Оцени Лукойл" in model.calls[0][1].content


def test_information_mode_flags_invented_number():
    final = run_final("Дивиденды составляют 77% [1].", task_type="information")
    assert "77" not in final and "числа не совпадают" in final


def test_information_mode_without_citations():
    model = FakeModel()
    final = synthesizer_node(make_state(task_type="information", data="Wrong format"), model=model)["final"]
    assert "не нашлось" in final
    assert model.calls == []


QUANT = {"ticker": "LKOH", "metrics": {"RSI_21": 71.5, "SMA_50": 6900.0, "empty": None}, "flags": ["перекуплен"]}


def test_quant_any_keys_become_one_source():
    sources = get_sources({"data": CITATIONS, "quant_data": QUANT})
    assert sources[:2] == CITATIONS
    assert sources[2] == "Данные биржи: ticker: LKOH; RSI_21: 71.5; SMA_50: 6900.0; flags: перекуплен"


def test_quant_error_or_empty_is_ignored():
    assert get_sources({"data": CITATIONS, "quant_data": {"error": "нет тикера"}}) == CITATIONS
    assert get_sources({"data": CITATIONS, "quant_data": {}}) == CITATIONS
    assert get_sources({"data": CITATIONS}) == CITATIONS


def test_argument_from_quant_is_counted():
    answer = judgement(
        arg("bull", 4, "strong", source=1, text="Дивиденды 10%"),
        arg("bear", 4, "strong", source=3, text="RSI 71,5 — акция перекуплена"),
    )
    final = run_final(answer, quant_data=QUANT)
    assert "не засчитан" not in final
    assert "[3] Данные биржи:" in final


def test_information_mode_with_only_quant():
    model = FakeModel("RSI 71.5 [1].")
    final = synthesizer_node(make_state(task_type="information", data=[], quant_data=QUANT), model=model)["final"]
    assert final == "RSI 71.5 [1]."
    assert "Данные биржи" in model.calls[0][1].content


def test_wrong_number_from_quant_is_not_counted():
    verdict = judge(FakeModel(judgement(
        arg("bull", 4, "strong", 1, "Дивиденды 10%"),
        arg("bear", 4, "strong", 3, "RSI 90 — акция перекуплена"),
    )), "б", "м", get_sources({"data": CITATIONS, "quant_data": QUANT}))
    assert verdict["arguments"][1]["evidence"] == "none"
    assert verdict["arguments"][1]["note"] == "числа не совпадают с цитатой"


def test_unique_number_does_not_override_an_explicit_reference():
    sources = get_sources({"data": CITATIONS, "quant_data": QUANT})
    arguments = args(arg("bear", 4, "strong", 2, "RSI 71,5 — акция перекуплена"))
    verify_arguments(arguments, sources)
    assert arguments[0].source == 2
    assert arguments[0].evidence == "none"


def test_source_is_not_guessed_when_numbers_are_ambiguous():
    arguments = args(arg("bull", 4, "strong", 2, "Рост 10%"))
    verify_arguments(arguments, ["Дивиденды 10%", "Долг вырос вдвое", "Маржа 10%"])
    assert arguments[0].source == 2
    assert arguments[0].note == "числа не совпадают с цитатой"


TWO = {
    "SBER": {"ticker": "SBER", "current_price": 300.5, "technical_indicators": {"RSI_14": 45.2}},
    "VTBR": {"ticker": "VTBR", "current_price": 80.1, "technical_indicators": {"RSI_14": 72.3}},
}


def ticker_arg(side, strength, source, text, ticker):
    return {**arg(side, strength, "strong", source, text), "ticker": ticker}


def test_quant_for_several_tickers_is_split():
    sources = get_sources({"data": CITATIONS, "quant_data": TWO})
    assert sources[2].startswith("Данные биржи SBER:") and "300.5" in sources[2]
    assert sources[3].startswith("Данные биржи VTBR:") and "300.5" not in sources[3]


def test_comparison_gives_score_per_ticker():
    answer = judgement(
        ticker_arg("bull", 4, 3, "RSI 45,2 — запас для роста", "SBER"),
        ticker_arg("bull", 4, 1, "Дивиденды 10%", "SBER"),
        ticker_arg("bear", 4, 4, "RSI 72,3 — перекуплена", "VTBR"),
        ticker_arg("bear", 3, 2, "Долг вырос вдвое", "VTBR"),
    )
    model = FakeModel(answer)
    final = synthesizer_node(make_state(quant_data=TWO, tickers=["SBER", "VTBR"]), model=model)["final"]
    assert "Сравниваются компании: SBER, VTBR" in model.calls[0][1].content
    assert "Балл SBER: +1.00" in final
    assert "Балл VTBR: -1.00" in final
    assert "лучше выглядит SBER" in final
    assert "\nБалл:" not in final


def test_comparison_without_clear_leader():
    answer = judgement(
        ticker_arg("bull", 4, 1, "Дивиденды 10%", "SBER"),
        ticker_arg("bull", 4, 3, "RSI 45,2", "SBER"),
        ticker_arg("bull", 4, 4, "RSI 72,3", "VTBR"),
        ticker_arg("bull", 4, 2, "Долг вырос вдвое", "VTBR"),
    )
    final = run_final(answer, quant_data=TWO, tickers=["SBER", "VTBR"])
    assert "Явного лидера нет" in final


def test_common_argument_does_not_change_company_score():
    answer = judgement(
        ticker_arg("bull", 4, 1, "Дивиденды 10%", "SBER"),
        ticker_arg("bull", 4, 3, "RSI 45,2", "SBER"),
        ticker_arg("bear", 5, 2, "Долг вырос вдвое", None),
    )
    final = run_final(answer, quant_data=TWO, tickers=["sber", "VTBR"])
    assert "Балл SBER: +1.00" in final
    assert "Общие аргументы" in final
    assert "Явного лидера нет" in final
    assert "Мало подтверждённых аргументов по VTBR" in final


def test_single_ticker_keeps_old_format():
    answer = judgement(arg("bull", 4, "strong", 1, "Дивиденды 10%"), arg("bear", 2, "strong", 2, "Долг вырос вдвое"))
    final = run_final(answer, tickers=["LKOH"])
    assert final.startswith("Вердикт: ")
    assert "\nБалл: " in final


def test_errors_from_individual_tickers_are_not_evidence():
    errors = {"SBER": {"error": "Сбой 500"}}
    assert get_sources({"quant_data": errors}) == []
    sources = get_sources({"quant_data": {**errors, "VTBR": TWO["VTBR"]}})
    assert len(sources) == 1 and "VTBR" in sources[0] and "500" not in sources[0]


def test_company_cannot_borrow_another_tickers_numbers():
    wrong = ticker_arg("bull", 5, 2, "Цена 80,1", "SBER")
    arguments = args(wrong)
    verify_arguments(arguments, get_sources({"quant_data": TWO}))
    assert arguments[0].evidence == "none"
    assert "компании" in arguments[0].note


def test_unrated_company_cannot_beat_a_negative_score():
    answer = judgement(
        ticker_arg("bear", 4, 1, "Дивиденды 10%", "SBER"),
        ticker_arg("bear", 5, 2, "Долг вырос вдвое", "SBER"),
    )
    result = judge(FakeModel(answer), "б", "м", CITATIONS, ["SBER", "VTBR"])
    assert result["companies"]["SBER"]["score"] == -1
    assert result["leader"] is None


def test_sign_scale_and_format_of_report_values():
    citations = ["Убыток −1 200,50 млн рублей. Отчёт, reports/test/2025/test.pdf, с. 17."]
    arguments = args(*(arg("bear", 3, "strong", 1, text) for text in [
        "Убыток -1200.5 млн", "Прибыль +1200.5 млн", "Убыток -1200.5 млрд", "Убыток 17",
    ]))
    verify_arguments(arguments, citations)
    assert [a.evidence for a in arguments] == ["strong", "none", "none", "none"]


def test_indicator_period_is_not_a_value_and_pct_fields_support_percent():
    sources = ["Данные биржи: ticker: SBER; RSI_14: 45.2; max_drawdown_52w_pct: -12"]
    arguments = args(arg("bear", 3, "strong", 1, "RSI равен 14"),
                     arg("bear", 4, "strong", 1, "Изменение −12%"))
    verify_arguments(arguments, sources)
    assert [a.evidence for a in arguments] == ["none", "strong"]


def test_information_warns_about_wrong_reference_even_if_number_exists_elsewhere():
    final = run_final("Дивиденды 10% [2].", task_type="information")
    assert "Внимание:" in final


def test_volatility_period_and_percentage_are_distinct():
    quant = {"ticker": "LKOH", "historical_volatility_30d_pct": 34.54}
    text = "Волатильность акций Лукойла за последние 30 дней составила 34,54%. [1]"
    assert run_final(text, task_type="information", data=[], quant_data=quant) == text
    wrong = run_final("Волатильность 30% [1].", task_type="information", data=[], quant_data=quant)
    assert "Внимание:" in wrong


def test_market_period_in_words_must_match_the_indicator():
    quote = "Данные биржи: ticker: VTBR; RSI_14: 52.3; SMA_50: 56.35; historical_volatility_30d_pct: 34.54"
    for text, period in [
        ("RSI за 14 периодов равен 52,3", "14"),
        ("50-дневная скользящая средняя равна 56,35", "50"),
        ("SMA_50 за 50 торговых дней равна 56,35", "50 торговых"),
        ("Волатильность за 30 торговых дней составила 34,54%", "30"),
    ]:
        final = run_final(text + " [1].", task_type="information", data=[quote])
        assert text in final
        wrong = run_final(text.replace(period, "21") + " [1].", task_type="information", data=[quote])
        assert "Внимание:" in wrong


def test_company_metadata_bounds_pdf_evidence(monkeypatch):
    monkeypatch.setattr("agents.synthesizer.report_tickers", lambda company: ["SBER", "SBERP"])
    source = "Сбер, 2025 г. Активы — 100 млн руб. Отчёт, reports/sberbank/2025/test.pdf, с. 17."
    arguments = args(*(ticker_arg("bull", 4, 1, "Активы 100 млн", t) for t in ("SBERP", "VTBR")))
    verify_arguments(arguments, [source])
    assert [a.evidence for a in arguments] == ["strong", "none"]


def test_inline_references_cannot_override_the_source_field():
    arguments = args(arg("bull", 4, "strong", 1, "Дивиденды 10% [1]"),
                     arg("bull", 4, "strong", 1, "Дивиденды 10% [2]"))
    verify_arguments(arguments, CITATIONS)
    assert arguments[0].text == "Дивиденды 10%" and arguments[0].evidence == "strong"
    assert arguments[1].evidence == "none"


def test_single_company_rejects_a_foreign_ticker():
    arguments = args(ticker_arg("bull", 3, 1, "Дивиденды 10%", "VTBR"))
    verify_arguments(arguments, CITATIONS, ["SBER"])
    assert arguments[0].evidence == "none"


def test_comparison_recovers_missing_tickers_from_sources(monkeypatch):
    monkeypatch.setattr("agents.synthesizer.report_tickers", lambda _: ["SBER", "SBERP"])
    sources = get_sources({"quant_data": TWO}) + [
        "Активы 100 млн, reports/sberbank/2025/test.pdf, с. 5.", "Общий риск",
    ]
    arguments = args(
        arg("bull", 4, "strong", 1, "RSI 45,2"),
        arg("bear", 4, "strong", 2, "Цена 80,1"),
        arg("bull", 3, "strong", 3, "Активы 100 млн"),
        arg("bear", 3, "strong", 4, "Общий риск"),
        arg("bear", 4, "strong", 1, "RSI VTBR 45,2"),
    )
    verify_arguments(arguments, sources, ["SBER", "VTBR"])
    assert [a.ticker for a in arguments] == ["SBER", "VTBR", "SBER", None, None]
    assert arguments[-1].evidence == "none"
    ambiguous = args(arg("bull", 3, "strong", 3, "Активы 100 млн"))
    verify_arguments(ambiguous, sources, ["SBER", "SBERP"])
    assert ambiguous[0].ticker is None


def test_one_argument_does_not_give_extreme_score():
    answer = judgement(ticker_arg("bear", 4, 2, "Долг вырос вдвое", "GAZP"))
    result = judge(FakeModel(answer), "б", "м", CITATIONS, ["LKOH", "GAZP"])
    assert result["companies"]["GAZP"]["score"] == 0
    assert result["companies"]["GAZP"]["verdict"] == VERDICT_NEUTRAL
    assert result["leader"] is None


def test_missing_ticker_cannot_move_a_fact_to_a_different_bank(monkeypatch):
    monkeypatch.setattr("agents.synthesizer.company_aliases", lambda: [(re.compile("ВТБ"), {"VTBR"})])
    arguments = args(arg("bear", 4, "strong", 1, "RSI ВТБ 45,2"))
    verify_arguments(arguments, get_sources({"quant_data": TWO}), ["SBER", "VTBR"])
    assert arguments[0].ticker is None
    assert arguments[0].evidence == "none"


def test_general_plans_do_not_give_positive_verdict():
    answer = judgement(arg("bull", 2, "strong", 1, "Есть планы развития"),
                       arg("bull", 2, "strong", 2, "Планируется обновление стратегии"))
    result = judge(FakeModel(answer), "б", "м", ["Есть планы развития", "Планируется обновление стратегии"])
    assert result["score"] == 0
    assert result["verdict"] == VERDICT_NEUTRAL
    assert result["confidence"] == "низкая"


def test_indirect_evidence_alone_cannot_win_comparison():
    answer = judgement(
        {**arg("bull", 5, "weak"), "ticker": "SBER"},
        {**arg("bull", 4, "weak", 2), "ticker": "SBER"},
        ticker_arg("bear", 4, 1, "Дивиденды 10%", "VTBR"),
        ticker_arg("bear", 3, 2, "Долг вырос вдвое", "VTBR"),
    )
    result = judge(FakeModel(answer), "б", "м", CITATIONS, ["SBER", "VTBR"])
    assert result["companies"]["SBER"]["score"] == 0
    assert result["leader"] is None


def test_repeated_facts_and_unsupported_consequences_do_not_move_score():
    model = FakeModel(judgement(
        arg("bull", 4, "strong", 1, "Дивиденд на акцию составил 5 рублей"),
        arg("bull", 5, "strong", 1, "Выплатили 5 рублей на акцию"),
        arg("bear", 4, "weak", 1, "Выплаты привели к дефициту ликвидности"),
    ))
    result = judge(model, "б", "м", ["Дивиденд на акцию составил 5 рублей."])
    assert result["supported"] == 1
    assert result["verdict"] == VERDICT_NEUTRAL
    assert [a["note"] for a in result["arguments"]][1:] == [
        "повтор аргумента", "цитата не подтверждает причинную связь"]


def test_company_named_in_question_rejects_foreign_source():
    answer = judgement(arg("bull", 4, "strong", 1, "У «Сфера-Х» есть 15 млн рублей"),
                       arg("bull", 4, "strong", 2, "Долг «Сфера-Х» составляет 2 млн рублей"))
    result = judge(FakeModel(answer), "б", "м", ["У «Сфера-Х» есть 15 млн рублей", "Долг «Тайги-Х» 2 млн рублей"],
                   task="Оцени компанию «Сфера-Х» по подтверждённым фактам.")
    assert result["verdict"] == VERDICT_NEUTRAL
    assert result["arguments"][1]["evidence"] == "none"


def test_plans_without_results_are_capped_even_if_model_gives_five():
    answer = judgement(arg("bull", 5, "strong", 1, "Есть планы развития"),
                       arg("bull", 4, "strong", 2, "Обновление стратегии"))
    result = judge(FakeModel(answer), "б", "м", ["Заявлено о планах развития", "Банк планирует обновить стратегию"])
    assert result["score"] == 0
    assert [a["strength"] for a in result["arguments"]] == [2, 2]


def test_distinct_indicators_from_one_exchange_record_survive():
    items = args(arg("bear", 3, "strong", 1, "RSI 50"), arg("bear", 3, "strong", 1, "Цена 50"))
    verify_arguments(items, ["Данные биржи: RSI_14: 50; current_price: 50"])
    assert all(a.evidence == "strong" for a in items)


def test_currency_and_percentage_points_must_match():
    items = args(arg("bull", 5, "strong", 1, "Оплата 70 млн долларов"),
                 arg("bull", 5, "strong", 2, "Рост 4 п.п."),
                 arg("bull", 5, "strong", 3, "Рост 4%"),
                 arg("bull", 5, "strong", 3, "Рост 4 п.п."),
                 arg("bull", 5, "strong", 1, "Оплата 70 млн ₽"))
    verify_arguments(items, ["Оплата 70 млн рублей", "Рост 4%", "Рост на 4 процентных пункта"])
    assert [a.evidence for a in items] == ["none", "none", "none", "strong", "strong"]


def test_final_shows_strongest_first_and_omits_rejected_claims():
    final = run_final(judgement(
        arg("bull", 2, "weak", 1, "Дивиденды 10%"),
        arg("bull", 4, "strong", 2, "Выручка выросла"),
        arg("bull", 5, "strong", 2, "Продажи выросли на 77%"),
    ), data=["Дивиденды 10%", "Выручка выросла"])
    assert final.index("Выручка выросла [2]") < final.index("Дивиденды 10% [1]")
    assert "77%" not in final and "strong" not in final
    assert "Не засчитано аргументов: 1" in final


def test_information_corrects_drawdown_using_the_cited_ticker():
    sources = ["Данные биржи VTBR: max_drawdown_52w_pct: -47.38",
               "Данные биржи LKOH: date: 2026-12-20; max_drawdown_52w_pct: -15.49"]
    text = ("Акции Лукойла упали на 15,49% за последний год по состоянию на 20 декабря 2026 года [2]. "
            "Не хватает данных.")
    final = run_final(text, task_type="information", data=sources)
    assert "LKOH на 15,49% ниже максимума за 52 недели [2]" in final
    assert "упали" not in final and "Внимание:" not in final
    assert "Внимание:" in run_final(text.replace("[2]", "[1]"), task_type="information", data=sources)


def test_information_does_not_flag_missing_data_or_sma_periods():
    source = "Данные биржи VTBR: current_price: 51.95; SMA_50: 56.35; SMA_200: 59.8"
    text = ("Цена ниже 50-дневной (SMA_50 = 56.35) и 200-дневной скользящих средних (SMA_200 = 59.8) [1].\n"
            "Не хватает данных.")
    assert run_final(text, task_type="information", data=[source]) == text


def test_missing_market_context_is_not_a_citation_warning():
    text = "Не хватает данных о ситуации на нефтяном рынке."
    assert run_final(text, task_type="information", data=["Прибыль компании выросла"]) == text


def test_no_counted_arguments_explains_rejections_without_repeating_claims():
    answer = judgement(arg("bull", 4, "strong", 1, "Дивиденды 80%"),
                       arg("bear", 3, "strong", 1, "Дивиденды 90%"),
                       arg("bull", 3, "none", None, "Рост гарантирован"))
    final = run_final(answer)
    assert "числа не совпадают с цитатой (×2)" in final
    assert "нет подтверждения в цитатах (×1)" in final
    assert "80%" not in final and "Рост гарантирован" not in final


def test_debt_figures_alone_do_not_prove_risk_or_stability():
    source = "Краткосрочные кредиты и займы составили 80 890 млн рублей."
    items = args(
        arg("bear", 5, "strong", 1, "Обязательства 80 890 млн рублей создают риск ликвидности"),
        arg("bull", 5, "strong", 1, "Финансовая устойчивость подтверждается низким уровнем долга"),
        arg("bear", 4, "strong", 1, "Краткосрочные кредиты и займы составили 80 890 млн рублей"),
    )
    verify_arguments(items, [source])
    assert [a.evidence for a in items] == ["none", "none", "strong"]


def test_forecast_and_risk_do_not_prove_completed_events():
    items = args(arg("bull", 5, "strong", 1, "Выручка уже выросла на 30%"),
                 arg("bear", 5, "strong", 2, "У компании уже отозвали лицензию"),
                 arg("bull", 3, "strong", 1, "Прогнозируется рост выручки на 30%"))
    verify_arguments(items, ["Прогнозируется рост выручки на 30%", "Есть риск отзыва лицензии"])
    assert [a.evidence for a in items] == ["none", "none", "strong"]


def test_report_row_supports_profit_but_not_cash_flow_and_business_risk():
    source = ("ПАО «ЛУКОЙЛ», 2025 г. Чистая прибыль от продолжающейся деятельности — "
              "96 652 млн рублей. Отчёт, reports/lukoil/2025/LKOH_2025.pdf, с. 7.")
    items = args(
        arg("bull", 5, "strong", 1, "Прибыль 96 652 млн рублей свидетельствует о стабильном денежном потоке"),
        arg("bull", 5, "strong", 1, "Диверсифицированный бизнес снижает риски зависимости от одного сегмента"),
        arg("bull", 4, "weak", 1, "Низкая долговая нагрузка позволяет компании эффективно управлять рисками"),
        arg("bull", 4, "strong", 1, "В 2025 году у компании низкий долг"),
        arg("bull", 3, "strong", 1, "Чистая прибыль от продолжающейся деятельности — 96 652 млн рублей"),
    )
    verify_arguments(items, [source])
    assert [a.evidence for a in items] == ["none", "none", "none", "none", "strong"]


def test_information_retains_separate_report_facts_without_unsupported_ranking():
    sources = [
        "Лукойл, 2025 г. Прибыль от продолжающейся деятельности — 96 652 млн руб.. Отчёт, reports/lukoil/2025/test.pdf, с. 7.",
        "Татнефть, 2025 г. Прибыль за год — 152 048 млн рублей. Отчёт, reports/tatneft/2025/test.pdf, с. 8.",
    ]
    claim = "У Лукойла прибыль от продолжающейся деятельности 96 652 млн руб., а у Татнефти — прибыль за год 152 048 млн рублей"
    text = "Наиболее успешными являются Лукойл и Татнефть. " + claim + " [1, 2]."
    final = run_final(text, task_type="information", data=sources)
    assert "Наиболее успешными" not in final and "сопоставимые показатели" in final
    assert "Лукойл, 2025 год, Прибыль от продолжающейся деятельности — 96 652 млн рублей [1]." in final
    assert "Татнефть, 2025 год, Прибыль за год — 152 048 млн рублей [2]." in final
    combined = run_final("Наиболее успешные по прибыли — " + claim + " [1, 2].", task_type="information", data=sources)
    assert "[1]" in combined and "[2]" in combined and "сопоставимые показатели" in combined
    for refs in ("[1]", "[1, 3]", "[1, 1]"):
        wrong = run_final(f"{claim} {refs}.", task_type="information", data=sources)
        assert "Внимание:" in wrong and "[2]" not in wrong


def test_oil_comparison_keeps_only_the_cited_amount_without_inventing_a_leader():
    sources = [
        "ПАО «ЛУКОЙЛ», 2025 г. Итого капитал — 3 626 453 млн рублей. Отчёт, reports/lukoil/2025/test.pdf, с. 6.",
        "Группа «Татнефть», 2025 г. Прибыль за год — 152 048 млн рублей. Отчёт, reports/tatneft/2025/test.pdf, с. 9.",
    ]
    claim = ("Лукойл имеет наибольшую чистую прибыль и капитал, а Татнефть демонстрирует "
             "высокую годовую прибыль — 152,048 млн рублей [1, 2].")
    notice = ("Однако для точного сравнения необходима дополнительная информация о рыночной "
              "стоимости акций и других финансовых показателях.")
    final = run_final(claim + " " + notice, task_type="information", data=sources)
    assert "Прибыль за год — 152 048 млн рублей [2]." in final
    assert "наибольшую" not in final and "[1]" not in final
    assert "Внимание:" not in final and notice in final and "для выбора лидера" not in final


def test_amount_grouping_requires_unique_evidence_and_preserves_decimals():
    source = "Прибыль 152 048 млн рублей"
    text = "Прибыль 152,048 млн рублей"
    assert restore_grouping(text, [source]) == source
    assert restore_grouping(text, [text]) == text
    assert restore_grouping(text, [source, text]) == text
    assert restore_grouping(text, [source, source]) == text
    assert restore_grouping("Долг −1,234,567 млн рублей", ["Долг -1 234 567 млн рублей"]) == "Долг −1 234 567 млн рублей"
    for wrong in ("152,048 млрд рублей", "152,048 млн долларов", "−152,048 млн рублей",
                  "152,048%", "152,04 млн рублей", "152,0481 млн рублей", "1 152,048 млн рублей"):
        assert restore_grouping(wrong, [source]) == wrong
    items = args(arg("bull", 4, "strong", 1, text))
    verify_arguments(items, [source])
    assert items[0].text == source and items[0].evidence == "strong"
    for suffix in ("", " [2]"):
        final = run_final(text + suffix + ".", task_type="information", data=[source, "Ничего"])
        assert text not in final and "Внимание:" in final


def test_market_source_cannot_establish_business_claims_in_either_mode():
    quote = "Данные биржи VTBR: ticker: VTBR; current_price: 52.0; RSI_14: 24.74"
    claim = "Группа ВТБ, несмотря на меньшую прибыль, обладает значительной диверсификацией бизнеса и крупными активами"
    items = args(arg("bull", 5, "strong", 1, claim), arg("bear", 3, "strong", 1, "RSI равен 24,74"))
    verify_arguments(items, [quote])
    assert items[0].evidence == "none" and "биржевые показатели" in items[0].note
    assert items[1].evidence == "strong"
    final = run_final(claim + " [1]. Цена акции 52 рубля [1].", task_type="information", data=[quote])
    assert "диверсификац" not in final and "нужна отчётность" in final
    assert "Цена акции 52 рубля [1]." in final


def test_market_claims_need_the_relevant_indicator_and_cannot_predict_price():
    source = ("Данные биржи SBER: ticker: SBER; current_price: 270.75; RSI_14: 18.81; "
              "SMA_50: 287.15; trend_signal: Bearish")
    items = args(
        arg("bear", 4, "strong", 1, "Зависимость от цифрового бизнеса создаёт технологические риски"),
        arg("bear", 4, "strong", 1, "Государственный контроль повышает политические риски Сбера"),
        arg("bull", 5, "strong", 1, "Тренд и SMA_50 поддерживают дальнейший рост стоимости акций"),
        arg("bull", 3, "strong", 1, "RSI_21 равен 18,81"),
        arg("bull", 3, "strong", 1, "RSI_14 равен 270,75"),
        arg("bear", 3, "strong", 1, "Цена ниже SMA_50 (287,15)"),
    )
    verify_arguments(items, [source])
    assert [a.evidence for a in items] == ["none"] * 5 + ["strong"]
    assert "прогноз" in items[2].note


def test_one_batch_validates_paraphrases_before_scoring_and_preserves_direct_facts():
    sources = ["Суд принял заявление о банкротстве.", "Выручка выросла на 5%.", "Прибыль выросла на 7%."]
    answer = judgement(
        arg("bear", 5, "strong", 1, "Суд признал компанию банкротом"),
        arg("bull", 4, "strong", 2, "Выручка выросла на 5%"),
        arg("bull", 4, "strong", 3, "Прибыль увеличилась на 7%"),
    )
    calls = []

    def invoke(messages):
        calls.append(messages)
        if len(calls) == 1:
            return SimpleNamespace(content=answer)
        batch = json.loads(messages[-1].content)
        assert [x["sources"] for x in batch] == [[sources[0]], [sources[2]]]
        return SimpleNamespace(content='{"checks":[{"id":3,"supported":true},{"id":1,"supported":false}]}')

    result = judge(SimpleNamespace(invoke=invoke), "за", "против", sources)
    assert len(calls) == 2 and result["attempts"] == 1
    assert result["score"] == 1 and result["verdict"] == VERDICT_POSITIVE
    assert result["arguments"][0]["evidence"] == "none"
    assert result["supported"] == 2


def test_incomplete_or_ambiguous_checks_never_approve_guesses():
    answer = judgement(arg("bull", 5, "strong", 1, "Выплаты стабильны"),
                       arg("bear", 4, "strong", 2, "Долг вырос вдвое"))
    for bad in ("ошибка", '{}', '{"checks":[{"id":1,"supported":"true"}]}',
                '{"checks":[{"id":1,"supported":true},{"id":1,"supported":false}]}',
                '{"checks":[{"id":true,"supported":true}]}'):
        responses = iter([answer, bad])
        model = SimpleNamespace(invoke=lambda _: SimpleNamespace(content=next(responses)))
        result = judge(model, "за", "против", CITATIONS)
        assert result["supported"] == 1 and result["score"] == 0
        assert "смысловой проверки" in result["arguments"][0]["note"]
        assert result["arguments"][1]["evidence"] == "strong"


def test_information_semantic_failure_removes_only_the_unverified_statement():
    replies = iter(["Компания вышла на новые рынки [1]. Долг вырос вдвое [2].",
                    '{"checks":[{"id":1,"supported":false}]}'])
    model = SimpleNamespace(invoke=lambda _: SimpleNamespace(content=next(replies)))
    result = synthesizer_node(make_state(task_type="information"), model=model)
    assert "новые рынки" not in result["final"]
    assert "Долг вырос вдвое [2]." in result["final"]
    assert len(result["messages"]) == 2


def test_uncited_peak_is_corrected_only_for_one_consistent_ticker():
    source = "Данные биржи: ticker: VTBR; max_drawdown_52w_pct: -47.36"
    claim = "Максимальное снижение цены за последние 52 недели составило 47.36%."
    final = run_final(claim, task_type="information", data=[source], task="Расскажи про ВТБ")
    assert "Последняя цена VTBR на 47,36% ниже максимума за 52 недели [1]." == final
    for task, data in [("Расскажи про Сбер", [source]), ("Расскажи про ВТБ", [source, source])]:
        final = run_final(claim, task_type="information", data=data, task=task)
        assert "47,36%" not in final and "Внимание:" in final
