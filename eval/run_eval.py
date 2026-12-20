import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("GIGACHAT_MAX_RETRIES", "5")
os.environ.setdefault("GIGACHAT_RETRY_BACKOFF_FACTOR", "2")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.synthesizer import DISCLAIMER, get_judge_model
from eval.metrics import run_case, summarize, to_markdown
from eval.tracking import TrackedModel


def build_deepeval(client):
    os.environ.setdefault("DEEPEVAL_TELEMETRY_OPT_OUT", "YES")
    from deepeval.metrics import AnswerRelevancyMetric, FaithfulnessMetric
    from deepeval.models.base_model import DeepEvalBaseLLM
    from deepeval.test_case import LLMTestCase

    class GigaChatJudge(DeepEvalBaseLLM):
        def load_model(self):
            return client

        def get_model_name(self):
            return client.model

        def generate(self, prompt, schema=None):
            if schema is not None:
                return client.with_structured_output(schema, method="json_schema").invoke(prompt)
            return client.invoke(prompt).content

        async def a_generate(self, prompt, schema=None):
            if schema is not None:
                return await client.with_structured_output(schema, method="json_schema").ainvoke(prompt)
            return (await client.ainvoke(prompt)).content

    options = dict(model=GigaChatJudge(), async_mode=False, include_reason=False)

    def measure(task, final, citations):
        body = final.partition("\nИсточники:")[0].strip().removesuffix(DISCLAIMER).strip()
        if not task.strip() or not body:
            return None, None
        test = LLMTestCase(input=task, actual_output=body, retrieval_context=citations)
        scores = []
        for metric in (FaithfulnessMetric(**options, penalize_ambiguous_claims=True),
                       AnswerRelevancyMetric(**options)):
            try:
                score = metric.measure(test, _show_indicator=False)
                scores.append(score if metric.verdicts else None)
            except (ValueError, KeyError, TypeError) as error:
                print(f"DeepEval {metric.__name__} — {type(error).__name__}", file=sys.stderr)
                scores.append(None)
        return tuple(scores)

    return measure


def main():
    """Замер судьи по cases.json."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", type=int, default=5)
    parser.add_argument("--deepeval", action="store_true", help="Дополнительно измерить Faithfulness и Answer Relevancy")
    parser.add_argument("--dataset", choices=("all", "reports", "synthetic"), default="all")
    parser.add_argument("--output", type=Path, default=ROOT / "eval" / "report.md",
                        help="Куда записать отчёт")
    args = parser.parse_args()
    if args.runs < 1:
        parser.error("Нужен хотя бы один прогон")

    with open(ROOT / "eval" / "cases.json", "r", encoding="UTF-8") as f:
        cases = json.load(f)

    if args.dataset != "all":
        cases = [c for c in cases if bool(c.get("source")) == (args.dataset == "reports")]
    if not cases:
        parser.error("В выборке нет кейсов")
    client = get_judge_model()
    measure = build_deepeval(client) if args.deepeval else None
    model = TrackedModel(client)
    judge_model = TrackedModel(client)

    rows = []
    for i, case in enumerate(cases, 1):
        print(f"[{i}/{len(cases)}] {case['name']}", flush=True)
        rows.append(run_case(model, judge_model, case, args.runs, measure))
    usage = {
        "model": client.model,
        "calls_per_answer": model.calls / (len(cases) * args.runs),
        "tokens_per_call": model.tokens / max(model.calls, 1),
        "seconds_per_call": model.seconds / max(model.calls, 1),
    }
    report = to_markdown(rows, summarize(rows), usage, args.runs)
    args.output.write_text(report, encoding="UTF-8")
    print(report)


if __name__ == "__main__":
    main()
