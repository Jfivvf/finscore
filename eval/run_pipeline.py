import argparse
import io
import json
import os
import sys
from contextlib import nullcontext, redirect_stdout
from pathlib import Path

os.environ.setdefault("GIGACHAT_MAX_RETRIES", "5")
os.environ.setdefault("GIGACHAT_RETRY_BACKOFF_FACTOR", "2")

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from agents.synthesizer import get_judge_model
from eval.pipeline import load_database, run_question, to_markdown


def main():
    parser = argparse.ArgumentParser(description="Замер всего графа")
    parser.add_argument("--output", type=Path, default=ROOT / "eval" / "pipeline_report.md",
                        help="Куда записать отчёт")
    parser.add_argument("--cases", type=Path, default=ROOT / "eval" / "pipeline_cases.json",
                        help="JSON с вопросами, например eval/RAGTypeQuantCases.json")
    parser.add_argument("--verbose", action="store_true", help="Показать реплики и логи агентов")
    args = parser.parse_args()
    cases = json.loads(args.cases.read_text(encoding="UTF-8"))
    if not cases or any(not c.get("question") or not (c.get("task_type") or c.get("expected_type")) for c in cases):
        parser.error("Нужны вопросы с полями question и task_type или expected_type")
    from src.graph import build_graph

    graph = build_graph()
    client = get_judge_model()
    database = load_database()
    rows = []
    for i, case in enumerate(cases, 1):
        print(f"[{i}/{len(cases)}] {case['question']}", flush=True)
        with nullcontext() if args.verbose else redirect_stdout(io.StringIO()):
            row = run_question(graph, case, client, database)
        rows.append(row)
        if not row["route_ok"]:
            print(f"  Получен тип {row['task_type']}, ожидался {row['expected']}")
    report = to_markdown(rows, client.model)
    args.output.write_text(report, encoding="UTF-8")
    print(report)


if __name__ == "__main__":
    main()
