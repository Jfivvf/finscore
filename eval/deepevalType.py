# Запуск: python -m eval.deepevalType

from deepeval.metrics import BaseMetric
from deepeval.test_case import LLMTestCase
from langchain_core.messages import HumanMessage
from src.state import State
from agents.orchestrator import orchestrator_node
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
import json

from pathlib import Path
import shutil
shutil.rmtree(Path(__file__).parent.parent / ".deepeval")

class TypeMetric(BaseMetric):
    def __init__(self):
        self.threshold = 0.88
        self.score = 0.0
        self.reason = ""
        self.success = False

    def measure(self, test_case: LLMTestCase) -> float:
        actual = test_case.actual_output
        expected = test_case.expected_output
        self.score = actual == expected
        self.success = self.score >= self.threshold
        if self.score:
            self.reason = "OK"
        else:
            self.reason = f"Ожидалось '{expected}', получено '{actual}'"
        return self.score

    async def a_measure(self, test_case: LLMTestCase) -> float:
        return self.measure(test_case)

    def is_successful(self) -> bool:
        return self.success

    @property
    def __name__(self):
        return "Type"


with open(Path(__file__).parent / "RAGTypeQuantCases.json", "r", encoding="utf-8") as f:
    GOLDEN = json.load(f)

def build_test_case(golden: dict) -> LLMTestCase:
    result = orchestrator_node(State(messages=[HumanMessage(content=golden["question"])]))

    return LLMTestCase(
        input=golden["question"],
        actual_output=result.get("task_type", ""),
        expected_output=golden["expected_type"]
    )


test_cases = [build_test_case(g) for g in GOLDEN]

evaluate(test_cases=test_cases, metrics=[TypeMetric()], async_config=AsyncConfig(run_async=False))
