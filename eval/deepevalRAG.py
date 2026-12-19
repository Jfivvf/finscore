# Запуск: python -m eval.deepevalRAG

from deepeval.models.base_model import DeepEvalBaseLLM
from src.client import get_client
from pydantic import BaseModel

from pathlib import Path
import shutil
shutil.rmtree(Path(__file__).parent.parent / ".deepeval")

from deepeval.test_case import LLMTestCase
from deepeval import evaluate
from deepeval.evaluate import AsyncConfig
from src.state import State
from agents.data_agent import data_agent_node
import json


class GigaChatJudge(DeepEvalBaseLLM):
    def __init__(self):
        self.model = get_client(temperature=0)

    def get_model_name(self) -> str:
        return "GigaChat-2-Pro"

    def load_model(self):
        return self.model

    def generate(self, prompt: str, schema: BaseModel | None = None) -> str:
        if schema:
            return self.model.with_structured_output(schema, method="json_schema").invoke(prompt)
        return self.model.invoke(prompt).content

    async def a_generate(self, prompt: str) -> str:
        response = await self.model.ainvoke(prompt)
        return response.content


from deepeval.metrics import (
    ContextualPrecisionMetric,
    ContextualRecallMetric,
    ContextualRelevancyMetric,
)


with open(Path(__file__).parent / "RAGTypeQuantCases.json", "r", encoding="utf-8") as f:
    GOLDEN = json.load(f)

def build_test_case(golden: dict) -> LLMTestCase:
    result = data_agent_node(State(task=golden["question"]))
    citations = result.get("data", [])

    return LLMTestCase(
        input=golden["question"],
        actual_output="\n".join(citations),
        expected_output=golden["expected_output"],
        retrieval_context=citations
    )


test_cases = [build_test_case(g) for g in GOLDEN if g["expected_type"] != "irrelevant"]
metrics = [
    ContextualPrecisionMetric(model=GigaChatJudge(), threshold=0.5),
    ContextualRecallMetric(model=GigaChatJudge(), threshold=0.4),
    ContextualRelevancyMetric(model=GigaChatJudge(), threshold=0.4)
]

evaluate(test_cases=test_cases, metrics=metrics, async_config=AsyncConfig(run_async=False))