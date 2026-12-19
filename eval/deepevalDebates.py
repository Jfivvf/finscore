# Запуск: python -m eval.deepevalDebates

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
from agents.bull import bull_node
from agents.bear import bear_node
from agents.debate_utils import get_max_rounds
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


from deepeval.metrics import FaithfulnessMetric


with open(Path(__file__).parent / "cases.json", "r", encoding="utf-8") as f:
    GOLDEN = json.load(f)

def build_test_case(golden: dict) -> LLMTestCase:
    state = State(task=golden["task"], data=golden["citations"], debate_history=[])

    rounds_need = get_max_rounds(state)
    while state.get("debate_round", 0) < rounds_need:
        bullRes = bull_node(state)
        state["debate_history"] += bullRes["debate_history"]
        state["debate_round"] = bullRes["debate_round"]
        state["debate_history"] += bear_node(state)["debate_history"]
    history = state["debate_history"]
    answer = [0 for i in range(len(history))]
    for i, h in enumerate(history, 0):
        answer[i] = f"Раунд {h['round']}, {h['side']}: {h['text']}"

    return LLMTestCase(
        input=golden["task"],
        actual_output="\n".join(answer),
        retrieval_context=golden["citations"]
    )


test_cases = [build_test_case(g) for g in GOLDEN]
metrics = [
    FaithfulnessMetric(model=GigaChatJudge(), threshold=0.4)
]

evaluate(test_cases=test_cases, metrics=metrics, async_config=AsyncConfig(run_async=False))