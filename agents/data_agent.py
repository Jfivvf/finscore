from src.state import State
from src.client import get_client
from pydantic import BaseModel, Field
from typing import List

DIR = Path(__file__).parent
with open(DIR / "data_agent_prompt.txt", "r", encoding="UTF-8") as f:
    prompt = f.read()


class DataAgentQuery(BaseModel):
    """Список цитат по запросу"""
    citations: List[str] = Field(description="Список цитат по запросу")


def data_agent_node(state: State) -> dict:
