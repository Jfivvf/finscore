from pathlib import Path
from langchain_core.messages import HumanMessage, SystemMessage, AIMessage
from src.client import get_client
from src.state import State
from pydantic import BaseModel, Field
from typing import Literal
from src.load_state import read

DIR = Path(__file__).parent
with open(DIR / "orchestrator_prompt.txt", "r", encoding="UTF-8") as f:
    prompt = f.read()


class OrchestratorQuery(BaseModel):
    """Определение задачи и типа запроса"""
    task: str = Field(description="Описание задачи")
    task_type: Literal["irrelevant", "information", "choice"] = Field(description="Тип запроса")


def invoke_with_retry(model, messages):
    """Один повтор при сбое сети или токена."""
    for attempt in (1, 2):
        try:
            return model.invoke(messages)
        except Exception as e:
            print(f"[Orchestrator] попытка {attempt} не удалась: {e}")
            if attempt == 2:
                raise


def orchestrator_node(state: State) -> dict:
    """Определение задачи и типа запроса"""
    model = get_client().with_structured_output(
        OrchestratorQuery,
        include_raw=True
    )
    message = state["messages"][-1].content
    history = read()
    few_shot = [SystemMessage(content=prompt)]
    few_shot.append(HumanMessage(content="Стоит ли получать водительские права?")),
    few_shot.append(AIMessage(content='{"task_type": "irrelevant", "task": ""}'))
    for item in history:
        few_shot.append(HumanMessage(content=item["task"]))
        few_shot.append(AIMessage(content=f'{{"task_type": "{item['task_type']}", "task": "{item['task']}"}}'))
    few_shot.append(HumanMessage(content="Как дела у ит-грандов"))
    few_shot.append(AIMessage(content='{"task_type": "information", "task": "Как дела у ит-грандовIT"}'))
    few_shot.append(HumanMessage(content="Кого из компании ты считаешь душой любой встречи?")),
    few_shot.append(AIMessage(content='{"task_type": "irrelevant", "task": ""}'))
    try:
        response = invoke_with_retry(model, few_shot + [HumanMessage(content=message)])
    except Exception as e:
        print(f"[Orchestrator]: Сбой сети {e}")
        return {
            "task": "",
            "task_type": "netError",
            "messages": []
        }
    
    print("orchestrator:")
    try:
        task = response["parsed"].task
    except:
        task = ""
    try:
        task_type = response["parsed"].task_type
    except:
        task_type = "irrelevant"

    if task_type == "information":
        if "ефтегаз" in task or "нефтян" in task or "газов" in task:
            task += "Посмотри еще Роснефть ROSN, Газпром GAZP, Лукойл LKOH, Татнефть TATN"
        if "банк" in task:
            task += "Посмотри еще ВТБ VTBR, Сбер SBER, Альфа-банк AFKS, Т-банк T, Совкомбанк SVCB"
        if "IT" in task:
            task += "Посмотри еще Яндекс YDEX, Мегафон MFON, Озон OZON, МТС MTSS"
        if "металл" in task:
            task += "Посмотри еще НЛМК NLMK, Норникель GMKN, Северсталь CHMF"
    
    print(task, task_type, response["raw"].usage_metadata, "\n\n")
    return {
        "task": task,
        "task_type": task_type,
        "messages": [response["raw"]]
    }
