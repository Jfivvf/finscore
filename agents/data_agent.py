from src.rag import retrieve
from src.state import State


def data_agent_node(state: State) -> dict:
    """Ищет в отчётах (data/reports) куски по запросу и отдаёт их дословно с источником.
    LLM здесь не нужна: цитаты не могут быть выдуманы, токены не тратятся."""
    query = f"{state.get('task', '')} {state['messages'][0].content if state.get('messages') else ''}"
    hits = retrieve(query)
    data = [{"text": c.text, "source": c.source, "page": c.page} for _, c in hits]
    print("data_agent:", [(round(s, 2), c.source) for s, c in hits])
    if any(c.source.startswith("_demo") for _, c in hits):
        print("data_agent: ВНИМАНИЕ, в выдаче демо-данные (_demo*), положите реальные отчёты в data/reports/")
    return {"data": data}
