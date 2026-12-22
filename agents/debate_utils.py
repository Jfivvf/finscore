import json
from pathlib import Path
from langchain_core.messages import (
    HumanMessage,
    SystemMessage,
    ToolMessage,
)
from agents.synthesizer import get_citations, format_citations
from agents import memory
from src.client import get_client


DIR = Path(__file__).parent
MIN_ROUNDS = 2
MAX_ROUNDS = 4
DEFAULT_ROUNDS = 3
DEBATE_TEMPERATURE = 0.3
SIDE_TITLE = {
    "bull": "Бык",
    "bear": "Медведь",
}


MEMORY_HINT = """
У тебя есть возможность обратиться к собственной памяти
через инструмент recall_experience.
Если предыдущий опыт может помочь в текущих дебатах,
самостоятельно вызови recall_experience перед формированием ответа.
Используй сохранённые уроки и хорошие аргументы как опыт,
но не копируй их механически.
Если память не нужна, можешь не вызывать инструмент.
"""


def load_prompt(name):
    """Читает промпт из папки agents."""
    with open(DIR / name, "r", encoding="UTF-8") as file:
        return file.read()


def get_max_rounds(state):
    """Ограничивает количество раундов."""
    try:
        rounds = int(state.get("max_rounds", DEFAULT_ROUNDS))
    except (TypeError, ValueError):
        rounds = DEFAULT_ROUNDS

    return max(MIN_ROUNDS, min(MAX_ROUNDS, rounds))


def join_side(history, side):
    """Объединяет все аргументы одной стороны."""
    return "\n\n".join(
        f"Раунд {item['round']}: {item['text']}"
        for item in history
        if item["side"] == side
    )


def build_messages(system_prompt, state, side, round_no):
    """Формирует контекст текущего хода."""
    history = state.get("debate_history") or []

    quant = json.dumps(
        state.get("quant_data") or {},
        ensure_ascii=False,
        indent=2
    )

    parts = [
        f"Задача пользователя: {state.get('task', '')}",
        "",
        format_citations(get_citations(state)),
        f"Данные от биржи:\n{quant}",
        "",
    ]

    if history:
        parts.append("Ход дебатов:")

        for item in history:
            parts.append(
                f"[Раунд {item['round']}, "
                f"{SIDE_TITLE[item['side']]}] "
                f"{item['text']}"
            )

        parts.append("")

    opponent = [
        item for item in history
        if item["side"] != side
    ]

    if opponent:
        parts.append(
            f"Сейчас раунд {round_no}. "
            f"Ответь на последний довод оппонента "
            f"({SIDE_TITLE[opponent[-1]['side']]}) "
            "и добавь новый аргумент."
        )
    else:
        parts.append(
            f"Сейчас раунд {round_no}. "
            "Ты начинаешь дебаты: изложи свою позицию."
        )

    return [
        SystemMessage(content=system_prompt),
        HumanMessage(content="\n".join(parts)),
    ]


def ask_agent(model, messages, side):
    """
    Отправляет запрос агенту с возможностью чтения памяти.

    Модель самостоятельно решает, вызывать ли recall_experience.
    При ошибке используется обычный вызов модели.
    """
    if not memory.enabled():
        return [model.invoke(messages)]

    try:
        if not hasattr(model, "bind_tools"):
            return [model.invoke(messages)]

        if not memory.has_experience(side):
            return [model.invoke(messages)]

        recall_tool = memory.make_recall_tool(side)

        # Добавляем агенту информацию о доступной памяти.
        system_prompt = messages[0].content + MEMORY_HINT

        messages_with_memory = [
            SystemMessage(content=system_prompt),
            *messages[1:],
        ]

        model_with_tools = model.bind_tools([recall_tool])

        first_response = model_with_tools.invoke(
            messages_with_memory
        )

        tool_calls = getattr(
            first_response,
            "tool_calls",
            []
        ) or []

        # Модель решила не читать память.
        if not tool_calls:
            return [first_response]

        tool_messages = []

        for call in tool_calls:
            if call.get("name") != "recall_experience":
                continue

            tool_result = recall_tool.invoke({})

            tool_messages.append(
                ToolMessage(
                    content=tool_result,
                    tool_call_id=call["id"],
                )
            )

        # Если подходящего вызова инструмента нет,используем первый ответ.
        if not tool_messages:
            return [first_response]

        # Передаём результат инструмента обратно модели.
        second_response = model_with_tools.invoke(
            messages_with_memory
            + [first_response]
            + tool_messages
        )

        return [
            first_response,
            *tool_messages,
            second_response,
        ]

    except Exception as error:
        print(
            f"[Memory] Не удалось использовать память "
            f"для {SIDE_TITLE[side]}: "
            f"{type(error).__name__}: {error}"
        )

        # Не позволяем проблемам памяти останавливать дебаты.
        return [model.invoke(messages)]


def run_turn(state, side, prompt_name, round_no, model=None):
    """Выполняет один ход дебатов."""
    model = model or get_client(
        temperature=DEBATE_TEMPERATURE
    )

    messages = build_messages(
        load_prompt(prompt_name),
        state,
        side,
        round_no
    )

    responses = ask_agent(model, messages, side)

    response = responses[-1]

    text = (
        response.content or ""
    ).strip() or "(ответ не получен)"

    entry = {
        "round": round_no,
        "side": side,
        "text": text,
    }

    history = (
        state.get("debate_history") or []
    ) + [entry]

    print(
        f"{SIDE_TITLE[side]}, раунд {round_no}:\n"
        f"{text}\n\n"
    )

    return {
        "debate_history": [entry],
        f"{side}_argument": join_side(history, side),
        "messages": responses,
    }
