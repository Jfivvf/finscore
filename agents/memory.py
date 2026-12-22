import json
import os
import re
from pathlib import Path
from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import tool
from src.client import get_client
from src.load_state import read as read_best


MEMORY_DIR = Path(__file__).resolve().parent.parent / "memory"
LIMIT = 10
LESSON_MAX_LENGTH = 300

NAMES = {
    "bull": "Бык",
    "bear": "Медведь",
}


def enabled():
    """Проверяет, включена ли память."""
    return os.getenv("FINSCORE_MEMORY", "1") != "0"


def load(side):
    """Загружает уроки конкретного агента."""
    if side not in NAMES:
        return []

    path = MEMORY_DIR / f"{side}.json"

    try:
        data = json.loads(path.read_text(encoding="utf-8"))

        if not isinstance(data, list):
            return []

        return [
            item.strip()
            for item in data
            if isinstance(item, str) and item.strip()
        ][-LIMIT:]

    except (OSError, ValueError):
        return []


def liked(side, limit=3):
    """
    Возвращает хорошие аргументы из дебатов,которые пользователь одобрил.
    """
    if side not in NAMES:
        return []

    found = []

    for state in read_best():
        arguments = state.get("judge_arguments", [])

        if not isinstance(arguments, list):
            continue

        for argument in arguments:
            if not isinstance(argument, dict):
                continue

            if argument.get("side") != side:
                continue

            # Берём только аргументы с сильным подтверждением.
            if argument.get("evidence") != "strong":
                continue

            # Если судья указал причину ошибки, аргумент не используем.
            if argument.get("note"):
                continue

            text = argument.get("text", "")

            if not isinstance(text, str) or not text.strip():
                continue

            # Убираем конкретные числовые значения,чтобы пример был полезен для других компаний.
            text = re.sub(
                r"\d+(?:[.,]\d+)?",
                "N",
                text.strip()
            )

            found.append({
                "task": state.get("task", ""),
                "argument": text,
            })

    return found[-limit:]


def has_experience(side):
    """Проверяет, есть ли у агента опыт."""
    if not enabled():
        return False

    return bool(load(side) or liked(side))


def make_recall_tool(side):
    """Создаёт инструмент чтения памяти для конкретной стороны."""

    @tool
    def recall_experience() -> str:
        """
        Прочитать собственные уроки и хорошие аргументы
        из предыдущих дебатов.
        """
        if not enabled():
            return json.dumps(
                {"lessons": [], "liked": []},
                ensure_ascii=False
            )

        result = {
            "lessons": load(side),
            "liked": liked(side),
        }

        return json.dumps(result, ensure_ascii=False, indent=2)

    return recall_experience


def make_save_tool(side):
    """Создаёт инструмент сохранения урока."""

    @tool
    def save_lesson(lesson: str) -> str:
        """
        Сохранить общее правило, которое поможет
        лучше аргументировать позицию в следующих дебатах.
        """
        lesson = lesson.strip()

        if not lesson or len(lesson) > LESSON_MAX_LENGTH:
            return json.dumps(
                {"saved": False, "reason": "invalid_length"},
                ensure_ascii=False
            )

        # Не сохраняем уроки с конкретными числами.
        if any(char.isdigit() for char in lesson):
            return json.dumps(
                {"saved": False, "reason": "contains_numbers"},
                ensure_ascii=False
            )

        lessons = load(side)

        # Убираем повтор, если такой урок уже существует.
        lessons = [item for item in lessons if item != lesson]

        lessons.append(lesson)

        MEMORY_DIR.mkdir(parents=True, exist_ok=True)

        path = MEMORY_DIR / f"{side}.json"

        path.write_text(
            json.dumps(
                lessons[-LIMIT:],
                ensure_ascii=False,
                indent=2
            ),
            encoding="utf-8"
        )

        return json.dumps(
            {"saved": True},
            ensure_ascii=False
        )

    return save_lesson


def reflect(arguments, model=None):
    """
    Анализирует оценки судьи после завершения дебатов и сохраняет по одному новому уроку для каждой стороны.
    """
    if not enabled():
        return []

    if not isinstance(arguments, list) or not arguments:
        print("[Memory] Нет аргументов для анализа.")
        return []

    reflection_model = model or get_client()

    responses = []

    for side, name in NAMES.items():

        own_arguments = []

        for argument in arguments:
            if not isinstance(argument, dict):
                continue

            if argument.get("side") != side:
                continue

            own_arguments.append({
                "text": argument.get("text", ""),
                "strength": argument.get("strength", 0),
                "evidence": argument.get("evidence", "none"),
                "note": argument.get("note", ""),
            })

        if not own_arguments:
            continue

        save_tool = make_save_tool(side)

        try:
            model_with_tools = reflection_model.bind_tools(
                [save_tool]
            )

            response = model_with_tools.invoke([
                SystemMessage(
                    content=(
                        f"Ты — агент {name} в финансовых дебатах.\n"
                        "Дебаты завершены. Судья оценил твои аргументы.\n\n"

                        "Проанализируй оценки и сформулируй ОДНО "
                        "общее правило, которое поможет тебе "
                        "аргументировать лучше в следующих дебатах.\n\n"

                        "Учитывай:\n"
                        "- какие аргументы получили сильное подтверждение;\n"
                        "- какие аргументы были слабыми;\n"
                        "- какие ошибки указал судья;\n"
                        "- как можно улучшить аргументацию.\n\n"

                        "Правило должно быть универсальным, "
                        "а не относиться к конкретной компании.\n"
                        "Не используй названия компаний и цифры.\n\n"

                        "Обязательно сохрани сформулированное правило "
                        "через инструмент save_lesson.\n"
                        "Не ограничивайся обычным текстовым ответом."
                    )
                ),
                HumanMessage(
                    content=json.dumps(
                        own_arguments,
                        ensure_ascii=False,
                        indent=2
                    )
                ),
            ])

            responses.append(response)

            tool_calls = getattr(response, "tool_calls", []) or []

            saved = False

            for call in tool_calls:
                if call.get("name") != "save_lesson":
                    continue

                result = save_tool.invoke(call.get("args", {}))

                print(
                    f"[Memory] {name}: "
                    f"{call.get('args', {})} -> {result}"
                )

                try:
                    saved = json.loads(result).get("saved", False)
                except (TypeError, ValueError):
                    saved = False

                break

            if not saved:
                print(
                    f"[Memory] {name}: "
                    "модель не сохранила новый урок."
                )

        except Exception as error:
            print(
                f"[Memory] {name}: "
                f"ошибка обновления памяти: "
                f"{type(error).__name__}: {error}"
            )

    return responses
