import json

from agents import memory


def test_lesson_is_saved(monkeypatch, tmp_path):
    monkeypatch.setattr(memory, "MEMORY_DIR", tmp_path)

    tool = memory.make_save_tool("bull")

    result = json.loads(
        tool.invoke({
            "lesson": "Используй аргументы с подтверждением из источников"
        })
    )

    assert result["saved"] is True

    assert (
        "Используй аргументы с подтверждением из источников"
        in memory.load("bull")
    )


def test_numeric_lesson_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(memory, "MEMORY_DIR", tmp_path)

    tool = memory.make_save_tool("bear")

    result = json.loads(
        tool.invoke({
            "lesson": "Учитывай показатель 2025 года"
        })
    )

    assert result["saved"] is False
    assert memory.load("bear") == []


def test_empty_lesson_is_rejected(monkeypatch, tmp_path):
    monkeypatch.setattr(memory, "MEMORY_DIR", tmp_path)

    tool = memory.make_save_tool("bull")

    result = json.loads(
        tool.invoke({"lesson": "   "})
    )

    assert result["saved"] is False


def test_memories_are_separated(monkeypatch, tmp_path):
    monkeypatch.setattr(memory, "MEMORY_DIR", tmp_path)

    bull = memory.make_save_tool("bull")
    bear = memory.make_save_tool("bear")

    bull.invoke({
        "lesson": "Проверяй подтверждение финансовых показателей"
    })

    bear.invoke({
        "lesson": "Учитывай риски и слабые стороны компании"
    })

    assert memory.load("bull") == [
        "Проверяй подтверждение финансовых показателей"
    ]

    assert memory.load("bear") == [
        "Учитывай риски и слабые стороны компании"
    ]


def test_memory_limit(monkeypatch, tmp_path):
    monkeypatch.setattr(memory, "MEMORY_DIR", tmp_path)

    tool = memory.make_save_tool("bull")

    lessons = [
        "Проверяй подтверждение аргументов",
        "Разделяй факты и предположения",
        "Учитывай финансовые риски",
        "Сравнивай показатели за одинаковые периоды",
        "Используй только надёжные источники",
        "Не делай выводов без доказательств",
        "Учитывай долговую нагрузку",
        "Проверяй качество отчётности",
        "Учитывай динамику денежных потоков",
        "Отделяй рыночные данные от бизнес показателей",
        "Проверяй причинно следственные связи",
        "Не повторяй аргументы оппонента",
        "Учитывай отраслевой контекст",
    ]

    for lesson in lessons:
        tool.invoke({"lesson": lesson})

    saved = memory.load("bull")

    assert len(saved) == memory.LIMIT
    assert saved == lessons[-memory.LIMIT:]


def test_liked_uses_structured_arguments(monkeypatch):
    best = [
        {
            "task": "Анализ компании",
            "judge_arguments": [
                {
                    "side": "bull",
                    "text": "Компания демонстрирует устойчивый рост выручки",
                    "strength": 5,
                    "evidence": "strong",
                    "note": "",
                },
                {
                    "side": "bear",
                    "text": "Компания имеет значительную долговую нагрузку",
                    "strength": 4,
                    "evidence": "strong",
                    "note": "",
                },
                {
                    "side": "bull",
                    "text": "Компания обязательно вырастет",
                    "strength": 2,
                    "evidence": "weak",
                    "note": "",
                },
            ],
        }
    ]

    monkeypatch.setattr(memory, "read_best", lambda: best)

    bull_arguments = memory.liked("bull")
    bear_arguments = memory.liked("bear")

    assert len(bull_arguments) == 1
    assert len(bear_arguments) == 1

    assert bull_arguments[0]["task"] == "Анализ компании"
    assert "рост выручки" in bull_arguments[0]["argument"]


def test_load_invalid_json(monkeypatch, tmp_path):
    monkeypatch.setattr(memory, "MEMORY_DIR", tmp_path)

    (tmp_path / "bull.json").write_text(
        "{invalid json",
        encoding="utf-8"
    )

    assert memory.load("bull") == []


def test_load_non_list_json(monkeypatch, tmp_path):
    monkeypatch.setattr(memory, "MEMORY_DIR", tmp_path)

    (tmp_path / "bull.json").write_text(
        '{"lesson": "test"}',
        encoding="utf-8"
    )

    assert memory.load("bull") == []
