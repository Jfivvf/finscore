import json
import logging
import re
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage
from pydantic import BaseModel, Field

from src import pdf_reports as pdf
from src.client import get_client
from src.state import State

LOG = logging.getLogger(__name__)
PROMPT = Path(__file__).with_name("data_agent_prompt.txt").read_text(encoding="utf-8")
DEBT = ["Краткосрочные кредиты и займы с текущей частью", "Долгосрочные кредиты и займы за вычетом текущей части"]
METRICS = {
    "Активы": ["итого актив", "всего актив"],
    "Обязательства": ["итого обязательств", "всего обязательств"],
    "Капитал": ["итого капитал", "итого собственных средств", "всего капитал"],
    "Денежные средства и эквиваленты": ["денежные средства и их эквиваленты", "денежные средства и эквиваленты"],
    "Прибыль за год": ["прибыль за год", "убыток за год", "чистая прибыль"],
    "Выручка": ["выручка"],
    "Операционный денежный поток": ["от операционной деятельности", "от текущей деятельности"],
    DEBT[0]: ["краткосрочные кредиты и займы", "краткосрочные заемные средства"],
    DEBT[1]: ["долгосрочные кредиты и займы", "долгосрочные заемные средства"],
    "Чистые процентные доходы": ["чистые процентные доходы", "чистый процентный доход"],
    "Кредиты и авансы клиентам": ["кредиты и авансы клиентам", "кредиты клиентам"],
    "Средства физических лиц": ["средства физических лиц"],
    "Средства корпоративных клиентов": ["средства корпоративных клиентов"],
}
COMMON = ["Активы", "Обязательства", "Капитал", "Денежные средства и эквиваленты", "Прибыль за год"]
SECTOR = {
    "нефтегаз": ["Выручка", "Операционный денежный поток", *DEBT],
    "банк": ["Чистые процентные доходы", "Кредиты и авансы клиентам", "Средства физических лиц",
             "Средства корпоративных клиентов"],
}


class Request(BaseModel):
    company: str
    metrics: list[str]
    overview: bool = False


class Plan(BaseModel):
    """Запрошенные компании и показатели годовых отчётов."""
    requests: list[Request] = Field(default_factory=list)


class Row(BaseModel):
    metric: str
    label: str
    raw_value: str
    raw_unit: str
    page: int


class Extraction(BaseModel):
    """Значения показателей из фрагментов PDF."""
    rows: list[Row] = Field(default_factory=list)


def ask(model, schema, instruction, payload):
    messages = [
        SystemMessage(content=instruction),
        HumanMessage(content=json.dumps(payload, ensure_ascii=False)),
    ]
    for attempt in (1, 2):
        try:
            return model.with_structured_output(schema).invoke(messages)
        except Exception as e:
            print(f"[Data_agent] попытка {attempt} не удалась: {e}")
            if attempt == 2:
                return schema()


def alias_pattern(company):
    return r"(?<!\w)(?:" + "|".join(map(re.escape, company["aliases"])) + r")(?!\w)"


def select_companies(task):
    """Ищем по названиям и тикерам. Для отраслевого задания берём компании сектора."""
    companies = pdf.catalog()
    selected = {k: c for k, c in companies.items() if re.search(alias_pattern(c), task)}
    if selected:
        return selected
    sectors = set()
    if re.search(r"\bбанк(?:и|ов|ам|ами|ах|овск\w*)\b", task):
        sectors.add("банк")
    if re.search(r"\b(?:нефтян|нефтегаз)", task):
        sectors.add("нефтегаз")
    return {k: c for k, c in companies.items() if c.get("sector") in sectors}


def requests_for(task, companies, model):
    """Простое задание разбираем локально. Сложное передаём GigaChat."""
    if len(companies) == 1:
        key, company = next(iter(companies.items()))
        text = re.sub(alias_pattern(company), " ", pdf.folded(task))
        fillers = "каков каковы какова какие какая сколько у за в на по год года году г покажи компании мсфо".split()
        topic = " ".join(w for w in re.findall(r"[а-яa-z]+", text) if w not in fillers)
        if not topic or re.fullmatch(
            r"(?:(?:оцени )?(?:rsi|sma|macd)|котировки|цена акци[ий]|технический анализ|ставка вкладу)(?: сегодня)?", topic
        ):
            return []
        names = {pdf.folded(name): [name] for name in METRICS}
        names.update({"прибыль": ["Прибыль за год"], "чистая прибыль": ["Прибыль за год"]})
        if company.get("sector") == "нефтегаз":
            names.update({"долговая нагрузка": DEBT, "кредиты и займы": DEBT})
        if topic in names:
            return [Request(company=key, metrics=names[topic])]

    instruction = (
        "Разбери task. Выбери только запрошенные компании по ID из каталога. Не подменяй отсутствующие. "
        "Если годовая отчётность не нужна, верни requests=[] (котировки, RSI, определения, расчёты по "
        "готовым числам, посторонние темы). В смешанном задании оставь только показатели отчётности. "
        "Бери названия из списка по смыслу, для остальных дай краткое название строки без дат. "
        "Для долговой нагрузки промышленной группы нужны обе части кредитов и займов. "
        "Только для явно запрошенной комплексной оценки или обзора укажи overview=true и metrics=[]."
    )
    plan = ask(model, Plan, instruction, {"task": task, "каталог": companies, "показатели": list(METRICS)})
    return plan.requests


def matches_cell(line, raw, header, year):
    """В простой таблице с двумя годовыми колонками исключаем примечание и соседнее значение."""
    cells = re.split(r" {2,}|\t", line)
    if len(cells) == 1:
        return f" {raw} " in f" {line} "
    if len(cells) in (3, 4):
        for title in header:
            columns = re.findall(r"\b20\d\d\b", title)
            if len(columns) == 2 and year in columns and columns[0] != columns[1]:
                return raw == cells[-2:][columns.index(year)]
    return raw in cells


def citation(row, parts, company, path):
    """Принимаем только число, встречающееся рядом с указанной строкой на указанной странице."""
    label = pdf.folded(row.label)
    raw = row.raw_value.strip()
    unit = row.raw_unit.strip()
    value = "-" + raw[1:-1] if raw.startswith("(") and raw.endswith(")") else raw
    if not label or not unit or not re.fullmatch(r"[+−–-]?\d+(?:\s\d{3})*(?:[,.]\d+)?", value):
        return None
    text = parts.get(row.page, "")
    for scale in ("млрд|миллиард", "млн|миллион", "тыс|тысяч", "трлн|триллион"):
        if re.search(scale, pdf.folded(unit)) and not re.search(scale, pdf.folded(text)):
            return None
    lines = text.splitlines()
    for i in pdf.hits(lines, [label]):
        # У строки с переносом числа могут идти после второй части названия.
        end = i if label in pdf.folded(lines[i]) else i + 1
        line = lines[end]
        if not re.search(r"\d", line) and end + 1 < len(lines):
            line = lines[end + 1]
        if matches_cell(line, raw, lines[:9], path.parent.name):
            source = path.relative_to(pdf.ROOT).as_posix()
            return (f"{company['name']}, {path.parent.name} г. {row.label} — {value} {unit}. "
                    f"{company['report_type']}, {source}, с. {row.page}.")
    return None


def process(request, company, model):
    names = [name.strip() for name in request.metrics if name.strip()]
    if not names and request.overview:
        names = COMMON + SECTOR.get(company.get("sector"), [])
    if not names:
        return []
    path = pdf.latest_report(request.company)
    if path is None:
        return []

    queries = {name: METRICS.get(name, [pdf.folded(name)]) for name in names}
    fragments = pdf.search(path, queries)
    available = [name for name, parts in fragments.items() if parts]
    facts = {}
    # Клиент проекта ограничивает длину ответа. Извлекаем до четырёх строк за вызов.
    for i in range(0, len(available), 4):
        batch = available[i:i + 4]
        pages = {}
        for name in batch:
            for page, text in fragments[name].items():
                pages.setdefault(page, []).extend(text.splitlines())
        payload = {
            "компания": company["name"], "год": path.parent.name, "показатели": batch,
            "страницы PDF": {n: "\n".join(dict.fromkeys(lines)) for n, lines in pages.items()},
        }
        try:
            result = ask(model, Extraction, PROMPT, payload)
        except Exception as exc:
            LOG.warning("Не удалось извлечь %s (%s)", batch, type(exc).__name__)
            continue
        if not result:
            continue
        for row in result.rows:
            if row.metric in batch and row.metric not in facts:
                fact = citation(row, fragments[row.metric], company, path)
                if fact:
                    facts[row.metric] = fact
    return [facts[name] for name in available if name in facts]


def data_agent_node(state: State) -> dict:
    task = (state or {}).get("task")
    if not isinstance(task, str) or not any(c.isalpha() for c in task):
        return {"data": []}
    text = pdf.folded(task)
    if re.search(r"\b(?:без (?:использования )?(?:годовой )?отчетности|не используй (?:данные )?(?:мсфо|отчетность))"
                 r"(?=\s*(?:$|[.,;!?]))", text):
        return {"data": []}

    companies = select_companies(text)
    if not companies:
        return {"data": []}
    try:
        model = get_client()
        requests = requests_for(task, companies, model)
    except Exception as exc:
        LOG.warning("Не удалось разобрать задание (%s)", type(exc).__name__)
        return {"data": []}

    data = []
    for request in requests:
        if request.company not in companies:
            print(request.company)
            continue
        try:
            data.extend(process(request, companies[request.company], model))
        except Exception as exc:
            LOG.warning("Не удалось обработать отчёт %s (%s)", request.company, type(exc).__name__)
    print(list(dict.fromkeys(data)))
    return {"data": list(dict.fromkeys(data))}
