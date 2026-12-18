"""Чтение одного годового PDF и поиск строк с контекстом таблицы."""
import hashlib
import json
import logging
import os
import re
from pathlib import Path
from tempfile import NamedTemporaryFile

import math
import pymupdf
from collections import Counter
from dataclasses import dataclass

ROOT = Path(__file__).resolve().parents[1]
REPORTS = ROOT / "reports"
CACHE = ROOT / ".cache" / "pdf_reports" / pymupdf.VersionBind
LOG = logging.getLogger(__name__)
STOP = set("и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было вот от меня "
           "еще нет о из ему теперь когда даже ну ли если уже или ни быть был него до вас нибудь опять уж вам сказал ведь "
           "там потом себя ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз "
           "тоже себе под будет ж тогда кто этот того потому этого какой совсем ним здесь этом один почти мой тем чтобы "
           "нее какая сейчас были куда зачем всех никогда можно при наконец два об другой хоть после над больше тот через "
           "эти нас про всего них какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том "
           "нельзя такой им более всегда конечно всю между какие компания компании".split())
TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)?|[а-яёa-z]+", re.I)
REL_CUTOFF = 0.35  # отбрасываем куски со score < 35% от лучшего
STEM = 4
TOP_K = 5


def folded(text):
    return " ".join(text.lower().replace("ё", "е").split())


def catalog():
    companies = {}
    for path in sorted(REPORTS.glob("*/company.json")):
        try:
            company = json.loads(path.read_text(encoding="utf-8"))
            key = path.parent.name
            company.setdefault("report_type", "Годовой отчёт")
            aliases = [key, company["name"], *company.get("aliases", [])]
            company["aliases"] = [folded(a) for a in aliases if isinstance(a, str) and a.strip()]
            companies[key] = company
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            LOG.warning("Не удалось прочитать %s", path)
    return companies


def latest_report(key):
    """В каждой папке года лежит один годовой отчёт."""
    for folder in sorted((REPORTS / key).iterdir(), reverse=True):
        if not folder.is_dir() or not re.fullmatch(r"\d{4}", folder.name) or int(folder.name) < 2025:
            continue
        files = [p for p in folder.iterdir() if p.is_file() and p.suffix.lower() == ".pdf"]
        if len(files) > 1:
            raise ValueError(f"В {folder} нужен один годовой PDF")
        if files:
            return files[0]
    return None


def read_page(page):
    text = page.get_text("text", sort=True)
    # У скана иногда есть текстовый колонтитул, а сама таблица — картинка.
    scan = any((pymupdf.Rect(img["bbox"]) & page.rect).get_area() > page.rect.get_area() / 2
               for img in page.get_image_info())
    if scan and len(re.findall(r"\d+", text)) < 6:
        folder = Path(pymupdf.get_tessdata(os.getenv("TESSDATA_PREFIX")))
        if not all((folder / f"{lang}.traineddata").exists() for lang in ("rus", "eng")):
            raise RuntimeError("Для OCR нужны языковые данные Tesseract rus и eng")
        tp = page.get_textpage_ocr(language="rus+eng", dpi=300, full=True, tessdata=str(folder))
        text = page.get_text("text", textpage=tp, sort=True)
    return [re.sub(r" {2,}", "  ", line.strip()) for line in text.splitlines() if line.strip()]


def read_report(path):
    """Один кэш на диске. При замене содержимого PDF меняется имя файла кэша."""
    raw = path.read_bytes()
    cache = CACHE / (hashlib.sha256(raw).hexdigest() + ".json")
    try:
        return json.loads(cache.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass

    pages = []
    complete = True
    with pymupdf.open(stream=raw, filetype="pdf") as doc:
        for page in doc:
            try:
                lines = read_page(page)
            except (OSError, RuntimeError, ValueError, TypeError) as exc:
                LOG.warning("%s, с. %s — %s", path.name, page.number + 1, exc)
                lines = page.get_text("text", sort=True).splitlines()
                complete = False
            if "содержание" in folded(" ".join(lines[:5])) or any("...." in s for s in lines[:12]):
                lines = []  # Сохраняем физическую нумерацию страниц PDF.
            pages.append(lines)

    if complete:
        try:
            CACHE.mkdir(parents=True, exist_ok=True)
            with NamedTemporaryFile("w", dir=CACHE, delete=False, encoding="utf-8") as tmp:
                json.dump(pages, tmp, ensure_ascii=False)
            Path(tmp.name).replace(cache)
        except OSError:
            LOG.warning("Не удалось записать кэш %s", cache)
    return pages


def hits(lines, terms):
    """Название показателя может продолжаться на следующей строке."""
    rows = [folded(line) for line in lines] + [""]
    for i, current in enumerate(rows[:-1]):
        pair = current + " " + rows[i + 1]
        if any(t in current or (t in pair and t not in rows[i + 1]) for t in terms):
            yield i


def snippet(lines, positions):
    # Шапка содержит годы и единицы, соседние строки — значения и уточнения.
    indices = set(range(min(9, len(lines))))
    for i in positions:
        indices.update(range(max(0, i - 2), min(len(lines), i + 4)))
    return "\n".join(lines[i] for i in sorted(indices))


def find_rows(pages, terms):
    parts = {}
    for number, lines in enumerate(pages, 1):
        positions = [i for i in hits(lines, terms) if re.search(r"\d", " ".join(lines[i:i + 3]))]
        if positions:
            parts[number] = snippet(lines, positions[:5])
        if len(parts) == 2:
            break
    return parts


@dataclass(frozen=True)
class Chunk:
    text: str
    source: str
    page: int | None = None


def tokens(text: str) -> list[str]:
    out = []
    for t in TOKEN_RE.findall(text.lower().replace("ё", "е")):
        if t in STOP:
            continue
        out.append(t if t[0].isdigit() else t[:STEM])  # грубый «стемминг» для русского: первые 4 буквы
    return out


class Bm25Index:
    def __init__(self, chunks: list[Chunk], k1=1.5, b=0.75):
        self.chunks, self.k1, self.b = chunks, k1, b
        self.tf = [Counter(tokens(c.text)) for c in chunks]
        self.len = [sum(tf.values()) for tf in self.tf]
        self.avg = (sum(self.len) / len(self.len)) if chunks else 0
        df = Counter(t for tf in self.tf for t in tf)
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - d + 0.5) / (d + 0.5)) for t, d in df.items()}

    def search(self, query: str, k=TOP_K, rel_cutoff=REL_CUTOFF) -> list[tuple[float, Chunk]]:
        q = set(tokens(query))
        scored = []
        for i, tf in enumerate(self.tf):
            s = sum(self.idf[t] * tf[t] * (self.k1 + 1) /
                    (tf[t] + self.k1 * (1 - self.b + self.b * self.len[i] / (self.avg or 1)))
                    for t in q if t in tf)
            if s > 0:
                scored.append((s, self.chunks[i]))
        scored.sort(key=lambda x: -x[0])
        if not scored:
            return []
        top = scored[0][0]
        return [x for x in scored[:k] if x[0] >= rel_cutoff * top]


def search(path, queries):
    """BM25 нужен только для показателей без прямого совпадения в этом PDF."""
    pages = read_report(path)
    found = {name: find_rows(pages, terms) for name, terms in queries.items()}
    missing = [name for name, parts in found.items() if not parts]
    if not missing:
        return found

    chunks = []
    for number, lines in enumerate(pages, 1):
        for start in range(0, len(lines), 5):
            text = "\n".join(lines[max(0, start - 1):start + 7])
            if re.search(r"\d", text):
                chunks.append(Chunk(text=text, source=path.name, page=number))
    index = Bm25Index(chunks)
    for name in missing:
        for _, chunk in index.search(name, k=3):
            header = "\n".join(pages[chunk.page - 1][:9])
            found[name].setdefault(chunk.page, header)
            found[name][chunk.page] += "\n" + chunk.text
    return found
