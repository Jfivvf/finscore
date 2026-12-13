"""Поиск по отчётам: чанкинг + BM25 без внешних зависимостей. Возвращает куски текста дословно,
поэтому агент данных не может «придумать» цитату. Источники: data/reports/*.txt|md|pdf."""
import math
import re
from collections import Counter
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path

REPORTS_DIR = Path(__file__).resolve().parent.parent / "data" / "reports"
MAX_WORDS = 120
MIN_WORDS = 4
TOP_K = 5
STEM = 4
REL_CUTOFF = 0.35  # отбрасываем куски со score < 35% от лучшего
STOP = set("и в во не что он на я с со как а то все она так его но да ты к у же вы за бы по только ее мне было вот от меня "
           "еще нет о из ему теперь когда даже ну ли если уже или ни быть был него до вас нибудь опять уж вам сказал ведь "
           "там потом себя ничего ей может они тут где есть надо ней для мы тебя их чем была сам чтоб без будто чего раз "
           "тоже себе под будет ж тогда кто этот того потому этого какой совсем ним здесь этом один почти мой тем чтобы "
           "нее какая сейчас были куда зачем всех никогда можно при наконец два об другой хоть после над больше тот через "
           "эти нас про всего них какая много разве три эту моя впрочем хорошо свою этой перед иногда лучше чуть том "
           "нельзя такой им более всегда конечно всю между какие компания компании".split())
TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)?|[а-яёa-z]+", re.I)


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


def split_text(text: str) -> list[str]:
    """Абзацы; слишком длинные режем по предложениям, слишком короткие клеим со следующим."""
    units = []
    for para in re.split(r"\n\s*\n", text):
        para = re.sub(r"\s+", " ", para).strip()
        if not para:
            continue
        if len(para.split()) <= MAX_WORDS:
            units.append(para)
            continue
        cur: list[str] = []
        for sent in re.split(r"(?<=[.!?])\s+", para):
            if cur and len(" ".join(cur + [sent]).split()) > MAX_WORDS:
                units.append(" ".join(cur))
                cur = []
            cur.append(sent)
        if cur:
            units.append(" ".join(cur))
    merged, buf = [], ""
    for u in units:
        buf = f"{buf} {u}".strip()
        if len(buf.split()) >= MIN_WORDS:
            merged.append(buf)
            buf = ""
    if buf:
        merged.append(buf)
    return merged


def read_file(path: Path) -> list[Chunk]:
    if path.suffix.lower() == ".pdf":
        from pypdf import PdfReader  # pip install pypdf
        chunks = []
        for i, page in enumerate(PdfReader(str(path)).pages, 1):
            chunks += [Chunk(t, path.name, i) for t in split_text(page.extract_text() or "")]
        return chunks
    return [Chunk(t, path.name) for t in split_text(path.read_text(encoding="UTF-8"))]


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


def build_index(directory: Path = REPORTS_DIR) -> Bm25Index:
    chunks = []
    for p in sorted(Path(directory).glob("*")):
        if p.suffix.lower() in (".txt", ".md", ".pdf"):
            chunks += read_file(p)
    return Bm25Index(chunks)


@lru_cache(maxsize=4)
def _cached(directory: str, signature: tuple) -> Bm25Index:
    return build_index(Path(directory))


def get_index(directory: Path = REPORTS_DIR) -> Bm25Index:
    sig = tuple((p.name, p.stat().st_mtime_ns) for p in sorted(Path(directory).glob("*")))
    return _cached(str(directory), sig)


def retrieve(query: str, k=TOP_K, directory: Path = REPORTS_DIR):
    return get_index(directory).search(query, k)
