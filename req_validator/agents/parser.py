"""Агент 1 — парсер: разбирает текст требования на признаки для детекторов, скоринга и AC.

Детерминированный, без LLM.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

NUM = r"\d[\d\s  ]*(?:[.,]\d+)?"
UNIT_RE = re.compile(
    rf"(?P<num>{NUM})\s*(?P<unit>₸|тенге|тиын\w*|%|мс|миллисекунд\w*|секунд\w*|сек\b|с\b|минут\w*|мин\b|час\w*|"
    r"дн\w*|дней|сут\w*|месяц\w*|лет|год\w*|раз\w*|запрос\w*|символ\w*|USD|EUR|KZT)",
    re.I,
)
RANGE_RE = re.compile(rf"(?:от\s+)?(?P<a>{NUM})\s*(?:₸\s*)?(?:до|–|—|-)\s*(?P<b>{NUM})\s*(?P<unit>₸|тенге|%|символ\w*)?", re.I)
ACTOR_RE = re.compile(
    r"\b(клиент\w*|пользовател\w*|держател\w*|заёмщик\w*|заемщик\w*|оператор\w*|систем\w*|сервис\w*|приложени\w*|"
    r"банк\w*|метод\w*|api|процессинг\w*|юзер\w*|комплаенс\w*|антифрод\w*)\b",
    re.I,
)
CONDITION_RE = re.compile(r"\b(если|при|когда|в случае|после|до|только|кроме|иначе|пока)\b", re.I)
PERCENTILE_RE = re.compile(r"(\d{2}(?:[.,]\d+)?\s*%|перцентил\w*|процентил\w*|\bp9\d\b|случаев|запросов в секунду|rps)", re.I)
ERROR_RE = re.compile(r"(ошибк\w*|отклон\w*|недоступ\w*|не удал\w*|сбо[йе]\w*|отказ\w*|недостаточно|превыш\w*|код\w* \d{2,3}|причин\w*)", re.I)


@dataclass
class Parsed:
    text: str
    sentences: list[str]
    numbers: list[tuple[str, str]] = field(default_factory=list)  # (число, единица)
    ranges: list[tuple[float, float, str]] = field(default_factory=list)
    actors: list[str] = field(default_factory=list)
    has_condition: bool = False
    has_measurable: bool = False
    has_percentile: bool = False
    has_error_handling: bool = False
    words: int = 0

    @property
    def has_actor(self) -> bool:
        return bool(self.actors)


def to_float(s: str) -> float:
    return float(re.sub(r"[\s  ]", "", s).replace(",", "."))


def split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?;])\s+(?=[A-ZА-ЯЁ«\"(])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def parse(text: str) -> Parsed:
    t = " ".join(text.split())
    p = Parsed(text=t, sentences=split_sentences(t))
    p.numbers = [(m.group("num").strip(), m.group("unit")) for m in UNIT_RE.finditer(t)]
    for m in RANGE_RE.finditer(t):
        try:
            a, b = to_float(m.group("a")), to_float(m.group("b"))
        except ValueError:
            continue
        if a < b:
            p.ranges.append((a, b, m.group("unit") or ""))
    p.actors = [m.group(1).lower() for m in ACTOR_RE.finditer(t)]
    p.has_condition = bool(CONDITION_RE.search(t))
    p.has_measurable = bool(p.numbers)
    p.has_percentile = bool(PERCENTILE_RE.search(t))
    p.has_error_handling = bool(ERROR_RE.search(t))
    p.words = len(re.findall(r"\w+", t))
    return p
