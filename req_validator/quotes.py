"""Сверка цитат с исходным документом — защита отчёта от выдуманных формулировок."""
from __future__ import annotations

import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from typing import Optional

from .models import Document

_TRANS = str.maketrans(
    {
        "ё": "е",
        "«": '"',
        "»": '"',
        "“": '"',
        "”": '"',
        "„": '"',
        "’": "'",
        "‘": "'",
        "—": "-",
        "–": "-",
        "‑": "-",
        "−": "-",
        "`": "",
        "*": "",
        "|": " ",
        " ": " ",
    }
)


def norm(s: str) -> str:
    s = s.lower().translate(_TRANS)
    s = re.sub(r"(?<=\d) (?=\d{3}\b)", "", s)  # 1 000 -> 1000
    s = re.sub(r"\s+", " ", s)
    return s.strip(" .;:,")


@dataclass
class Hit:
    text: str  # фрагмент исходника
    page: int
    score: float


class QuoteIndex:
    def __init__(self, doc: Document):
        self.pages = [(p.number, norm(p.text), p.text) for p in doc.pages]
        # цитата может переходить через границу страниц
        self.joined = None
        if len(doc.pages) > 1:
            self.joined = norm(" ".join(p.text for p in doc.pages))
            self.offsets = []
            acc = 0
            for num, n, _ in self.pages:
                self.offsets.append((acc, num))
                acc += len(n) + 1

    def find(self, quote: str, min_score: float = 0.85) -> Optional[Hit]:
        q = norm(quote)
        if len(q) < 3:
            return None
        for num, n, _raw in self.pages:
            if q in n:
                return Hit(quote.strip(), num, 1.0)
        if self.joined and q in self.joined:
            pos = self.joined.find(q)
            page = max((num for off, num in self.offsets if off <= pos), default=1)
            return Hit(quote.strip(), page, 1.0)
        # цитата могла быть склеена через «…» — проверяем куски
        if "..." in quote or "…" in quote:
            parts = [p for p in re.split(r"\.\.\.|…", quote) if len(norm(p)) >= 6]
            if parts and all(self.find(p, min_score) for p in parts):
                h = self.find(parts[0], min_score)
                return Hit(quote.strip(), h.page, 0.95)
        best: Optional[Hit] = None
        for num, n, _raw in self.pages:
            sc = _best_window(q, n)
            if sc >= min_score and (best is None or sc > best.score):
                best = Hit(quote.strip(), num, sc)
        return best


def _best_window(q: str, text: str) -> float:
    if not text:
        return 0.0
    L = len(q)
    if L > len(text):
        return SequenceMatcher(None, q, text).ratio()
    sm = SequenceMatcher(None, autojunk=False)
    sm.set_seq2(q)
    best = 0.0
    # якоря: позиции, где встречаются первые слова цитаты
    words = q.split()
    anchors = set()
    for w in words[:3] + words[-3:]:
        if len(w) < 3:
            continue
        for m in re.finditer(re.escape(w), text):
            anchors.add(max(0, m.start() - L))
    if not anchors:
        return 0.0
    for a in sorted(anchors)[:400]:
        window = text[a : a + 2 * L + 10]
        sm.set_seq1(window)
        blocks = sm.get_matching_blocks()
        # учитываем только совпадения от 4 символов: случайные совпадения букв не в счёт
        matched = sum(b.size for b in blocks if b.size >= 4)
        best = max(best, matched / L)
        if best >= 0.99:
            break
    return min(best, 1.0)
