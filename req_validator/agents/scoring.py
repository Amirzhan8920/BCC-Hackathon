"""Скоринг качества требования 0–100 по характеристикам ISO/IEC/IEEE 29148 п. 5.2.5 (+ INVEST: Independent, Testable).

Детерминированный: одинаковые дефекты → одинаковый балл, поэтому «до/после» сравнимы.
Каждая характеристика начинается со 100 и теряет баллы за дефекты своего типа (штраф по критичности)
и за отсутствие структурных сигналов (актор, условие, измеримость, обработка ошибок).
"""
from __future__ import annotations

from ..config import load_config
from ..schemas import Defect, QualityScore
from .parser import Parsed, parse

TYPE_TO_CHAR = {
    "ambiguity": "Однозначность",
    "incompleteness": "Полнота",
    "missing_edge_cases": "Полнота",
    "missing_nfr": "Полнота",
    "contradiction": "Непротиворечивость",
    "untestable": "Проверяемость",
    "unrealistic": "Выполнимость",
    "inconsistent_terms": "Соответствие",
}


def score(text: str, defects: list[Defect], parsed: Parsed | None = None, cfg: dict | None = None) -> QualityScore:
    cfg = cfg or load_config()
    sc = cfg.get("scoring", {})
    pen = sc.get("penalty", {"critical": 30, "major": 15, "minor": 6})
    weights: dict[str, float] = sc.get("weights", {})
    p = parsed or parse(text)
    chars = {k: 100 for k in weights}
    notes = []
    for d in defects:
        c = TYPE_TO_CHAR.get(d.type.value, "Полнота")
        chars[c] = chars.get(c, 100) - int(pen.get(d.severity, 15))
        if d.type.value == "contradiction" and d.related_id:
            chars["Независимость"] = chars.get("Независимость", 100) - 10
        if d.rule_id == "inc.reference":
            chars["Независимость"] = chars.get("Независимость", 100) - 15
    signals = {
        "актор": p.has_actor,
        "условие": p.has_condition,
        "измеримый критерий": p.has_measurable,
        "обработка ошибок": p.has_error_handling,
        "единичность": len(p.sentences) <= 3 and p.words <= 70,
    }
    if not p.has_actor:
        chars["Однозначность"] -= 10
        notes.append("Нет явного актора (кто выполняет действие).")
    if not p.has_measurable:
        chars["Проверяемость"] -= 20
        notes.append("Нет измеримого значения (число, единица, порог).")
    if not p.has_condition:
        chars["Полнота"] -= 5
        notes.append("Нет условия срабатывания (если/при/когда).")
    if not p.has_error_handling:
        chars["Полнота"] -= 5
        notes.append("Не описана реакция на ошибку.")
    if not signals["единичность"]:
        chars["Единичность"] -= 25
        notes.append("Требование склеивает несколько: разбейте на отдельные.")
    chars = {k: max(0, min(100, v)) for k, v in chars.items()}
    total_w = sum(weights.values()) or 1
    total = round(sum(chars[k] * w for k, w in weights.items()) / total_w)
    caps = sc.get("cap", {})
    for sev in ("critical", "major", "minor"):
        if any(d.severity == sev for d in defects) and sev in caps:
            total = min(total, int(caps[sev]))
            notes.insert(0, f"Потолок {caps[sev]}: есть дефект уровня {sev}.")
            break
    grade = "A" if total >= 85 else "B" if total >= 70 else "C" if total >= 55 else "D" if total >= 40 else "E"
    return QualityScore(score=total, grade=grade, by_characteristic=chars, signals=signals, notes=notes)
