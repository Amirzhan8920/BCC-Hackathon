"""Агент 6 — генератор критериев приёмки (Gherkin) и тест-кейсов из исправленного требования.

Без LLM: сценарии строятся из условий («если/при/когда … , …») и предложений-результатов,
граничные значения — из диапазонов и порогов (min−1, min, max, max+1). С LLM — llm_agents.llm_gherkin.
"""
from __future__ import annotations

import re

from ..schemas import AcceptanceCriteria, GherkinScenario, TestCase
from .parser import NUM, parse, to_float

COND_RE = re.compile(r"^(?:если|при|когда|в случае(?: если)?|после)\s+(.+?)(?:,|;|\s—)\s*(.+)$", re.I)
LIMIT_RE = re.compile(rf"(не более|не позднее|не дольше|до|не менее|не ниже|не выше)\s+({NUM})\s*([^\s,.;]+)?", re.I)


def _fmt(x: float) -> str:
    return f"{int(x):,}".replace(",", " ") if float(x).is_integer() else f"{x:g}"


def _feature(text: str) -> str:
    first = re.split(r"[.;:]", text, maxsplit=1)[0]
    return (first[:90] + "…") if len(first) > 90 else first


def rule_acceptance(text: str) -> AcceptanceCriteria:
    p = parse(text)
    scenarios: list[GherkinScenario] = []
    tcs: list[TestCase] = []
    main_then = []
    parts = [x for s in p.sentences for x in re.split(r";\s*(?=(?:если|при|когда|в случае)\b)", s, flags=re.I)]
    for s in parts:
        s = s.strip().rstrip(".")
        m = COND_RE.match(s)
        if m:
            cond, res = m.group(1), m.group(2)
            neg = bool(re.search(r"(не\s|отклон|ошибк|недоступ|превыш|неверн|блокир|отмен)", cond + " " + res, re.I))
            scenarios.append(GherkinScenario(
                name=("Исключение: " if neg else "Условие: ") + cond[:70],
                given=["требование активно в системе"], when=[cond], then=[r.strip() for r in re.split(r",\s*а\s+|;\s*", res) if r.strip()]))
            tcs.append(TestCase(id=f"TC-{len(tcs) + 1:02d}", kind="негативный" if neg else "позитивный",
                                title=cond[:80], steps=[f"Создать условие: {cond}"], expected=res))
        else:
            main_then.append(s)
    if main_then:
        scenarios.insert(0, GherkinScenario(name="Основной сценарий", given=["клиент авторизован, данные корректны"],
                                            when=["выполняется действие из требования"], then=main_then[:4]))
        tcs.insert(0, TestCase(id="TC-00", kind="позитивный", title="Основной сценарий", steps=["Выполнить действие из требования с корректными данными"],
                               expected="; ".join(main_then[:3])))
    # граничные значения
    examples = []
    for a, b, unit in p.ranges:
        u = unit or ""
        step = 1.0
        for v, ok in ((a - step, False), (a, True), (b, True), (b + step, False)):
            examples.append({"значение": f"{_fmt(v)} {u}".strip(), "результат": "принято" if ok else "отклонено"})
    for m in LIMIT_RE.finditer(p.text):
        kind, val, unit = m.group(1).lower(), to_float(m.group(2)), (m.group(3) or "")
        upper = kind in ("не более", "не позднее", "не дольше", "до", "не выше")
        inside, outside = (val, val + 1) if upper else (val, val - 1)
        examples.append({"значение": f"{_fmt(inside)} {unit}".strip(), "результат": "в норме"})
        examples.append({"значение": f"{_fmt(outside)} {unit}".strip(), "результат": "нарушение"})
    if examples:
        scenarios.append(GherkinScenario(name="Граничные значения", given=["клиент авторизован"],
                                         when=["вводится или измеряется <значение>"], then=["результат: <результат>"], examples=examples[:8]))
        for e in examples[:8]:
            tcs.append(TestCase(id=f"TC-{len(tcs) + 1:02d}", kind="граничный", title=f"Граница: {e['значение']}",
                                steps=[f"Задать значение {e['значение']}"], expected=e["результат"]))
    if not p.has_error_handling:
        tcs.append(TestCase(id=f"TC-{len(tcs) + 1:02d}", kind="негативный", title="Отказ смежной системы",
                            steps=["Сымитировать недоступность смежной системы"], expected="Поведение не описано в требовании — уточнить"))
    return AcceptanceCriteria(feature=_feature(p.text), scenarios=scenarios, test_cases=tcs, source="rule")
