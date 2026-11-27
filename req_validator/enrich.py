"""Обогащение уточняющих вопросов документного отчёта до структуры пайплайна анализа:
тема, «почему важно», приоритет (блокер/важно/желательно), цитата, тип дефекта, вариант по умолчанию,
сортировка по риску. Детерминированно, без LLM: на найденные дефекты (и 20/20 самопроверки) не влияет.
"""
from __future__ import annotations

import re

from .agents.questions import TYPE_WHY
from .models import Finding, Question, Report
from .schemas import TYPE_RU

CRIT_TO_TYPE = {
    "Однозначность": "ambiguity", "Понятность": "ambiguity",
    "Полнота": "incompleteness", "Полнота набора": "incompleteness",
    "Непротиворечивость": "contradiction", "Корректность": "contradiction",
    "Проверяемость": "untestable", "Возможность валидации": "untestable",
    "Выполнимость": "unrealistic", "Выполнимость набора": "unrealistic",
    "Соответствие": "inconsistent_terms",
}
TOPICS = [
    ("API", r"(http|\bget\b|post|put|код\w* ответ|\b[245]0\d\b|метод|json|swagger|url|amount|enabled|string|integer)"),
    ("безопасность и ПДн", r"(безопасн|персональн|пдн|сесси|авториз|чуж\w+ карт|цифры карты|маскир)"),
    ("время и SLA", r"(минут|секунд|sla|перцентил|задержк|в течение)"),
    ("данные и единицы", r"(тиын|тенге|единиц|хран|пол[еяй]\b|сущност|формат)"),
    ("ошибки и исключения", r"(возврат|выключ|отключ|enabled=0|ошибк|повторн|дубл|дедуплик|неактивн|валют|kzt)"),
    ("бизнес-правила", r"(push|порог|месяц|расход|уведомлен)"),
    ("процесс", r"(верси|тестир|согласов|чек-лист|откат|prod|gitlab)"),
]
PRIO = {"критичный": "блокер", "значительный": "важно", "незначительный": "желательно"}
SEV_W = {"критичный": 3, "значительный": 2, "незначительный": 1}
TO_MAP = {"разработчик API": "архитектор", "бизнес-заказчик": "бизнес"}


def defect_type(f: Finding) -> str:
    text = (f.problem + " " + f.recommendation).lower()
    if re.search(r"(не описан\w* (сценари|поведени)|не определен\w* поведени|пропущен\w* сценари|граничн|возврат|выключ)", text):
        return "missing_edge_cases"
    if re.search(r"(безопасн|персональн|откат|доступност|нефункциональн)", text):
        return "missing_nfr"
    if re.search(r"(единиц|тиын|термин|тип\w* (пол|данн)|string|integer)", text):
        return "inconsistent_terms"
    return CRIT_TO_TYPE.get(f.criterion, "incompleteness")


def _stems(s: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[а-яёa-z0-9=]{3,}", s.lower())}


def _pick_default(options: list[str], recommendation: str) -> str:
    """Дефолт — вариант, ближе всего совпадающий с рекомендацией «как исправить» из находок; «другое/уточнить» — никогда."""
    if not options:
        return ""
    rec = _stems(recommendation)
    cands = [o for o in options if not re.search(r"(другое|иное|уточнить)", o, re.I)] or options
    best = max(cands, key=lambda o: (len(_stems(o) & rec), -cands.index(o)))
    return best


LOC_KINDS = [("functional", "Функциональные требования"), ("acceptance", "Критерии приемки"), ("acceptance", "Критерии приёмки")]


def enrich_questions(rep: Report) -> None:
    by_fid = {f.fid: f for f in rep.all_findings(True)}
    kinds = {r.rid: r.kind for r in rep.requirements}
    for q in rep.verdict.questions:
        fs = [by_fid[x] for x in q.fids if x in by_fid]
        types = list(dict.fromkeys(defect_type(f) for f in fs)) or ["incompleteness"]
        q.defect_types = types
        q.quote = fs[0].quote if fs else ""
        q.priority_label = PRIO.get(q.priority, "важно")
        q.to = TO_MAP.get(q.to, q.to)
        q.why = TYPE_WHY[types[0]]  # риск для бизнеса/разработки, а не пересказ проблемы
        low = (q.text + " " + q.quote).lower()
        q.topic = next((name for name, pat in TOPICS if re.search(pat, low)), "прочее")
        # противоречия между функциональными требованиями и критериями приёмки — это бизнес-правила
        own_kinds = {kinds.get(r) for f in fs for r in f.rids} | {k for f in fs for k, w in LOC_KINDS if w in f.location + f.related_location}
        if "contradiction" in types and own_kinds & {"functional", "acceptance"}:
            q.topic = "бизнес-правила"
        q.default = _pick_default(q.options, " ".join(f.recommendation for f in fs))
    risk = lambda q: (-SEV_W.get(q.priority, 1) * (1 + 0.25 * (len(q.fids) - 1)))  # noqa: E731
    rep.verdict.questions.sort(key=risk)
    for i, q in enumerate(rep.verdict.questions, 1):
        q.qid = f"Q-{i:02d}"


def type_label(types: list[str]) -> str:
    return ", ".join(TYPE_RU.get(t, t) for t in types)
