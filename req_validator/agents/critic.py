"""Агент 4 — критик/верификатор.

Детерминированная часть (работает всегда):
* дефект без дословного span в тексте — галлюцинация → rejected;
* вопрос без span в тексте, общий («уточните требование»), слишком короткий/длинный → отброшен с причиной;
* дубли: один span или похожий текст → склейка (covers объединяются, приоритет — максимальный);
* ровно один дефолтный вариант ответа, 2–3 варианта;
* риск = критичность × тип × домен; сортировка по приоритету и риску; лимит max_questions.
LLM-часть (опционально, llm_agents.llm_critic) дополнительно снимает «придирки» и пустые вопросы.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from ..quotes import norm
from ..schemas import PRIORITY_RANK, SEVERITY_RANK, AnswerOption, Defect, Question

SEV_W = {"critical": 3.0, "major": 2.0, "minor": 1.0}
TYPE_W = {"contradiction": 1.3, "unrealistic": 1.1, "missing_nfr": 1.2, "untestable": 1.1, "incompleteness": 1.1,
          "ambiguity": 1.0, "missing_edge_cases": 1.0, "inconsistent_terms": 0.8}
TOPIC_W = {"безопасность и ПДн": 1.3, "AML/KYC": 1.3, "лимиты": 1.15, "API": 1.05}


def span_in(span: str, text: str) -> bool:
    s, t = norm(span), norm(text)
    if len(s) < 2:
        return False
    if s in t:
        return True
    # допускаем мелкие расхождения (кавычки, ё/е, пробелы) для длинных цитат
    if len(s) >= 20:
        sm = SequenceMatcher(None, s, t, autojunk=False)
        m = sm.find_longest_match(0, len(s), 0, len(t))
        return m.size >= 0.85 * len(s)
    return False


def verify_defects(defects: list[Defect], text: str, context: dict[str, str] | None = None) -> tuple[list[Defect], list[Defect]]:
    kept, rejected = [], []
    seen = set()
    for d in defects:
        if not span_in(d.span, text):
            d.explanation = (d.explanation + " [отброшено критиком: цитаты нет в тексте]").strip()
            rejected.append(d)
            continue
        if d.related_span and context:
            src = context.get(d.related_id or "", "") or " ".join(context.values())
            if not span_in(d.related_span, src):
                d.related_span = None
        if d.type.value == "contradiction" and d.source == "llm" and d.related_id and context is not None \
                and d.related_id not in context and not d.related_span:
            d.explanation += " [отброшено критиком: требование-источник противоречия не найдено]"
            rejected.append(d)
            continue
        d.verified = True
        if d.key in seen:
            continue
        seen.add(d.key)
        kept.append(d)
    return kept, rejected


def _similar(a: str, b: str) -> float:
    return SequenceMatcher(None, norm(a), norm(b)).ratio()


def _fix_options(q: Question) -> None:
    opts = [o for o in q.options if o.label.strip()][:3]
    if not opts:
        opts = [AnswerOption(label="аналитик дополняет формулировку", is_default=True)]
    if len(opts) == 1:
        opts.append(AnswerOption(label="оставить как есть (риск принят бизнесом)", clause=""))
    defaults = [o for o in opts if o.is_default]
    for o in opts:
        o.is_default = False
    (defaults[0] if defaults else opts[0]).is_default = True
    q.options = opts


def review_questions(questions: list[Question], text: str, cfg: dict) -> tuple[list[Question], list[dict]]:
    cc = cfg.get("critic", {})
    min_len, max_len = int(cc.get("min_question_len", 25)), int(cc.get("max_question_len", 320))
    generic = [re.compile(p, re.I) for p in cc.get("generic_patterns", [])]
    dup_thr = float(cc.get("dup_threshold", 0.62))
    max_q = int(cfg.get("pipeline", {}).get("max_questions", 7))
    dropped: list[dict] = []
    kept: list[Question] = []
    for q in questions:
        reason = None
        if not span_in(q.span, text):
            reason = "нет привязки: цитаты нет в тексте"
        elif len(q.text) < min_len:
            reason = "слишком общий: короткий вопрос"
        elif len(q.text) > max_len:
            reason = "слишком длинный: несколько вопросов в одном"
        elif any(g.search(q.text) for g in generic):
            reason = "общий вопрос без предмета"
        if reason:
            dropped.append({"text": q.text, "span": q.span, "reason": reason})
            continue
        if not q.covers:
            q.covers = [q.defect_type.value]
        _fix_options(q)
        # дубль: тот же span (с пересечением) или похожий текст вопроса
        twin = next((k for k in kept if norm(k.span) == norm(q.span)
                     or (k.defect_type == q.defect_type and len(norm(q.span)) > 8
                         and (norm(q.span) in norm(k.span) or norm(k.span) in norm(q.span)))
                     or (_overlap(k.span, q.span) and k.topic == q.topic)
                     or _similar(k.text, q.text) >= dup_thr), None)
        if twin:
            better, worse = (q, twin) if _rank(q) < _rank(twin) else (twin, q)
            better.covers = sorted(set(better.covers) | set(worse.covers))
            if PRIORITY_RANK[worse.priority] < PRIORITY_RANK[better.priority]:
                better.priority = worse.priority
            if better is q:
                kept[kept.index(twin)] = q
            dropped.append({"text": worse.text, "span": worse.span, "reason": f"дубль вопроса «{better.text[:60]}…» — склеен"})
            continue
        kept.append(q)
    for q in kept:
        q.risk = round(SEV_W[q.severity] * TYPE_W.get(q.defect_type.value, 1.0) * TOPIC_W.get(q.topic, 1.0)
                       * (1 + 0.15 * (len(q.covers) - 1)), 3)
    kept.sort(key=lambda q: (PRIORITY_RANK[q.priority], -q.risk))
    for q in kept[max_q:]:
        dropped.append({"text": q.text, "span": q.span, "reason": f"за пределом лимита {max_q} вопросов (низкий риск)"})
    kept = kept[:max_q]
    for i, q in enumerate(kept, 1):
        q.qid = f"Q{i}"
    return kept, dropped


def _overlap(a: str, b: str) -> bool:
    x, y = norm(a), norm(b)
    return len(x) > 3 and len(y) > 3 and (x in y or y in x)


def _rank(q: Question) -> tuple:
    # LLM-вопрос предпочтительнее шаблона, затем более критичный, затем с вариантами-формулировками
    return (q.source != "llm", SEVERITY_RANK[q.severity], -sum(bool(o.clause) for o in q.options))


def group_by_topic(questions: list[Question]) -> dict[str, list[Question]]:
    out: dict[str, list[Question]] = {}
    for q in questions:
        out.setdefault(q.topic, []).append(q)
    return out
