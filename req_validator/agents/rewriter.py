"""Агент 5 — рерайтер: вписывает ответы на вопросы в требование и показывает diff «было / стало».

Без LLM: replace — clause выбранного варианта заменяет span; append — clause дописывается
отдельным предложением. С LLM — модель переписывает текст целиком (llm_agents.llm_rewrite),
а правило-рерайтер остаётся fallback'ом.
"""
from __future__ import annotations

import re
from difflib import SequenceMatcher

from ..schemas import Question


def resolve_answer(q: Question, answer: str | int | None) -> tuple[str, str]:
    """answer: номер варианта (0..n), текст варианта/свой ответ, None → дефолт. Возвращает (label, clause)."""
    if answer is None or answer == "":
        o = q.default
        return (o.label, o.clause) if o else ("", "")
    if isinstance(answer, int) or (isinstance(answer, str) and answer.isdigit()):
        i = int(answer)
        if 0 <= i < len(q.options):
            return q.options[i].label, q.options[i].clause
    s = str(answer).strip()
    for o in q.options:
        if s.lower() in (o.label.lower(), o.clause.lower()):
            return o.label, o.clause
    return s, s  # свой ответ пользователя — вписываем как есть


def _sentence(s: str) -> str:
    s = s.strip()
    if not s:
        return s
    s = s[0].upper() + s[1:]
    return s if s.endswith((".", "!", "?")) else s + "."


def rule_rewrite(text: str, questions: list[Question], answers: dict[str, str | int | None]) -> tuple[str, list[dict]]:
    new = text.strip()
    applied = []
    appends = []
    for q in questions:
        if q.qid not in answers:
            continue
        label, clause = resolve_answer(q, answers[q.qid])
        if not clause:
            applied.append({"qid": q.qid, "question": q.text, "answer": label, "how": "без изменения текста"})
            continue
        target = q.replace_target or q.span
        if q.apply == "replace" and target in new and not clause.endswith("."):
            pos = new.find(target)
            at_start = pos == 0 or new[:pos].rstrip().endswith((".", "!", "?"))
            if at_start and clause:
                clause = clause[0].upper() + clause[1:]
            new = new.replace(target, clause, 1)
            how = "замена цитаты"
        else:
            appends.append(_sentence(clause))
            how = "дополнение"
        applied.append({"qid": q.qid, "question": q.text, "answer": label, "how": how, "clause": clause})
    if appends:
        new = new.rstrip() + " " + " ".join(dict.fromkeys(appends))
    return re.sub(r"\s+", " ", new).strip(), applied


def word_diff_md(before: str, after: str) -> str:
    """Пословный diff в Markdown: ~~удалено~~ **добавлено**."""
    a, b = before.split(), after.split()
    out = []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            out.append(" ".join(a[i1:i2]))
        if op in ("delete", "replace"):
            out.append("~~" + " ".join(a[i1:i2]) + "~~")
        if op in ("insert", "replace"):
            out.append("**" + " ".join(b[j1:j2]) + "**")
    return " ".join(x for x in out if x)


def diff_html(before: str, after: str) -> str:
    import html

    a, b = before.split(), after.split()
    out = []
    for op, i1, i2, j1, j2 in SequenceMatcher(None, a, b, autojunk=False).get_opcodes():
        if op == "equal":
            out.append(html.escape(" ".join(a[i1:i2])))
        if op in ("delete", "replace"):
            out.append(f"<del>{html.escape(' '.join(a[i1:i2]))}</del>")
        if op in ("insert", "replace"):
            out.append(f"<ins>{html.escape(' '.join(b[j1:j2]))}</ins>")
    return " ".join(out)
