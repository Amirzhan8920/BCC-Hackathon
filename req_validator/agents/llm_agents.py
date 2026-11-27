"""LLM-агенты пайплайна. Каждый возвращает объект pydantic-схемы или None (→ fallback на правила).

Промпты — prompts/*.md; JSON строго по схеме (providers.StructuredLLM).
"""
from __future__ import annotations

import json

from ..config import load_config, prompt
from ..providers import StructuredLLM
from ..schemas import (
    AcceptanceCriteria,
    Defect,
    LLMCritic,
    LLMDefects,
    LLMJudge,
    LLMQuestions,
    LLMRewrite,
    Question,
    Usage,
)


def _system(task: str) -> str:
    return prompt("system") + "\n\n" + prompt(task)


def _ctx_block(context: list[tuple[str, str]]) -> str:
    if not context:
        return "КОНТЕКСТ: нет других требований."
    return "КОНТЕКСТ (другие требования документа):\n" + "\n".join(f"- [{cid}] {t}" for cid, t in context)


def llm_detect(llm: StructuredLLM, text: str, context: list[tuple[str, str]], hints: list[Defect],
               usage: Usage | None = None) -> list[Defect] | None:
    h = "\n".join(f"- {d.type.value}: «{d.span}» — {d.explanation}" for d in hints) or "- нет"
    user = f"ТРЕБОВАНИЕ:\n<<<\n{text}\n>>>\n\n{_ctx_block(context)}\n\nПОДСКАЗКИ ПРАВИЛ:\n{h}"
    res = llm.call(_system("detector"), user, LLMDefects, usage)
    if res is None:
        return None
    for d in res.defects:
        d.source = "llm"
    return res.defects


def llm_questions(llm: StructuredLLM, text: str, defects: list[Defect], domain: str = "bank",
                  usage: Usage | None = None) -> list[Question] | None:
    cfg = load_config()
    sysp = _system("questions").replace("{max_questions}", str(cfg["pipeline"].get("max_questions", 7)))
    sysp = sysp.replace("{domain_block}", prompt("domain_bank") if domain == "bank" else "")
    items = [{"i": i, "type": d.type.value, "span": d.span, "severity": d.severity, "explanation": d.explanation}
             for i, d in enumerate(defects)]
    user = f"ТРЕБОВАНИЕ:\n<<<\n{text}\n>>>\n\nДЕФЕКТЫ:\n{json.dumps(items, ensure_ascii=False, indent=1)}"
    res = llm.call(sysp, user, LLMQuestions, usage)
    if res is None:
        return None
    sev = {d.span: d.severity for d in defects}
    for q in res.questions:
        q.source = "llm"
        q.severity = sev.get(q.span, {"блокер": "critical", "важно": "major", "желательно": "minor"}[q.priority])
        q.covers = [q.defect_type.value]
    return res.questions


def llm_critic(llm: StructuredLLM, text: str, defects: list[Defect], questions: list[Question],
               usage: Usage | None = None) -> LLMCritic | None:
    payload = {
        "defects": [{"index": i, "type": d.type.value, "span": d.span, "explanation": d.explanation} for i, d in enumerate(defects)],
        "questions": [{"index": i, "text": q.text, "span": q.span} for i, q in enumerate(questions)],
    }
    user = f"ТРЕБОВАНИЕ:\n<<<\n{text}\n>>>\n\n{json.dumps(payload, ensure_ascii=False, indent=1)}"
    return llm.call(_system("critic"), user, LLMCritic, usage)


def llm_rewrite(llm: StructuredLLM, text: str, qa: list[dict], usage: Usage | None = None) -> LLMRewrite | None:
    user = (f"ТРЕБОВАНИЕ:\n<<<\n{text}\n>>>\n\nОТВЕТЫ НА ВОПРОСЫ:\n"
            + "\n".join(f"- {x['question']} → {x['answer']}" + (f" (формулировка: {x['clause']})" if x.get("clause") else "") for x in qa))
    return llm.call(_system("rewriter"), user, LLMRewrite, usage)


def llm_gherkin(llm: StructuredLLM, text: str, usage: Usage | None = None) -> AcceptanceCriteria | None:
    res = llm.call(_system("gherkin"), f"ТРЕБОВАНИЕ:\n<<<\n{text}\n>>>", AcceptanceCriteria, usage)
    if res is not None:
        res.source = "llm"
    return res


def llm_judge(llm: StructuredLLM, text: str, expected: list[str], questions: list[Question],
              usage: Usage | None = None) -> LLMJudge | None:
    payload = {"expected_questions": expected, "agent_questions": [{"index": i, "text": q.text, "span": q.span} for i, q in enumerate(questions)]}
    user = f"ТРЕБОВАНИЕ:\n<<<\n{text}\n>>>\n\n{json.dumps(payload, ensure_ascii=False, indent=1)}"
    return llm.call(prompt("judge"), user, LLMJudge, usage)
