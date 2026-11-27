"""Оркестратор пайплайна анализа одного требования.

    parser → детекторы (правила + банковский пакет + LLM) → критик (дефекты)
           → генератор вопросов (LLM + шаблоны) → критик (вопросы: галлюцинации, дубли, лимит, риск)
           → скоринг 0–100
    refine(ответы) → рерайтер → повторная проверка → diff «было/стало» + оставшиеся вопросы + AC (Gherkin)

Режимы: rules (без LLM), llm (LLM-детектор без правил-дефектов, правила — только подсказки),
hybrid (правила + противоречия от LLM + LLM-находки типов, подтверждённых правилами; прочие гипотезы LLM — в rejected). Если LLM недоступна — degraded → rules.
"""
from __future__ import annotations

import time
from typing import Optional

from ..config import load_config
from ..providers import StructuredLLM
from ..schemas import AnalysisResult, Defect, Question, RefineResult, Usage
from . import llm_agents
from .acceptance import rule_acceptance
from .critic import review_questions, span_in, verify_defects
from .domain_bank import detect_bank
from .parser import parse
from .questions import questions_from_defects
from .rewriter import resolve_answer, rule_rewrite, word_diff_md
from .rule_detectors import run_rule_detectors
from .scoring import score


class Pipeline:
    def __init__(self, llm: Optional[StructuredLLM] = None, mode: str | None = None, cfg: dict | None = None):
        self.cfg = cfg or load_config()
        pc = self.cfg.get("pipeline", {})
        self.mode = mode or pc.get("mode", "hybrid")
        self.domain = pc.get("domain", "bank")
        self.use_llm_critic = bool(pc.get("llm_critic", True))
        if self.mode == "rules":
            self.llm = None
        else:
            self.llm = llm if llm is not None else StructuredLLM.from_config(cfg=self.cfg)

    # ------------------------------------------------------------------ analyze
    def analyze(self, text: str, context: list[tuple[str, str]] | None = None, domain: str = "") -> AnalysisResult:
        t0 = time.time()
        context = context or []
        usage = Usage()
        res = AnalysisResult(text=text, domain=domain, mode=self.mode, usage=usage)
        p = parse(text)

        # 1. детекторы-правила (всегда: результат или подсказки для LLM)
        rule_defects = run_rule_detectors(text, context, p)
        if self.domain == "bank":
            rule_defects += detect_bank(p)
            if any(d.rule_id != "inc.short" for d in rule_defects):
                rule_defects = [d for d in rule_defects if d.rule_id != "inc.short"]

        llm_ok = self.llm is not None and self.llm.available
        llm_defects: list[Defect] | None = None
        if llm_ok:
            llm_defects = llm_agents.llm_detect(self.llm, text, context, rule_defects, usage)
        if self.mode != "rules" and llm_defects is None:
            res.degraded = True
            res.warnings.append("LLM недоступна или вернула невалидный ответ — дефекты найдены только правилами."
                                if llm_ok else "LLM не настроена (нет ключа) — работают только правила.")

        if self.mode == "rules" or llm_defects is None:
            candidates = rule_defects
        elif self.mode == "llm":
            candidates = llm_defects
        else:
            # hybrid (политика выбрана по eval на dev, см. eval/results.md): модель добавляет то, в чём она
            # сильнее правил, — противоречия (в т. ч. с соседними требованиями) — и уточняет типы, которые
            # подтвердили правила. Прочие гипотезы модели (на чистых требованиях она «находит» дефекты в 90%
            # случаев) не считаются дефектами и показываются как неподтверждённые.
            rule_types = {d.type.value for d in rule_defects}
            accepted, hypotheses = [], []
            for d in llm_defects:
                (accepted if d.type.value == "contradiction" or d.type.value in rule_types else hypotheses).append(d)
            for d in hypotheses:
                d.explanation = (d.explanation + " [гипотеза LLM, не подтверждена правилами]").strip()
            res.rejected += hypotheses
            candidates = accepted + [d for d in rule_defects if d.key not in {x.key for x in accepted}]

        # 2. критик дефектов: дословная цитата, источник противоречия
        ctx = dict(context)
        defects, rejected = verify_defects(candidates, text, ctx)
        res.rejected += rejected

        # 3. вопросы: LLM пишет, шаблоны страхуют дефекты без вопроса
        questions: list[Question] = []
        if llm_ok and llm_defects is not None and defects:
            lq = llm_agents.llm_questions(self.llm, text, defects, self.domain, usage)
            if lq is None:
                res.warnings.append("LLM не сформулировала вопросы — использованы шаблоны.")
            questions += lq or []
        covered = {(q.defect_type.value, q.span) for q in questions}
        questions += [q for q in questions_from_defects(defects, text) if (q.defect_type.value, q.span) not in covered]

        # 4. LLM-критик (опционально) — снимает придирки и пустые вопросы
        if llm_ok and llm_defects is not None and self.use_llm_critic and (defects or questions):
            verdict = llm_agents.llm_critic(self.llm, text, defects, questions, usage)
            if verdict is not None:
                drop_d = {v.index for v in verdict.defects if not v.keep}
                # правило с высокой точностью критик LLM не снимает: только LLM-дефекты
                for i in sorted(drop_d, reverse=True):
                    if 0 <= i < len(defects) and defects[i].source == "llm":
                        d = defects.pop(i)
                        d.explanation += " [снято LLM-критиком]"
                        res.rejected.append(d)
                drop_q = {v.index: v.reason for v in verdict.questions if not v.keep}
                kept_q = []
                for i, q in enumerate(questions):
                    if i in drop_q:
                        res.dropped_questions.append({"text": q.text, "span": q.span, "reason": "LLM-критик: " + drop_q[i]})
                    else:
                        kept_q.append(q)
                questions = kept_q
        # вопросы, чьи дефекты сняты, тоже убираем
        alive = {(d.type.value, d.span) for d in defects}
        questions = [q for q in questions if (q.defect_type.value, q.span) in alive or q.source == "llm" and span_in(q.span, text)]

        # 5. детерминированный критик вопросов: привязка, общие, дубли, лимит, риск
        res.questions, dropped = review_questions(questions, text, self.cfg)
        res.dropped_questions += dropped
        res.defects = defects
        res.score = score(text, defects, p, self.cfg)
        res.elapsed_s = round(time.time() - t0, 3)
        return res

    # ------------------------------------------------------------------ refine
    def refine(self, analysis: AnalysisResult, answers: dict[str, str | int | None],
               context: list[tuple[str, str]] | None = None, with_ac: bool = True) -> RefineResult:
        """Ответы → новый текст → повторная проверка → diff и оставшиеся вопросы."""
        usage = analysis.usage
        new_text, applied = rule_rewrite(analysis.text, analysis.questions, answers)
        if self.llm is not None and self.llm.available and applied:
            qa = []
            for q in analysis.questions:
                if q.qid in answers:
                    label, clause = resolve_answer(q, answers[q.qid])
                    qa.append({"question": q.text, "answer": label, "clause": clause})
            rw = llm_agents.llm_rewrite(self.llm, analysis.text, qa, usage)
            if rw is not None and len(rw.text) > 0.5 * len(analysis.text):
                new_text = rw.text
        after = self.analyze(new_text, context, analysis.domain)
        answered_keys = {(q.defect_type.value, " ".join(q.span.lower().split())) for q in analysis.questions if q.qid in answers}
        answered_spans = {q.span.lower() for q in analysis.questions if q.qid in answers}
        remaining = [q for q in after.questions
                     if (q.defect_type.value, " ".join(q.span.lower().split())) not in answered_keys
                     and q.span.lower() not in answered_spans]
        ac = None
        if with_ac:
            if self.llm is not None and self.llm.available:
                ac = llm_agents.llm_gherkin(self.llm, new_text, usage)
            ac = ac or rule_acceptance(new_text)
        return RefineResult(
            before=analysis.text, after=new_text, diff_md=word_diff_md(analysis.text, new_text), answered=applied,
            analysis_after=after, score_before=analysis.score.score if analysis.score else 0,
            score_after=after.score.score if after.score else 0, remaining_questions=remaining, acceptance=ac,
        )

    def acceptance(self, text: str):
        if self.llm is not None and self.llm.available:
            ac = llm_agents.llm_gherkin(self.llm, text)
            if ac is not None:
                return ac
        return rule_acceptance(text)
