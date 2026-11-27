"""Конвейер проверки: чтение → нарезка → правила → LLM по требованиям → LLM по набору → сверка цитат → итог."""
from __future__ import annotations

import datetime as dt
import os
import re
from concurrent.futures import ThreadPoolExecutor
from difflib import SequenceMatcher
import sys
import time
from typing import Callable

from . import criteria, prompts
from .llm import BaseLLM, LLMError
from .loader import load_document
from .models import (
    CriterionVerdict,
    Document,
    Finding,
    Question,
    Report,
    Requirement,
    RequirementCheck,
    RunInfo,
    SetCheck,
    Verdict,
)
from .quotes import QuoteIndex, norm
from .rules import run_rules
from .segmenter import segment_llm, segment_rules, split_service
from .version import agent_version

Log = Callable[[str], None]
SHORT_QUOTE = 12  # цитата короче (после нормализации) привязывается только к требованию-подсказке


def _default_log(msg: str) -> None:
    print(msg, file=sys.stderr, flush=True)


class Locator:
    """Определяет место цитаты в документе: требование, раздел, страница."""

    def __init__(self, doc: Document, reqs: list[Requirement]):
        self.doc = doc
        self.reqs = reqs
        self.index = QuoteIndex(doc)
        self.req_norm = [(r, norm(r.text)) for r in reqs]
        # заголовки с позициями в нормализованном тексте страниц
        self.headings: list[tuple[int, int, str]] = []  # page, pos, name
        for p in doc.pages:
            for m in re.finditer(r"^#{1,6}\s+(.*)$", p.text, re.M):
                name = m.group(1).replace("**", "").strip()
                pos = len(norm(p.text[: m.start()]))
                self.headings.append((p.number, pos, name))

    def owners(self, quote: str) -> list[Requirement]:
        q = norm(quote)
        if len(q) < 3:
            return []
        exact = [r for r, n in self.req_norm if q in n]
        if exact:
            return exact
        # цитата длиннее требования (захватила соседние) — требования, целиком входящие в цитату
        return [r for r, n in self.req_norm if len(n) > 15 and n in q]

    def describe(self, quote: str, hint: list[Requirement] | None = None) -> tuple[bool, str]:
        hit = self.index.find(quote)
        if hit is None:
            return False, ""
        own = self.owners(quote)
        hint = hint or []
        # 1) цитата встречается в нескольких требованиях — берём то, которое проверялось (hint), а не первое по документу
        preferred = [r for r in own if r in hint]
        r = preferred[0] if preferred else (own[0] if own else None)
        # 2) точного вхождения нет (нечёткое совпадение) — hint только если цитата действительно из его текста
        if r is None:
            r = next((h for h in hint if self._fuzzy_in(quote, h)), None)
        if r is not None:
            loc = f"{r.rid} ({r.doc_id}), {r.section}"
            if self.doc.fmt == "pdf" and r.page:
                loc += f", стр. {r.page}"
            return True, loc
        sec = self._section_at(hit.page, quote)
        loc = f"раздел «{sec}»" if sec else "документ"
        if self.doc.fmt == "pdf":
            loc += f", стр. {hit.page}"
        return True, loc

    def _fuzzy_in(self, quote: str, r: Requirement) -> bool:
        from .quotes import _best_window

        return _best_window(norm(quote), norm(r.text)) >= 0.85

    def _section_at(self, page: int, quote: str) -> str:
        text = next((norm(p.text) for p in self.doc.pages if p.number == page), "")
        q = norm(quote)
        pos = text.find(q)
        if pos < 0:  # нечёткое совпадение: ищем по самому длинному куску цитаты
            w = q.split()
            for i in range(max(1, len(w) - 3)):
                chunk = " ".join(w[i:i + 4])
                if len(chunk) >= 8 and (pos := text.find(chunk)) >= 0:
                    break
        best = ""
        for pg, hp, name in self.headings:
            if pg < page or (pg == page and 0 <= hp <= max(pos, 0)):
                best = name
        return best


def _finding_from(d: dict, names: list[str], scope: str, rids: list[str]) -> Finding | None:
    if not isinstance(d, dict):
        return None
    quote = str(d.get("quote") or "").strip().strip("«»\"")
    problem = str(d.get("problem") or "").strip()
    if not quote or not problem:
        return None
    return Finding(
        criterion=criteria.norm_criterion(str(d.get("criterion", "")), names),
        severity=criteria.norm_severity(str(d.get("severity", ""))),
        quote=quote,
        related_quote=str(d.get("related_quote") or "").strip().strip("«»\""),
        problem=problem,
        recommendation=str(d.get("recommendation") or "").strip(),
        question=str(d.get("question") or "").strip(),
        rids=[str(x) for x in (d.get("rids") or rids)],
        scope=scope,
        source="llm",
    )


def _verdicts(items, names: list[str]) -> list[CriterionVerdict]:
    out = []
    for v in items or []:
        if not isinstance(v, dict):
            continue
        st = str(v.get("status", "")).lower()
        status = (
            "нарушение"
            if st.startswith("нар") or st in ("fail", "violation")
            else "неприменимо"
            if st.startswith("непр") or st in ("n/a", "na")
            else "соответствует"
        )
        out.append(CriterionVerdict(criteria.norm_criterion(str(v.get("criterion", "")), names), status, str(v.get("comment", "")).strip()))
    return out


def _dedupe(findings: list[Finding]) -> list[Finding]:
    """Убирает повторы: одна и та же цитата + критерий. Предпочитаем замечание модели, затем более критичное."""
    rank = {s: i for i, s in enumerate(criteria.SEVERITIES)}
    out: list[Finding] = []
    for f in sorted(findings, key=lambda x: (x.source != "llm", rank.get(x.severity, 9))):
        q = norm(f.quote)
        dup = False
        for g in out:
            gq = norm(g.quote)
            same_place = q == gq or (len(q) > 12 and q in gq) or (len(gq) > 12 and gq in q)
            if same_place and (g.criterion == f.criterion or f.source == "rule"):
                dup = True
                break
        if not dup:
            out.append(f)
    return out


def run(
    input_path: str,
    llm: BaseLLM,
    segmenter: str = "auto",
    batch_size: int = 24,
    log: Log = _default_log,
) -> Report:
    t0 = time.time()
    doc = load_document(input_path)
    log(f"[1/6] Прочитан документ «{doc.title}» ({doc.fmt}, страниц: {len(doc.pages)}, символов: {len(doc.text)})")

    # ---- нарезка
    index = QuoteIndex(doc)
    mode = segmenter
    reqs = segment_rules(doc) if segmenter in ("auto", "rules") else []
    if segmenter == "llm" or (segmenter == "auto" and len(reqs) < 3 and llm.available):
        reqs = segment_llm(doc, llm, index)
        mode = "llm"
    else:
        mode = "rules"
    if not reqs:
        raise RuntimeError("Не удалось выделить ни одного требования")
    reqs, service = split_service(reqs)
    log(f"[2/6] Выделено требований: {len(reqs)} (+ не требований — служебные поля, примеры, сведения о документе: {len(service)}; нарезчик: {mode})")

    loc = Locator(doc, reqs + service)
    by_rid = {r.rid: r for r in reqs + service}

    # ---- правила
    rule_findings = run_rules(doc, reqs) + _agent_rule_findings(reqs)
    log(f"[3/6] Правила нашли подсказок: {len(rule_findings)}")

    checks = {r.rid: RequirementCheck(r.rid) for r in reqs}
    set_check = SetCheck()
    rejected: list[Finding] = []
    warnings: list[str] = []

    # ---- проверка каждого требования и набора (запросы к модели идут параллельно)
    def check_batch(bi_batch):
        bi, batch, total = bi_batch
        payload = [
            {"rid": r.rid, "doc_id": r.doc_id, "section": r.section, "text": r.text}
            | ({"table_columns": " | ".join(r.columns)} if r.columns else {})
            for r in batch
        ]
        log(f"[4/6] Проверка требований: пакет {bi}/{total} ({batch[0].rid}…{batch[-1].rid})")
        try:
            return batch, llm.json(prompts.REQ_SYSTEM, prompts.req_user(doc.text, payload))
        except LLMError as e:
            log(f"      ! ошибка модели в пакете {bi}: {e}")
            return batch, None

    def check_set():
        log("[5/6] Проверка набора требований целиком")
        table = [{"rid": r.rid, "doc_id": r.doc_id, "section": r.section, "text": r.short} for r in reqs]
        hints = [f"{f.criterion}: «{f.quote}» — {f.problem}" for f in rule_findings]
        try:
            return llm.json(prompts.SET_SYSTEM, prompts.set_user(doc.text, table, hints))
        except LLMError as e:
            log(f"      ! ошибка модели при проверке набора: {e}")
            return None

    if llm.available:
        checkable = [r for r in reqs if r.kind != "meta"]
        batches = [checkable[i : i + batch_size] for i in range(0, len(checkable), batch_size)]
        workers = max(1, int(os.getenv("LLM_CONCURRENCY", "3") or 3))
        with ThreadPoolExecutor(max_workers=workers) as pool:
            set_future = pool.submit(check_set)
            results = list(pool.map(check_batch, [(i, b, len(batches)) for i, b in enumerate(batches, 1)]))
            set_data = set_future.result()
        failed = 0
        for batch, data in results:
            if data is None:
                failed += 1
                continue
            for c in (data.get("checks", []) if isinstance(data, dict) else []):
                rid = str(c.get("rid", ""))
                if rid not in checks:
                    continue
                checks[rid].verdicts = _verdicts(c.get("verdicts"), criteria.INDIVIDUAL_NAMES)
                for fd in c.get("findings") or []:
                    f = _finding_from(fd, criteria.INDIVIDUAL_NAMES, "requirement", [rid])
                    if f:
                        checks[rid].findings.append(f)
        if failed:
            log(f"      ! не проверено моделью пакетов: {failed} из {len(batches)}")
            warnings.append(f"Модель не ответила на {failed} из {len(batches)} пакетов проверки требований: "
                            "эти требования проверены только правилами.")
        if not isinstance(set_data, dict):
            warnings.append("Проверка набора требований моделью не выполнена: набор проверен только правилами.")
        if isinstance(set_data, dict):
            set_check.verdicts = _verdicts(set_data.get("verdicts"), criteria.SET_NAMES)
            for fd in set_data.get("findings") or []:
                f = _finding_from(fd, criteria.SET_NAMES, "set", [])
                if f:
                    set_check.findings.append(f)
    else:
        if getattr(llm, "no_keys", False):
            warnings.append("Ключи LLM не заданы (DEEPSEEK_API_KEY / GEMINI_API_KEY): отчёт построен только правилами, "
                            "смысловые противоречия и пропущенные сценарии не проверены.")
        log("[4/6] Модель отключена — проверка требований только правилами")
        log("[5/6] Модель отключена — проверка набора только правилами")

    # ---- правила раскладываем по требованиям / набору
    for f in rule_findings:
        if f.scope == "set":
            set_check.findings.append(f)
            continue
        owners = [o for o in ([by_rid[x] for x in f.rids if x in by_rid] or loc.owners(f.quote)) if o.rid in checks]
        if owners:
            f.rids = [o.rid for o in owners[:1]]
            checks[owners[0].rid].findings.append(f)
        else:
            f.scope = "set"
            set_check.findings.append(f)

    # ---- сверка цитат, локации, дедупликация
    def verify(fs: list[Finding], hint_rids: list[str] | None = None) -> list[Finding]:
        kept = []
        for f in fs:
            hint = [by_rid[x] for x in (f.rids or hint_rids or []) if x in by_rid]
            qn = norm(f.quote)
            if len(qn) < SHORT_QUOTE and not any(qn == n for _, n in loc.req_norm):
                # короткая цитата («или», «GET») встречается во многих местах: только требование-подсказка
                if not any(qn in norm(h.text) for h in hint):
                    f.verified = False
                    f.problem += " [отброшено: короткая цитата без однозначного места]"
                    rejected.append(f)
                    continue
                hint = [h for h in hint if qn in norm(h.text)]
                r = hint[0]
                ok, where = True, f"{r.rid} ({r.doc_id}), {r.section}" + (f", стр. {r.page}" if doc.fmt == "pdf" and r.page else "")
            else:
                ok, where = loc.describe(f.quote, hint)
            if not ok:
                f.verified = False
                rejected.append(f)
                continue
            f.verified, f.location = True, where
            if f.related_quote and len(norm(f.related_quote)) >= SHORT_QUOTE:
                ok2, where2 = loc.describe(f.related_quote)
                if ok2:
                    f.related_location = where2
                elif len(f.related_quote) > 12:
                    f.related_quote = ""  # вторая цитата не найдена — не показываем
            if f.scope == "set" and not f.rids:
                f.rids = [r.rid for r in loc.owners(f.quote)[:3]]
            kept.append(f)
        return _dedupe(kept)

    for c in checks.values():
        c.findings = verify(c.findings, [c.rid])
    set_check.findings = verify(set_check.findings)
    # замечания набора, дублирующие замечания по требованиям, не повторяем
    req_quotes = [(norm(f.quote), f.criterion) for c in checks.values() for f in c.findings]
    set_check.findings = [
        f for f in set_check.findings
        if f.source == "llm" or not any(q == norm(f.quote) for q, _ in req_quotes)
    ]

    ordered = [f for c in checks.values() for f in c.findings] + set_check.findings
    for i, f in enumerate(ordered, 1):
        f.fid = f"D-{i:03d}"
    dups = _consolidate(llm, ordered, log) if llm.available else 0
    # перенумерация: дубли ссылаются на новые номера
    remap = {}
    for i, f in enumerate(ordered, 1):
        remap[f.fid] = f"D-{i:03d}"
        f.fid = remap[f.fid]
    for f in ordered:
        if f.duplicate_of:
            f.duplicate_of = remap.get(f.duplicate_of, f.duplicate_of)
    log(f"      Подтверждено замечаний: {len(ordered) - dups} (+ повторов одного дефекта: {dups}); "
        f"отброшено без подтверждённой цитаты: {len(rejected)}")

    # ---- итог
    verdict = _verdict(llm, list(checks.values()), set_check, log)
    log("[6/6] Итог вынесен")

    run_info = RunInfo(
        document_title=doc.title,
        document_path=input_path,
        date=dt.datetime.now().astimezone().strftime("%Y-%m-%d %H:%M %Z").strip(),
        model=llm.model_label,
        provider=llm.provider,
        agent_version=agent_version(),
        segmenter=mode,
        duration_s=round(time.time() - t0, 1),
        llm_calls=llm.calls,
        warnings=warnings,
    )
    rep = Report(run_info, reqs, list(checks.values()), set_check, verdict, rejected, service)
    from .enrich import enrich_questions
    from .postprocess import postprocess

    postprocess(rep)
    enrich_questions(rep)
    return rep


TYPE_TO_CRITERION = {
    "ambiguity": "Однозначность", "incompleteness": "Полнота", "contradiction": "Корректность",
    "untestable": "Проверяемость", "missing_nfr": "Полнота", "missing_edge_cases": "Полнота",
    "inconsistent_terms": "Соответствие", "unrealistic": "Выполнимость",
}
SEV_TO_RU = {"critical": "критичный", "major": "значительный", "minor": "незначительный"}


def _agent_rule_findings(reqs: list[Requirement]) -> list[Finding]:
    """Детекторы пайплайна анализа требований (8 типов + банковский пакет) как дополнительные правила документа."""
    from .agents.domain_bank import detect_bank
    from .agents.parser import parse
    from .agents.questions import question_from_defect
    from .agents.rule_detectors import run_rule_detectors

    out: list[Finding] = []
    for r in reqs:
        if r.kind == "meta":
            continue
        p = parse(r.text)
        ds = [d for d in run_rule_detectors(r.text, (), p) + detect_bank(p) if d.rule_id != "inc.short"]
        for d in ds:
            q = question_from_defect(d, r.text)
            out.append(Finding(
                criterion=TYPE_TO_CRITERION[d.type.value], severity=SEV_TO_RU[d.severity], quote=d.span,
                problem=d.explanation, recommendation=(q.default.clause or q.default.label) if q.default else "",
                question=q.text, rids=[r.rid], source="rule"))
    return out


def _consolidate(llm: BaseLLM, findings: list[Finding], log: Log) -> int:
    """Склеивает замечания об одном и том же дефекте из разных мест. Возвращает число дублей."""
    if len(findings) < 2:
        return 0
    by_id = {f.fid: f for f in findings}
    items = [{"fid": f.fid, "criterion": f.criterion, "where": f.location, "quote": f.quote,
              "problem": f.problem} for f in findings]
    try:
        data = llm.json(prompts.DEDUP_SYSTEM, prompts.dedup_user(items))
    except LLMError as e:
        log(f"      ! склейка повторов пропущена: {e}")
        return 0
    rank = {s: i for i, s in enumerate(criteria.SEVERITIES)}
    taken: set[str] = set()
    n = 0
    for g in (data.get("groups") or []) if isinstance(data, dict) else []:
        ids = [x for x in dict.fromkeys(str(i) for i in g) if x in by_id and x not in taken]
        if len(ids) < 2:
            continue
        # основное — первое из предложенных моделью, но не менее критичное, чем остальные
        best_rank = min(rank[by_id[x].severity] for x in ids)
        primary = next(x for x in ids if rank[by_id[x].severity] == best_rank)
        p = by_id[primary]
        for x in ids:
            taken.add(x)
            if x == primary:
                continue
            d = by_id[x]
            d.duplicate_of = primary
            if d.criterion != p.criterion and d.criterion not in p.also_criteria:
                p.also_criteria.append(d.criterion)  # не теряем «Проверяемость» и т. п. дубля
            if d.location and d.location != p.location and d.location not in p.also:
                p.also.append(d.location)
            n += 1
    return n


def _questions_from_findings(findings: list[Finding]) -> list[Question]:
    """Запасной вариант: вопросы из замечаний, без повторов, критичные первыми."""
    rank = {s: i for i, s in enumerate(criteria.SEVERITIES)}
    out: list[Question] = []
    seen: dict[str, Question] = {}
    for f in sorted(findings, key=lambda x: rank.get(x.severity, 9)):
        if not f.question:
            continue
        key = norm(f.question)
        twin = seen.get(key) or next(
            (q for k, q in seen.items() if SequenceMatcher(None, k, key).ratio() >= 0.6), None
        )
        if twin:
            twin.fids.append(f.fid)
            continue
        q = Question(f"Q-{len(out) + 1:02d}", f.question, "аналитик", [], [f.fid], f.severity)
        seen[key] = q
        out.append(q)
    return out[:25]


def _verdict(llm: BaseLLM, checks: list[RequirementCheck], sc: SetCheck, log: Log) -> Verdict:
    allf = [f for c in checks for f in c.findings if not f.duplicate_of]
    allf += [f for f in sc.findings if not f.duplicate_of]
    crit = [f for f in allf if f.severity == "критичный"]
    ready = "нет" if crit else ("с оговорками" if allf else "да")
    fallback_q = _questions_from_findings(allf)
    fallback = Verdict(
        questions=fallback_q,
        ready=ready,
        rationale=(
            f"Найдено {len(allf)} замечаний, из них критичных: {len(crit)}. "
            + ("Критичные дефекты не позволяют однозначно реализовать и протестировать требования."
               if crit else "Критичных дефектов нет.")
        ),
        fix_first=[f"{f.fid} ({f.location}): {f.problem}" for f in crit[:7]],
    )
    if not llm.available or not allf:
        return fallback
    summary = [
        {"fid": f.fid, "severity": f.severity, "criterion": f.criterion, "where": f.location,
         "quote": f.quote, "problem": f.problem, "question": f.question}
        for f in sorted(allf, key=lambda x: criteria.SEVERITIES.index(x.severity))[:60]
    ]
    try:
        d = llm.json(prompts.VERDICT_SYSTEM, prompts.verdict_user(summary))
        r = str(d.get("ready", ready)).lower()
        r = "нет" if r.startswith("нет") or r == "no" else "да" if r in ("да", "yes") else "с оговорками"
        rationale = str(d.get("rationale") or fallback.rationale)
        if crit and r != "нет":
            r = "нет"  # итог не может быть мягче, чем факты: есть критичные дефекты
            rationale = fallback.rationale
        fix = [str(x) for x in d.get("fix_first") or []] or fallback.fix_first
        known = {f.fid for f in allf}
        qs: list[Question] = []
        for q in d.get("questions") or []:
            if not isinstance(q, dict) or not str(q.get("text", "")).strip():
                continue
            qs.append(Question(
                qid=f"Q-{len(qs) + 1:02d}",
                text=str(q["text"]).strip(),
                to=str(q.get("to") or "аналитик"),
                options=[str(o) for o in q.get("options") or []][:5],
                fids=[x for x in (str(i) for i in q.get("fids") or []) if x in known],
                priority=criteria.norm_severity(str(q.get("priority", ""))),
            ))
        return Verdict(r, rationale, fix, qs or fallback_q)
    except (LLMError, AttributeError) as e:
        log(f"      ! итог по правилам: {e}")
        return fallback
