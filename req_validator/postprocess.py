"""Постобработка находок после сверки цитат и склейки повторов (общая для прогона и перерендера).

* Непроверяемость нефункционального требования или критерия приёмки — критичный дефект (ТЗ относит
  непроверяемые формулировки к критичным; criteria.CRITICAL_CRITERIA). Учитываются и критерии склеенных дублей.
* Замечание, проявляющееся во множестве мест (например, «нет идентификаторов»), — дефект набора, а не требования.
"""
from __future__ import annotations

from . import criteria
from .models import Report

ESCALATE_KINDS = {"nonfunctional", "acceptance"}
WIDESPREAD = 10


def postprocess(rep: Report) -> None:
    kinds = {r.rid: r.kind for r in rep.requirements}
    for c in rep.checks:
        for f in c.findings:
            if f.duplicate_of:
                continue
            if ("Проверяемость" in criteria.CRITICAL_CRITERIA and "Проверяемость" in f.all_criteria
                    and kinds.get(c.rid) in ESCALATE_KINDS):
                f.severity = "критичный"
    for f in rep.set_check.findings:
        if (not f.duplicate_of and "Проверяемость" in f.all_criteria
                and any(kinds.get(x) in ESCALATE_KINDS for x in f.rids)):
            f.severity = "критичный"
    # повсеместные замечания — на уровень набора
    for c in rep.checks:
        move = [f for f in c.findings if not f.duplicate_of and len(f.also) > WIDESPREAD]
        for f in move:
            c.findings.remove(f)
            f.scope = "set"
            rep.set_check.findings.append(f)
