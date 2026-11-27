"""Перерендер отчёта из report.json прогона текущей версией рендера (без новых запросов к модели).

    python -m req_validator.rerender submission/report.json submission/report.md

Находки, цитаты и вердикт берутся из JSON как есть; обновляются только оформление, обогащение
вопросов (enrich.py) и сводные показатели. В паспорт добавляется строка «Отчёт перерендерен».
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

from .enrich import enrich_questions
from .models import (CriterionVerdict, Finding, Question, Report, Requirement, RequirementCheck, RunInfo, SetCheck,
                     Verdict)
from .report import write_report
from .version import agent_version


def _f(d: dict) -> Finding:
    return Finding(**d)


def load_report(path: str) -> Report:
    d = json.loads(Path(path).read_text(encoding="utf-8"))
    run = RunInfo(**d["run"])
    reqs = [Requirement(**r) for r in d["requirements"]]
    checks = [RequirementCheck(c["rid"], [CriterionVerdict(**v) for v in c["verdicts"]], [_f(f) for f in c["findings"]]) for c in d["checks"]]
    sc = SetCheck([CriterionVerdict(**v) for v in d["set_check"]["verdicts"]], [_f(f) for f in d["set_check"]["findings"]])
    v = d["verdict"]
    verdict = Verdict(v["ready"], v["rationale"], v.get("fix_first", []), [Question(**q) for q in v.get("questions", [])])
    rep = Report(run, reqs, checks, sc, verdict, [_f(f) for f in d.get("rejected", [])])
    # служебные поля шаблона — не требования (номера R-xx прогона сохраняем, чтобы ссылки D-/Q- не поехали)
    from .segmenter import is_service, non_requirement

    keep = [(r, c) for r, c in zip(rep.requirements, rep.checks) if not is_service(r)]
    for r, c in zip(rep.requirements, rep.checks):
        if is_service(r):
            r.kind = non_requirement(r)
            rep.service.append(r)
            rep.set_check.findings += c.findings
    rep.requirements, rep.checks = [r for r, _ in keep], [c for _, c in keep]
    # отчёты v0.1 не хранили критерии склеенных дублей — восстанавливаем
    by = {f.fid: f for f in rep.all_findings(True)}
    for f in rep.all_findings(True):
        p = by.get(f.duplicate_of)
        if p and f.criterion != p.criterion and f.criterion not in p.also_criteria:
            p.also_criteria.append(f.criterion)
    return rep


def main(argv=None) -> int:
    a = argv or sys.argv[1:]
    if len(a) != 2:
        print(__doc__)
        return 2
    rep = load_report(a[0])
    from .postprocess import postprocess

    postprocess(rep)
    enrich_questions(rep)
    rep.run.rendered_by = agent_version()
    for f in write_report(rep, a[1]):
        print("Отчёт:", f)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
