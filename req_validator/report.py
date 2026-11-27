"""Запись отчёта: Markdown (основной) и JSON (машиночитаемый, рядом)."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from . import criteria
from .models import Finding, Report

ICON = {"соответствует": "✅", "нарушение": "❌", "неприменимо": "—"}
SEV_ICON = {"критичный": "🔴", "значительный": "🟠", "незначительный": "🟡"}
CRIT_GROUPS = [
    ("Непроверяемые формулировки", {"Проверяемость", "Возможность валидации"}),
    ("Противоречия", {"Непротиворечивость", "Корректность"}),
    ("Неполные формулировки и пропуски", {"Полнота", "Полнота набора"}),
]


def _c(s: str) -> str:
    """Ячейка Markdown-таблицы."""
    return " ".join(str(s).split()).replace("|", "\\|") or "—"


def _q(s: str, limit: int = 220) -> str:
    s = " ".join(s.replace("**", "").split())  # markdown-разметку исходника в цитате не показываем
    return s if len(s) <= limit else s[: limit - 1] + "…"


def _finding_md(f: Finding) -> list[str]:
    if f.duplicate_of:
        return [f"- **{f.fid}** — тот же дефект, что **{f.duplicate_of}**: «{_q(f.quote, 120)}» ({f.location})"]
    src = "правило" if f.source == "rule" else "LLM"
    out = [
        f"- **{f.fid}** {SEV_ICON.get(f.severity, '')} *{f.severity}* · **{f.criterion}** "
        f"({criteria.REF.get(f.criterion, '—')}) · источник: {src}",
        f"  - Где: {f.location}",
        f"  - Цитата: «{_q(f.quote)}»",
    ]
    if f.related_quote:
        rel = f" ({f.related_location})" if f.related_location else ""
        out.append(f"  - Связанное место{rel}: «{_q(f.related_quote)}»")
    if f.also:
        more = f" и ещё {len(f.also) - 5}" if len(f.also) > 5 else ""
        out.append(f"  - Проявляется также: {'; '.join(f.also[:5])}{more}")
    if f.also_criteria:
        out.append(f"  - Нарушает также: {', '.join(f.also_criteria)}")
    out.append(f"  - Проблема: {f.problem}")
    if f.recommendation:
        out.append(f"  - Как исправить: {f.recommendation}")
    if f.question:
        out.append(f"  - Вопрос аналитику: {f.question}")
    return out


def _service_summary(rep: Report) -> str:
    c = Counter(s.kind or "служебное поле" for s in rep.service)
    return ", ".join(f"{k} — {v}" for k, v in c.items())


def _findings_block(fs: list[Finding]) -> list[str]:
    """Замечания без строк-дублей: повторы одного дефекта сворачиваются в одну строку."""
    out: list[str] = []
    for f in fs:
        if not f.duplicate_of:
            out += _finding_md(f)
    dups = [f for f in fs if f.duplicate_of]
    if dups:
        out.append("- Повторы уже описанных дефектов: " + ", ".join(f"{f.fid} → {f.duplicate_of}" for f in dups))
    if out:
        out.append("")
    return out


def _quality_rows(rep: Report) -> list[str]:
    """Таксономия дефектов и средний балл качества 0–100 (ISO 29148)."""
    from .agents.scoring import score
    from .enrich import defect_type, type_label
    from .schemas import Defect

    sev = {"критичный": "critical", "значительный": "major", "незначительный": "minor"}
    types = Counter(defect_type(f) for f in rep.all_findings())
    scores = []
    for c, req in zip(rep.checks, rep.requirements):
        if req.kind == "meta":
            continue
        ds = [Defect(type=defect_type(f), span=f.quote[:400] or "—", severity=sev.get(f.severity, "major"), source="rule")
              for f in c.findings if not f.duplicate_of and len(f.quote) >= 2]
        scores.append(score(req.text, ds).score)
    rows = [f"| По типам дефектов | {_c('; '.join(f'{type_label([t])}: {n}' for t, n in types.most_common()))} |"]
    if scores:
        rows.append(f"| Средний балл качества требований (0–100, ISO 29148) | {round(sum(scores) / len(scores))}; "
                    f"≥ 85 (хорошие): {sum(x >= 85 for x in scores)} из {len(scores)} |")
    return rows


def render_markdown(rep: Report) -> str:
    r = rep.run
    allf = rep.all_findings()
    sev = Counter(f.severity for f in allf)
    L: list[str] = []
    L += [f"# Отчёт о проверке требований", "", f"**Документ:** {r.document_title}", ""]

    if r.warnings:
        L += ["> ⚠️ **Неполный прогон.** " + " ".join(r.warnings) + " Повторите прогон, когда модель будет доступна.", ""]
    L += ["## 1. Паспорт прогона", "", "| Поле | Значение |", "|---|---|"]
    L += [
        f"| Документ | {_c(r.document_title)} |",
        f"| Файл на входе | `{_c(Path(r.document_path).name)}` |",
        f"| Дата прогона | {_c(r.date)} |",
        f"| Модель | {_c(r.model)} (провайдер: {_c(r.provider)}) |",
        f"| Версия агента | {_c(r.agent_version)} |",
        *([f"| Отчёт перерендерен | {_c(r.rendered_by)} из report.json этого прогона (находки не менялись) |"] if r.rendered_by else []),
        f"| Нарезка требований | {_c(r.segmenter)} |",
        f"| Обращений к модели (все попытки, включая повторы) | {r.llm_calls} |",
        f"| Длительность | {r.duration_s} с |",
        "| Критерии | ISO/IEC/IEEE 29148:2018 п. 5.2.5, 5.2.6; IEEE Std 830-1998 п. 4.3 |",
        "",
    ]

    L += [
        "## 2. Как агент нарезал требования",
        "",
        "Если в документе у требования нет номера, агент присваивает свой и указывает место (раздел, абзац, строка таблицы).",
        "",
        "| ID в отчёте | ID в документе | Раздел | Краткая формулировка (цитата) |",
        "|---|---|---|---|",
    ]
    for q in rep.requirements:
        L.append(f"| {q.rid} | {_c(q.doc_id)} | {_c(q.section)} | {_c(q.short)} |")
    L.append("")
    if rep.service:
        L += ["Не считаются требованиями и по критериям не проверяются (цитаты из них всё равно привязываются к месту):", ""]
        groups: dict[str, list] = {}
        for s_ in rep.service:
            groups.setdefault(s_.kind or "служебное поле", []).append(s_)
        for kind, items in groups.items():
            L.append(f"- *{kind}*: " + "; ".join(f"{x.rid} «{_c(_q(x.text.split('|', 1)[0].strip().replace(chr(10), ' '), 40))}»" for x in items))
        L.append("")

    L += ["## 3. Проверка каждого требования", ""]
    L += ["Обозначения: ✅ соответствует, ❌ нарушение, — неприменимо.", ""]
    for q, c in zip(rep.requirements, rep.checks):
        n = len([f for f in c.findings if not f.duplicate_of])
        badge = "замечаний нет" if n == 0 else f"замечаний: {n}"
        L += [f"### {q.rid} · {q.doc_id} · {q.section}", "", f"> {_q(q.text, 600)}", "", f"*{badge}*", ""]
        if c.verdicts:
            row = " · ".join(f"{ICON.get(v.status, '?')} {v.criterion}" for v in c.verdicts)
            L += [row, ""]
            bad = [v for v in c.verdicts if v.status == "нарушение" and v.comment]
            for v in bad:
                L.append(f"- *{v.criterion}*: {v.comment}")
            if bad:
                L.append("")
        L += _findings_block(c.findings)

    L += ["## 4. Проверка всего набора требований", ""]
    if rep.set_check.verdicts:
        L += ["| Критерий | Оценка | Комментарий |", "|---|---|---|"]
        for v in rep.set_check.verdicts:
            L.append(f"| {v.criterion} ({criteria.REF.get(v.criterion, '—')}) | {ICON.get(v.status, '?')} {v.status} | {_c(v.comment)} |")
        L.append("")
    if rep.set_check.findings:
        L += _findings_block(rep.set_check.findings)
    else:
        L += ["Замечаний к набору нет.", ""]

    L += ["## 5. Сводка", ""]
    with_defects = sum(1 for c in rep.checks if any(not f.duplicate_of for f in c.findings))
    L += [
        "| Показатель | Значение |",
        "|---|---|",
        f"| Требований выделено | {len(rep.requirements)}" + (f" (не требования: {_service_summary(rep)})" if rep.service else "") + " |",
        f"| Требований с замечаниями | {with_defects} |",
        f"| Нарушений всего | {len(allf)} |",
        f"| 🔴 критичных | {sev.get('критичный', 0)} |",
        f"| 🟠 значительных | {sev.get('значительный', 0)} |",
        f"| 🟡 незначительных | {sev.get('незначительный', 0)} |",
        f"| Замечаний к набору в целом | {len([f for f in rep.set_check.findings if not f.duplicate_of])} |",
        f"| Повторы одного дефекта в других местах (склеены) | {len(rep.all_findings(True)) - len(allf)} |",
        *_quality_rows(rep),
        f"| Отброшено (цитата не найдена в документе) | {len(rep.rejected)} |",
        "",
    ]
    by_crit = Counter(c for f in allf for c in f.all_criteria)
    if by_crit:
        L += ["**По критериям:** " + ", ".join(f"{k} — {v}" for k, v in by_crit.most_common()), ""]
    L += ["### Критичные дефекты", ""]
    crit = [f for f in allf if f.severity == "критичный"]
    major = [f for f in allf if f.severity == "значительный"]
    if not crit:
        L += ["Критичных дефектов не найдено.", ""]

    def group_of(f: Finding) -> str:
        # основная группа — по основному критерию, иначе по критерию склеенного дубля
        for title, names in CRIT_GROUPS:
            if f.criterion in names:
                return title
        for title, names in CRIT_GROUPS:
            if set(f.also_criteria) & names:
                return title
        return "Прочие критичные"

    def line(f: Finding) -> str:
        also = [c for c in f.all_criteria[1:]]
        tail = f" (также: {', '.join(a.lower() for a in also)})" if also else ""
        return f"- {f.fid} — {f.location}: «{_q(f.quote, 120)}» — {_q(f.problem, 260)}{tail}"

    for title, _names in CRIT_GROUPS:  # три группы из ТЗ выводятся всегда
        grp = [f for f in crit if group_of(f) == title]
        L += [f"**{title}**", ""]
        if grp:
            L += [line(f) for f in grp]
        else:
            mj = [f.fid for f in major if group_of(f) == title]
            L.append("- критичных нет; значительные: " + (", ".join(mj) if mj else "нет"))
        L.append("")
    rest = [f for f in crit if group_of(f) == "Прочие критичные"]
    if rest:
        L += ["**Прочие критичные**", ""] + [line(f) for f in rest] + [""]

    v = rep.verdict
    L += [
        "## 6. Уточняющие вопросы к аналитику и заказчику",
        "",
        "Ответы на эти вопросы снимают найденные дефекты. Вопросы упорядочены по важности: сначала то, "
        "без чего нельзя начинать разработку.",
        "",
    ]
    if v.questions:
        from .enrich import type_label

        prio_icon = {"блокер": "🔴", "важно": "🟠", "желательно": "🟡"}
        n_block = sum(q.priority_label == "блокер" for q in v.questions)
        L += [f"Всего вопросов: {len(v.questions)}, из них блокеров: {n_block}. У каждого вопроса — цитата и тип дефекта, "
              "почему он важен, адресат, приоритет и варианты ответа (**жирным** — предлагаемый по умолчанию). "
              "Вопросы сгруппированы по темам, внутри темы — по убыванию риска.", ""]
        topics: dict[str, list] = {}
        for q in v.questions:
            topics.setdefault(q.topic or "прочее", []).append(q)
        for topic, qs in topics.items():
            L += [f"### {topic[0].upper() + topic[1:]}", "",
                  "| № | Приоритет | Вопрос | Почему важно | Кому | Тип дефекта · цитата | Варианты ответа | Закрывает |",
                  "|---|---|---|---|---|---|---|---|"]
            for q in qs:
                opts = " / ".join(f"**{o}**" if o == q.default else o for o in q.options) if q.options else "—"
                pl = q.priority_label or q.priority
                L.append(
                    f"| {q.qid} | {prio_icon.get(pl, '')} {pl} | {_c(q.text)} | {_c(_q(q.why, 200))} | {_c(q.to)} | "
                    f"{_c(type_label(q.defect_types))} · «{_c(_q(q.quote, 90))}» | {_c(opts)} | "
                    f"{_c(', '.join(q.fids)) if q.fids else '—'} |"
                )
            L.append("")
    else:
        L += ["Вопросов нет.", ""]
    L += ["## 7. Итог", ""]
    L += [f"**Можно ли начинать разработку и тестирование: {v.ready.upper()}.**", "", v.rationale, ""]
    if v.fix_first:
        L += ["**Что исправить в первую очередь:**", ""]
        L += [f"{i}. {x}" for i, x in enumerate(v.fix_first, 1)]
        L.append("")

    if rep.rejected:
        L += [
            "## Приложение. Отброшенные замечания",
            "",
            "Модель предложила эти замечания, но их цитаты не найдены в документе, поэтому в выводы они не вошли.",
            "",
        ]
        for f in rep.rejected:
            L.append(f"- {f.criterion}: «{_q(f.quote, 120)}» — {_q(f.problem, 200)}")
        L.append("")
    L += ["---", "*Отчёт сформирован автоматически агентом проверки требований.*", ""]
    return "\n".join(L)


def write_report(rep: Report, path: str) -> list[str]:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    written = []
    if p.suffix.lower() == ".json":
        p.write_text(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
        return [str(p)]
    md = render_markdown(rep)
    if p.suffix.lower() in (".html", ".htm"):
        import markdown as mdlib

        body = mdlib.markdown(md, extensions=["tables"])
        p.write_text(
            "<!doctype html><meta charset='utf-8'><title>Отчёт о проверке требований</title>"
            "<style>body{font-family:sans-serif;max-width:1100px;margin:2em auto;padding:0 1em;line-height:1.5}"
            "table{border-collapse:collapse}td,th{border:1px solid #ccc;padding:4px 8px;vertical-align:top}"
            "blockquote{color:#444;border-left:3px solid #ccc;margin-left:0;padding-left:1em}</style>" + body,
            encoding="utf-8",
        )
    else:
        p.write_text(md, encoding="utf-8")
    written.append(str(p))
    j = p.with_suffix(".json")
    j.write_text(json.dumps(rep.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8")
    written.append(str(j))
    return written
