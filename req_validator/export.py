"""Экспорт анализа требований в Markdown/HTML и расчёт экономии времени аналитика."""
from __future__ import annotations

import html as H
from pathlib import Path

from .agents.critic import group_by_topic
from .config import load_config
from .schemas import TYPE_RU, AnalysisResult, RefineResult

SEV_RU = {"critical": "критичный", "major": "значительный", "minor": "незначительный"}
PRIO_ICON = {"блокер": "🔴", "важно": "🟠", "желательно": "🟡"}


def savings(n_requirements: int, n_ac: int = 0, agent_seconds: float = 0.0, cfg: dict | None = None) -> dict:
    """Сколько часов аналитика экономим. Допущения — config/default.toml [savings]."""
    s = (cfg or load_config()).get("savings", {})
    manual = n_requirements * s.get("manual_minutes_per_requirement", 15) + n_ac * s.get("manual_minutes_per_ac", 10)
    with_agent = n_requirements * s.get("agent_review_minutes_per_requirement", 4) + agent_seconds / 60
    saved_h = max(0.0, (manual - with_agent) / 60)
    return {
        "requirements": n_requirements, "manual_hours": round(manual / 60, 2), "with_agent_hours": round(with_agent / 60, 2),
        "saved_hours": round(saved_h, 2), "saved_kzt": round(saved_h * s.get("analyst_hourly_rate_kzt", 9000)),
        "assumptions": {k: v for k, v in s.items()},
    }


def _md_cell(s: str) -> str:
    return str(s).replace("|", "\\|").replace("\n", " ")


def analysis_md(items: list[tuple[str, AnalysisResult]], refines: dict[str, RefineResult] | None = None, title: str = "Анализ требований") -> str:
    refines = refines or {}
    total_s = sum(a.elapsed_s for _, a in items)
    sv = savings(len(items), sum(1 for r in refines.values() if r.acceptance), total_s)
    L = [f"# {title}", ""]
    L += ["| Требование | Балл 0–100 | Дефекты | Вопросы (блокеры) | Режим |", "|---|---|---|---|---|"]
    for rid, a in items:
        b = sum(q.priority == "блокер" for q in a.questions)
        after = f" → {refines[rid].score_after}" if rid in refines else ""
        L.append(f"| {rid} | {a.score.score} ({a.score.grade}){after} | {len(a.defects)} | {len(a.questions)} ({b}) | {a.mode}{' ⚠ rules' if a.degraded else ''} |")
    L += ["", f"**Экономия времени аналитика:** {sv['saved_hours']} ч (вручную ≈ {sv['manual_hours']} ч, с агентом ≈ {sv['with_agent_hours']} ч; "
          f"≈ {sv['saved_kzt']:,} ₸). Допущения — `config/default.toml` [savings].".replace(",", " "), ""]
    for rid, a in items:
        L += [f"## {rid}", "", f"> {a.text}", "", f"**Качество:** {a.score.score}/100 ({a.score.grade}). "
              + ", ".join(f"{k} {v}" for k, v in a.score.by_characteristic.items()), ""]
        if a.warnings:
            L += [f"⚠ {w}" for w in a.warnings] + [""]
        if a.defects:
            L += ["| Тип | Критичность | Цитата | Пояснение | Источник |", "|---|---|---|---|---|"]
            for d in a.defects:
                rel = f" (↔ {d.related_id}: «{d.related_span}»)" if d.related_id else ""
                L.append(f"| {TYPE_RU[d.type.value]} | {SEV_RU[d.severity]} | «{_md_cell(d.span)}»{_md_cell(rel)} | {_md_cell(d.explanation)} | {d.source} |")
            L.append("")
        else:
            L += ["Дефектов не найдено.", ""]
        if a.questions:
            L += ["**Уточняющие вопросы** (по темам, по убыванию риска):", ""]
            for topic, qs in group_by_topic(a.questions).items():
                L += [f"*{topic}*", ""]
                for q in qs:
                    opts = "; ".join(("**" + o.label + "** (по умолчанию)") if o.is_default else o.label for o in q.options)
                    L += [f"- {PRIO_ICON[q.priority]} **{q.qid}** [{q.priority}, → {q.addressee}] {q.text}",
                          f"  - цитата: «{q.span}» · тип: {', '.join(TYPE_RU[c] for c in q.covers)}",
                          f"  - почему важно: {q.why}", f"  - варианты: {opts}"]
                L.append("")
        if rid in refines:
            r = refines[rid]
            L += ["**Было / стало:**", "", f"- было: {r.before}", f"- стало: {r.after}", f"- diff: {r.diff_md}",
                  f"- балл: {r.score_before} → {r.score_after}", ""]
            if r.remaining_questions:
                L += ["Оставшиеся вопросы: " + "; ".join(q.text for q in r.remaining_questions), ""]
            if r.acceptance:
                L += ["**Критерии приёмки (Gherkin):**", "", "```gherkin", r.acceptance.gherkin().rstrip(), "```", ""]
                if r.acceptance.test_cases:
                    L += ["| ID | Тип | Проверка | Ожидаемый результат |", "|---|---|---|---|"]
                    L += [f"| {t.id} | {t.kind} | {_md_cell(t.title)} | {_md_cell(t.expected)} |" for t in r.acceptance.test_cases]
                    L.append("")
    return "\n".join(L)


def to_html(md: str, title: str = "Анализ требований") -> str:
    import markdown as mdlib

    body = mdlib.markdown(md, extensions=["tables", "fenced_code"])
    return (f"<!doctype html><html lang='ru'><meta charset='utf-8'><meta name='viewport' content='width=device-width,initial-scale=1'>"
            f"<title>{H.escape(title)}</title><style>body{{font-family:system-ui,sans-serif;max-width:1100px;margin:2em auto;padding:0 16px;line-height:1.5}}"
            "table{border-collapse:collapse;display:block;overflow-x:auto}td,th{border:1px solid #ccc;padding:4px 8px;vertical-align:top}"
            "blockquote{color:#444;border-left:3px solid #ccc;margin-left:0;padding-left:1em}del{background:#fdd}ins{background:#dfd}"
            "pre{background:#f6f6f6;padding:1em;overflow-x:auto}</style>" + body + "</html>")


def write(md: str, path: str) -> str:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(to_html(md) if p.suffix.lower() in (".html", ".htm") else md, encoding="utf-8")
    return str(p)
