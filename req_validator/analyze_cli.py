"""CLI анализа отдельных требований с интерактивным циклом уточнения.

    python -m req_validator.analyze_cli "Система должна быстро блокировать карту."
    python -m req_validator.analyze_cli -f reqs.txt -o reports/analysis.html       # по одному требованию на строку
    python -m req_validator.analyze_cli "…" --interactive                            # ответить на вопросы → diff, AC
    python -m req_validator.analyze_cli "…" --mode rules                             # без LLM

В интерактивном режиме: Enter — вариант по умолчанию, цифра — номер варианта, текст — свой ответ, «-» — пропустить.
"""
from __future__ import annotations

import argparse
import sys

from dotenv import load_dotenv

from .agents.pipeline import Pipeline
from .export import analysis_md, write
from .schemas import TYPE_RU


def _print_analysis(a) -> None:
    print(f"\nБалл качества: {a.score.score}/100 ({a.score.grade}); режим: {a.mode}{' (LLM недоступна → правила)' if a.degraded else ''}")
    for d in a.defects:
        print(f"  • [{TYPE_RU[d.type.value]}, {d.severity}] «{d.span}» — {d.explanation}")
    for q in a.questions:
        print(f"\n  {q.qid} [{q.priority} → {q.addressee}, {q.topic}] {q.text}\n     почему: {q.why}")
        for i, o in enumerate(q.options):
            print(f"     {i}) {o.label}{'  ← по умолчанию' if o.is_default else ''}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="python -m req_validator.analyze_cli")
    ap.add_argument("text", nargs="*", help="текст требования")
    ap.add_argument("-f", "--file", help="файл: одно требование на строку")
    ap.add_argument("-o", "--out", help="отчёт .md или .html")
    ap.add_argument("--mode", choices=["rules", "llm", "hybrid"])
    ap.add_argument("-i", "--interactive", action="store_true")
    ap.add_argument("--defaults", action="store_true", help="ответить на все вопросы вариантами по умолчанию (демо цикла)")
    a = ap.parse_args(argv)
    load_dotenv()
    texts = [" ".join(a.text)] if a.text else []
    if a.file:
        texts += [x.strip() for x in open(a.file, encoding="utf-8") if x.strip()]
    if not texts:
        ap.error("нужен текст требования или -f файл")
    pl = Pipeline(mode=a.mode)
    items, refines = [], {}
    for i, t in enumerate(texts, 1):
        rid = f"R-{i:02d}"
        ctx = [(f"R-{j:02d}", x) for j, x in enumerate(texts, 1) if j != i]
        an = pl.analyze(t, ctx)
        items.append((rid, an))
        print(f"\n=== {rid}: {t}")
        _print_analysis(an)
        if (a.interactive or a.defaults) and an.questions:
            answers = {}
            for q in an.questions:
                if a.defaults:
                    answers[q.qid] = None
                    continue
                ans = input(f"\n{q.qid}: {q.text}\n  ответ [Enter — по умолчанию]: ").strip()
                if ans == "-":
                    continue
                answers[q.qid] = ans or None
            rf = pl.refine(an, answers, ctx)
            refines[rid] = rf
            print(f"\nБЫЛО:  {rf.before}\nСТАЛО: {rf.after}\nDIFF:  {rf.diff_md}\nБалл: {rf.score_before} → {rf.score_after}")
            if rf.remaining_questions:
                print("Оставшиеся вопросы:")
                for q in rf.remaining_questions:
                    print(f"  - {q.text}")
            if rf.acceptance:
                print("\n" + rf.acceptance.gherkin())
    if a.out:
        print("Отчёт:", write(analysis_md(items, refines), a.out))
    return 0


if __name__ == "__main__":
    sys.exit(main())
