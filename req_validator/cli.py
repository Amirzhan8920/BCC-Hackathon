"""Командная строка: python -m req_validator <файл требований> <файл отчёта>"""
from __future__ import annotations

import argparse
import os
import sys

from dotenv import load_dotenv


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        prog="python -m req_validator",
        description="ИИ-агент статической проверки документа требований (ISO/IEC/IEEE 29148, IEEE 830).",
    )
    ap.add_argument("input", help="путь к документу требований (.pdf, .docx, .md, .txt)")
    ap.add_argument("output", nargs="?", default="reports/report.md",
                    help="путь к отчёту (.md, .html или .json); по умолчанию reports/report.md")
    ap.add_argument("--provider", help="gemini | openai | anthropic | none (по умолчанию из .env, LLM_PROVIDER)")
    ap.add_argument("--segmenter", choices=["auto", "rules", "llm"], default="auto",
                    help="как нарезать требования (auto: по структуре документа, при неудаче — моделью)")
    ap.add_argument("--batch-size", type=int, default=None,
                    help="требований в одном запросе к модели (больше — меньше запросов к бесплатному лимиту)")
    ap.add_argument("--env", default=".env", help="файл с настройками (по умолчанию .env)")
    ap.add_argument("-q", "--quiet", action="store_true", help="не печатать ход прогона")
    a = ap.parse_args(argv)

    load_dotenv(a.env)
    if a.batch_size is None:
        a.batch_size = int(os.getenv("LLM_BATCH_SIZE", "24") or 24)
    from .checker import run
    from .llm import LLMError, make_llm
    from .report import write_report

    try:
        llm = make_llm(a.provider)
    except LLMError as e:
        print(f"Ошибка настройки модели: {e}", file=sys.stderr)
        return 2
    log = (lambda m: None) if a.quiet else (lambda m: print(m, file=sys.stderr, flush=True))
    try:
        rep = run(a.input, llm, segmenter=a.segmenter, batch_size=a.batch_size, log=log)
    except (FileNotFoundError, ValueError, RuntimeError) as e:
        print(f"Ошибка: {e}", file=sys.stderr)
        return 1
    files = write_report(rep, a.output)
    allf = rep.all_findings()
    crit = sum(1 for f in allf if f.severity == "критичный")
    print(f"Готово. Требований: {len(rep.requirements)}, замечаний: {len(allf)} (критичных: {crit}). "
          f"Итог: {rep.verdict.ready}.")
    for f in files:
        print(f"Отчёт: {f}")
    if rep.run.warnings:
        print("ВНИМАНИЕ: неполный прогон. " + " ".join(rep.run.warnings), file=sys.stderr)
        return 3
    return 0
