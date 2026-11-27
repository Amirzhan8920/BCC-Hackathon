"""Самопроверка агента: какие заложенные в учебный документ дефекты нашёл отчёт.

    python selfcheck/selfcheck.py reports/report.json

Выводит таблицу «дефект — найден / нет — какими замечаниями» и полноту (recall).
Код возврата 1, если не найдено хотя бы одно ключевое (core) дефекта и задан --strict.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def finding_text(f: dict) -> str:
    parts = [f.get(k, "") for k in ("quote", "related_quote", "problem", "recommendation")]
    return " ".join(parts).lower().replace("ё", "е")


def evaluate(report: dict, expected: dict) -> list[dict]:
    findings = [f for c in report["checks"] for f in c["findings"]] + report["set_check"]["findings"]
    texts = [(f.get("fid", "?"), finding_text(f)) for f in findings]
    rows = []
    for d in expected["defects"]:
        pats = [re.compile(p.lower().replace("ё", "е"), re.I) for p in d["match"]]
        hits = [fid for fid, t in texts if all(p.search(t) for p in pats)]
        rows.append({**d, "found": bool(hits), "by": hits})
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("report", help="report.json, который агент пишет рядом с отчётом")
    ap.add_argument("--expected", default=str(HERE / "expected_defects.json"))
    ap.add_argument("--strict", action="store_true", help="код 1, если пропущен ключевой дефект")
    a = ap.parse_args(argv)
    report = json.loads(Path(a.report).read_text(encoding="utf-8"))
    expected = json.loads(Path(a.expected).read_text(encoding="utf-8"))
    rows = evaluate(report, expected)
    core = [r for r in rows if r["core"]]
    print(f"{'':2} {'дефект':32} {'ключ.':5}  найден в")
    for r in rows:
        mark = "✅" if r["found"] else "❌"
        print(f"{mark} {r['id']:32} {'да' if r['core'] else '':5}  {', '.join(r['by'][:6]) or '—'}")
    rc = sum(r["found"] for r in core)
    ra = sum(r["found"] for r in rows)
    print(f"\nКлючевые дефекты: {rc}/{len(core)} ({100 * rc / max(len(core), 1):.0f}%)")
    print(f"Все дефекты:      {ra}/{len(rows)} ({100 * ra / max(len(rows), 1):.0f}%)")
    n = len([f for c in report["checks"] for f in c["findings"]] + report["set_check"]["findings"])
    print(f"Замечаний в отчёте: {n}; отброшено без цитаты: {len(report.get('rejected', []))}")
    if a.strict and rc < len(core):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
