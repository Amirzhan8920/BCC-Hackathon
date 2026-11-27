"""Eval одной командой:

    python eval/run_eval.py                 # все режимы, для которых есть ключ (rules всегда), dev + dev_b + independent
    python eval/run_eval.py --modes rules   # только правила (офлайн, бесплатно)
    python eval/run_eval.py --judge         # + LLM-as-judge качества вопросов

Метрики (на уровне «требование × тип дефекта»):
* precision / recall / F1 по каждому из 8 типов, micro и macro, на dev, dev_b и (если есть) independent;
* span-hit: доля верно найденных типов, где цитата агента пересекается с размеченным span;
* FPR на чистых требованиях: доля чистых, на которых агент нашёл хоть один дефект;
* вопросы: число на требование, привязка к цитате, полнота полей (why/адресат/приоритет/варианты/дефолт),
  дубли, покрытие expected_questions (лексическое; с --judge — LLM-судья + рубрика 1–5);
* скоринг 0–100: исходные дефектные / эталонные fixed_version / после refine с ответами по умолчанию;
* время и стоимость на требование, токены, вызовы, попадания в кэш.
Результаты: eval/results.md, eval/results.json; таблица в README между маркерами METRICS.
Для противоречий в контекст требования передаётся парное требование (как соседнее требование документа).
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
import re
import statistics as st
import sys
import time
from collections import Counter
from datetime import datetime
from difflib import SequenceMatcher
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from dotenv import load_dotenv  # noqa: E402

from req_validator.agents.pipeline import Pipeline  # noqa: E402
from req_validator.agents.questions import TYPE_WHY  # noqa: E402
from req_validator.providers import StructuredLLM  # noqa: E402
from req_validator.quotes import norm  # noqa: E402
from req_validator.schemas import TYPE_RU, Usage  # noqa: E402

TYPES = list(TYPE_RU)
STOP = {"какой", "какая", "какие", "каких", "какую", "каком", "какого", "когда", "нужно", "нужна", "нужен", "можно", "должен",
        "должна", "если", "этого", "этот", "чтобы", "требовани", "происходит", "клиент", "значит", "именно", "конкретн"}


def load_rows() -> list[dict]:
    rows = [json.loads(x) for x in (ROOT / "data" / "dataset.jsonl").read_text(encoding="utf-8").splitlines() if x.strip()]
    ind = ROOT / "data" / "independent" / "dataset.jsonl"
    if ind.exists():  # независимый набор: автор не видел правил (data/independent/README.md)
        for x in ind.read_text(encoding="utf-8").splitlines():
            if x.strip():
                r = json.loads(x)
                r["split"] = "independent"
                rows.append(r)
    return rows


def stems(s: str) -> set[str]:
    return {w[:5] for w in re.findall(r"[а-яёa-z0-9]{4,}", s.lower().replace("ё", "е")) if not any(w.startswith(x[:6]) for x in STOP)}


def lexical_cover(expected: str, qs) -> float:
    e = stems(expected)
    if not e:
        return 0.0
    return max((len(e & stems(q.text + " " + q.span)) / len(e) for q in qs), default=0.0)


def span_overlap(a: str, b: str) -> bool:
    x, y = norm(a), norm(b)
    if not x or not y:
        return False
    if x in y or y in x:
        return True
    tx, ty = set(x.split()), set(y.split())
    return len(tx & ty) / max(1, len(tx | ty)) >= 0.3


def prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else 0.0
    r = tp / (tp + fn) if tp + fn else 0.0
    f = 2 * p * r / (p + r) if p + r else 0.0
    return p, r, f


def eval_mode(mode: str, rows: list[dict], split: str, llm: StructuredLLM | None, judge: StructuredLLM | None, all_rows) -> dict:
    pl = Pipeline(llm=llm, mode=mode)
    tp, fp, fn = Counter(), Counter(), Counter()
    span_hit = span_tot = 0
    clean_n = clean_fp = 0
    q_per, anchored, complete, dups, covers_lex, covers_judge = [], [], [], [], [], []
    rubric = {"specificity": [], "grounding": [], "usefulness": [], "non_duplication": []}
    times, usage_tot = [], Usage()
    sc_before, sc_gold, sc_after, sc_clean = [], [], [], []
    degraded = 0
    per_item = []
    by_id = {r["id"]: r for r in all_rows}
    judge_usage = Usage()
    rules_pl = Pipeline(mode="rules")

    def work(r):
        """Всё, что ходит в модель, — в потоке; агрегация ниже — последовательно."""
        ctx = [(x["id"], x["text"]) for x in all_rows if r["pair_id"] and x["pair_id"] == r["pair_id"] and x["id"] != r["id"]]
        t0 = time.time()
        a = pl.analyze(r["text"], ctx, r["domain"])
        el = time.time() - t0
        jr = None
        if judge is not None and r["expected_questions"] and a.questions:
            from req_validator.agents.llm_agents import llm_judge

            jr = llm_judge(judge, r["text"], r["expected_questions"], a.questions, judge_usage)
        after = None
        if not r["is_clean"]:
            after = (pl.refine(a, {q.qid: None for q in a.questions}, ctx, with_ac=False).score_after
                     if a.questions else a.score.score)
        gold_fixed = None if r["is_clean"] else rules_pl.analyze(r["fixed_version"]).score.score
        return r, a, el, jr, after, gold_fixed

    workers = int(os.getenv("EVAL_WORKERS", "8")) if llm is not None else 1
    with ThreadPoolExecutor(max_workers=workers) as ex:
        done = list(ex.map(work, rows))
    for r, a, el, jr, after_score, gold_fixed in done:
        times.append(el)
        degraded += a.degraded
        for k in ("calls", "cached", "tokens_in", "tokens_out"):
            setattr(usage_tot, k, getattr(usage_tot, k) + getattr(a.usage, k))
        usage_tot.cost_usd += a.usage.cost_usd
        gold = {d["type"] for d in r["defects"]}
        pred = a.types
        for t in pred & gold:
            tp[t] += 1
            span_tot += 1
            gs = [d["span"] for d in r["defects"] if d["type"] == t]
            ps = [d.span for d in a.defects if d.type.value == t]
            span_hit += any(span_overlap(g, p) for g in gs for p in ps)
        for t in pred - gold:
            fp[t] += 1
        for t in gold - pred:
            fn[t] += 1
        if r["is_clean"]:
            clean_n += 1
            clean_fp += bool(pred)
            sc_clean.append(a.score.score)
        else:
            sc_before.append(a.score.score)
            sc_gold.append(gold_fixed)
        qs = a.questions
        q_per.append(len(qs))
        for q in qs:
            anchored.append(norm(q.span) in norm(r["text"]))
            complete.append(bool(q.why) and bool(q.addressee) and bool(q.priority) and 2 <= len(q.options) <= 3
                            and sum(o.is_default for o in q.options) == 1)
        pairs = [(i, j) for i in range(len(qs)) for j in range(i + 1, len(qs))]
        dups.append(sum(SequenceMatcher(None, norm(qs[i].text), norm(qs[j].text)).ratio() >= 0.62 for i, j in pairs))
        for e in r["expected_questions"]:
            covers_lex.append(lexical_cover(e, qs) >= 0.35)
        if jr is not None:
            covers_judge += [bool(x) for x in jr.covered[: len(r["expected_questions"])]]
            for it in jr.items:
                for k in rubric:
                    rubric[k].append(getattr(it, k))
        if after_score is not None:
            sc_after.append(after_score)
        per_item.append({"id": r["id"], "gold": sorted(gold), "pred": sorted(pred), "questions": len(qs),
                         "score": a.score.score, "degraded": a.degraded})
    n = len(rows)
    per_type = {}
    for t in TYPES:
        p, rc, f = prf(tp[t], fp[t], fn[t])
        per_type[t] = {"precision": round(p, 3), "recall": round(rc, 3), "f1": round(f, 3), "support": tp[t] + fn[t],
                       "tp": tp[t], "fp": fp[t], "fn": fn[t]}
    mp, mr, mf = prf(sum(tp.values()), sum(fp.values()), sum(fn.values()))
    supported = [v for v in per_type.values() if v["support"]]
    mean = lambda xs: round(st.mean(xs), 3) if xs else None  # noqa: E731
    out = {
        "mode": mode, "split": split, "n": n, "degraded": degraded,
        "micro": {"precision": round(mp, 3), "recall": round(mr, 3), "f1": round(mf, 3)},
        "macro_f1": round(st.mean(v["f1"] for v in supported), 3) if supported else 0,
        "per_type": per_type,
        "span_hit": round(span_hit / span_tot, 3) if span_tot else None,
        "fpr_clean": round(clean_fp / clean_n, 3) if clean_n else None, "clean_n": clean_n,
        "questions": {
            "per_requirement": mean(q_per), "max": max(q_per) if q_per else 0,
            "anchored": mean(anchored), "fields_complete": mean(complete), "duplicates_per_req": mean(dups),
            "coverage_lexical": mean(covers_lex), "coverage_judge": mean(covers_judge),
            "rubric": {k: mean(v) for k, v in rubric.items()},
            "rubric_mean": mean([x for v in rubric.values() for x in v]),
        },
        "score": {"defective": mean(sc_before), "after_refine_defaults": mean(sc_after), "gold_fixed": mean(sc_gold), "clean": mean(sc_clean)},
        "time_per_req_s": mean(times),
        "cost_per_req_usd": round(usage_tot.cost_usd / n, 5) if n else 0,
        "tokens_per_req": round((usage_tot.tokens_in + usage_tot.tokens_out) / n) if n else 0,
        "llm_calls": usage_tot.calls, "cache_hits": usage_tot.cached,
        "judge_cost_usd": round(judge_usage.cost_usd, 4), "judge_calls": judge_usage.calls,
        "items": per_item,
    }
    return out


def time_cost(r) -> tuple[str, str]:
    """Время и стоимость честны только для свежих вызовов: при ответах из кэша пишем «из кэша»."""
    if r.get("llm_calls") and r.get("cache_hits", 0) > 0:
        return "из кэша", "из кэша"
    return f"{r['time_per_req_s']:.2f} с", f"{r['cost_per_req_usd']:.4f}"


def fmt(x, pct=False):
    if x is None:
        return "—"
    return f"{100 * x:.0f}%" if pct else (f"{x:.2f}" if isinstance(x, float) else str(x))


def selfcheck_line() -> str:
    try:
        from selfcheck.selfcheck import evaluate

        rep = json.loads((ROOT / "submission" / "report.json").read_text(encoding="utf-8"))
        exp = json.loads((ROOT / "selfcheck" / "expected_defects.json").read_text(encoding="utf-8"))
        rows = evaluate(rep, exp)
        core = [r for r in rows if r["core"]]
        return (f"{sum(r['found'] for r in rows)}/{len(rows)} заложенных дефектов "
                f"(ключевых {sum(r['found'] for r in core)}/{len(core)}) — `submission/report.json`")
    except Exception as e:  # noqa: BLE001
        return f"не посчитано: {e}"


def render(results: list[dict], meta: dict) -> str:
    L = [f"# Результаты eval", "", f"Дата: {meta['date']}. Датасет: `data/dataset.jsonl` ({meta['n_total']} требований; "
         f"dev {meta['n_dev']}, dev_b {meta['n_dev_b']}, independent {meta['n_independent']}). Провайдеры: {meta['providers']}.", "",
         f"Регрессия документного прогона: **{selfcheck_line()}**.", "",
         "> **Независимой оценки здесь нет.** Автор правил видел все записи dev и dev_b, поэтому обе строки — оценка на данных "
         "разработки и она оптимистична. dev_b лишь не участвовал в циклах «правка правила → замер». Независимая проверка — "
         "набор от человека, который не видел правил: `data/independent/` (20–30 требований).", ""]
    if meta.get("skipped"):
        L += [f"> **Не измерено**: режимы {', '.join(meta['skipped'])} (нет ключа LLM: `DEEPSEEK_API_KEY` / `GEMINI_API_KEY` в `.env`). "
              "Цифр для них нет; запуск: `python eval/run_eval.py --judge`.", ""]
    if meta.get("not_measured_splits"):
        L += [f"> **Не измерено**: сплит {', '.join(meta['not_measured_splits'])} — нет данных (`data/independent/dataset.jsonl` не создан).", ""]
    L += ["## Сводка по режимам", "",
          "| Режим | Сплит | micro P | micro R | micro F1 | macro F1 | span-hit | FPR чистых | вопросов/треб. | покрытие вопросов (лекс.) | покрытие (judge) | рубрика 1–5 | время/треб. | $/треб. |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        q = r["questions"]
        L.append(f"| {r['mode']} | {r['split']} | {fmt(r['micro']['precision'])} | {fmt(r['micro']['recall'])} | **{fmt(r['micro']['f1'])}** | "
                 f"{fmt(r['macro_f1'])} | {fmt(r['span_hit'], True)} | {fmt(r['fpr_clean'], True)} ({r['clean_n']}) | {fmt(q['per_requirement'])} | "
                 f"{fmt(q['coverage_lexical'], True)} | {fmt(q['coverage_judge'], True)} | {fmt(q['rubric_mean'])} | "
                 f"{time_cost(r)[0]} | {time_cost(r)[1]} |")
    L.append("")
    for split in ("dev", "dev_b", "independent"):
        rs = [r for r in results if r["split"] == split]
        if not rs:
            continue
        L += [f"## F1 по типам дефектов — {split}", "", "| Тип | support | " + " | ".join(f"{r['mode']} P / R / F1" for r in rs) + " |",
              "|---|---|" + "---|" * len(rs)]
        for t in TYPES:
            sup = rs[0]["per_type"][t]["support"]
            cells = [f"{fmt(r['per_type'][t]['precision'])} / {fmt(r['per_type'][t]['recall'])} / **{fmt(r['per_type'][t]['f1'])}**" for r in rs]
            L.append(f"| {TYPE_RU[t]} (`{t}`) | {sup} | " + " | ".join(cells) + " |")
        L.append("")
    L += ["## Качество вопросов", "", "| Режим | Сплит | привязка к цитате | все поля (why, адресат, приоритет, 2–3 варианта, 1 дефолт) | дублей на треб. | max вопросов | конкретность | привязка | полезность | без дублей |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        q = r["questions"]
        rb = q["rubric"]
        L.append(f"| {r['mode']} | {r['split']} | {fmt(q['anchored'], True)} | {fmt(q['fields_complete'], True)} | {fmt(q['duplicates_per_req'])} | {q['max']} | "
                 f"{fmt(rb['specificity'])} | {fmt(rb['grounding'])} | {fmt(rb['usefulness'])} | {fmt(rb['non_duplication'])} |")
    L += ["", "## Скоринг качества требования 0–100", "",
          "| Режим | Сплит | дефектные (как есть) | после refine (ответы по умолчанию) | эталонные fixed_version | чистые |", "|---|---|---|---|---|---|"]
    for r in results:
        s = r["score"]
        L.append(f"| {r['mode']} | {r['split']} | {fmt(s['defective'])} | {fmt(s['after_refine_defaults'])} | {fmt(s['gold_fixed'])} | {fmt(s['clean'])} |")
    L += ["", "## Как считается", "",
          "- Совпадение — на уровне «требование × тип дефекта»: тип найден, если агент вернул хотя бы один дефект этого типа. "
          "span-hit — среди верно найденных типов доля, где цитата агента пересекается с размеченной (подстрока или Jaccard слов ≥ 0,3).",
          "- FPR чистых — доля чистых требований, на которых агент нашёл хоть один дефект.",
          "- Покрытие вопросов (лекс.) — доля expected_questions, для которых у агента есть вопрос с перекрытием основ слов ≥ 35%. "
          "Покрытие (judge) и рубрика — LLM-as-judge по `prompts/judge.md` (конкретность, привязка к тексту, полезность, отсутствие дублей, 1–5). "
          "Судья — та же модель, что и агент, поэтому оценка может быть завышена; лексическая метрика — независимая нижняя граница.",
          "- Циклы настройки «правка → замер» шли только на dev; dev_b в них не участвовал, но автор правил его видел. "
          "Записи из выданного документа (T-*) лежат в dev.",
          "- Время — на одно требование (анализ: детектор, вопросы, критик), стоимость — по ценам из `config/default.toml`. "
          "Если часть ответов пришла из кэша, вместо цифр стоит «из кэша»; честные цифры даёт `--fresh`. "
          "Стоимость LLM-судьи в «$/треб.» не входит." + (f" {meta['timing_note']}" if meta.get("timing_note") else ""), ""]
    return "\n".join(L)


def update_readme(results: list[dict]) -> None:
    p = ROOT / "README.md"
    s = p.read_text(encoding="utf-8")
    a, b = "<!-- METRICS:START -->", "<!-- METRICS:END -->"
    if a not in s:
        return
    rows = ["| Режим | Сплит | micro F1 | macro F1 | FPR чистых | покрытие вопросов | рубрика 1–5 | время/треб. | $/треб. |",
            "|---|---|---|---|---|---|---|---|---|"]
    for r in results:
        q = r["questions"]
        cov = q["coverage_judge"] if q["coverage_judge"] is not None else q["coverage_lexical"]
        tag = "judge" if q["coverage_judge"] is not None else "лекс."
        rows.append(f"| {r['mode']} | {r['split']} | **{fmt(r['micro']['f1'])}** | {fmt(r['macro_f1'])} | {fmt(r['fpr_clean'], True)} | "
                    f"{fmt(cov, True)} ({tag}) | {fmt(q['rubric_mean'])} | {time_cost(r)[0]} | {time_cost(r)[1]} |")
    for m in ("llm", "hybrid"):
        if not any(r["mode"] == m for r in results):
            rows.append(f"| {m} | — | **не измерено** (нет ключа LLM) | — | — | — | — | — | — |")
    if not any(r["split"] == "independent" for r in results):
        rows.append("| любой | independent | **не измерено** (нет независимого набора, см. `data/independent/`) | — | — | — | — | — | — |")
    block = "\n".join(rows) + f"\n\nПолные таблицы (P/R/F1 по 8 типам, качество вопросов, скоринг): [`eval/results.md`](eval/results.md). Регрессия: {selfcheck_line()}."
    s = s[: s.index(a) + len(a)] + "\n" + block + "\n" + s[s.index(b):]
    p.write_text(s, encoding="utf-8")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--modes", default="rules,llm,hybrid")
    ap.add_argument("--splits", default="dev,dev_b,independent")
    ap.add_argument("--judge", action="store_true", help="LLM-as-judge качества вопросов")
    ap.add_argument("--limit", type=int, default=0, help="только первые N записей сплита (отладка)")
    ap.add_argument("--out", default=str(ROOT / "eval" / "results.md"))
    ap.add_argument("--no-readme", action="store_true")
    ap.add_argument("--fresh", action="store_true", help="не читать кэш LLM (реальные время и стоимость), кэш обновляется")
    ap.add_argument("--render-only", action="store_true", help="перерисовать results.md и README из results.json без запросов")
    ap.add_argument("--timing-note", default="", help="примечание о времени/стоимости (например, из прогона без кэша)")
    a = ap.parse_args(argv)
    if a.render_only:
        d = json.loads(Path(a.out).with_suffix(".json").read_text(encoding="utf-8"))
        if a.timing_note:
            d["meta"]["timing_note"] = a.timing_note
        Path(a.out).write_text(render(d["results"], d["meta"]), encoding="utf-8")
        Path(a.out).with_suffix(".json").write_text(json.dumps(d, ensure_ascii=False, indent=1), encoding="utf-8")
        if not a.no_readme:
            update_readme(d["results"])
        return 0
    load_dotenv(ROOT / ".env")
    rows = load_rows()
    llm = StructuredLLM.from_config()
    llm.read_cache = not a.fresh
    modes, skipped = [], []
    for m in a.modes.split(","):
        if m != "rules" and not llm.available:
            skipped.append(m)
        else:
            modes.append(m)
    judge = llm if (a.judge and llm.available) else None
    results = []
    not_measured = []
    for split in a.splits.split(","):
        sr = [r for r in rows if r["split"] == split]
        if not sr:
            not_measured.append(split)
            continue
        if a.limit:
            sr = sr[: a.limit]
        for m in modes:
            print(f"[eval] {m} / {split}: {len(sr)} требований…", file=sys.stderr, flush=True)
            results.append(eval_mode(m, sr, split, llm if m != "rules" else None, judge, rows))
    meta = {"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "n_total": len(rows),
            "n_dev": sum(r["split"] == "dev" for r in rows), "n_dev_b": sum(r["split"] == "dev_b" for r in rows),
            "providers": llm.label, "skipped": skipped, "not_measured_splits": not_measured,
            "n_independent": sum(r["split"] == "independent" for r in rows)}
    md = render(results, meta)
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(md, encoding="utf-8")
    Path(a.out).with_suffix(".json").write_text(json.dumps({"meta": meta, "results": results}, ensure_ascii=False, indent=1), encoding="utf-8")
    if not a.no_readme:
        update_readme(results)
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
