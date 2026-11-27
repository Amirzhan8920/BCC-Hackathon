import json

from conftest import EXAMPLE_MD, ROOT
from fake_llm import FakeLLM
from req_validator import prompts
from req_validator.checker import run
from req_validator.llm import NoLLM, parse_json
from req_validator.report import render_markdown, write_report
from selfcheck.selfcheck import evaluate


def test_parse_json_variants():
    assert parse_json('```json\n{"a": 1}\n```') == {"a": 1}
    assert parse_json('Вот ответ: {"a": [1, 2]} конец') == {"a": [1, 2]}


def test_rules_only_run(tmp_path):
    rep = run(str(EXAMPLE_MD), NoLLM(), log=lambda m: None)
    assert rep.verdict.ready == "нет"
    assert all(f.verified and f.location for f in rep.all_findings())
    assert rep.verdict.questions and all(q.fids for q in rep.verdict.questions)
    files = write_report(rep, str(tmp_path / "r.md"))
    assert (tmp_path / "r.json").exists() and len(files) == 2


def test_fake_llm_pipeline(tmp_path):
    llm = FakeLLM()
    rep = run(str(EXAMPLE_MD), llm, log=lambda m: None)
    allf = rep.all_findings()
    # выдуманная цитата отброшена
    assert any("быстро и удобно" in f.quote for f in rep.rejected)
    assert not any("быстро и удобно" in f.quote for f in allf)
    # противоречие Ф-2 ↔ критерий приёмки привязано к Ф-2, вторая цитата найдена
    f2 = next(f for f in allf if "дате совершения" in f.quote)
    assert "Ф-2" in f2.location and f2.related_location
    # склейка повторов: дубль ссылается на основное замечание, несуществующие ID игнорируются
    dups = [f for f in rep.all_findings(True) if f.duplicate_of]
    assert len(dups) == 1
    assert dups[0].duplicate_of in {f.fid for f in allf}
    # итог не мягче фактов
    assert rep.verdict.ready == "нет"
    # ID замечаний уникальны
    ids = [f.fid for f in allf]
    assert len(ids) == len(set(ids))
    # уточняющие вопросы: из ответа модели, несуществующие ссылки отброшены
    q = rep.verdict.questions[0]
    assert q.qid == "Q-01" and q.options == ["совершения", "проведения"] and q.fids == ["D-001"]
    md = render_markdown(rep)
    for h in ("Паспорт прогона", "Как агент нарезал требования", "Проверка каждого требования",
              "Проверка всего набора требований", "Сводка", "Уточняющие вопросы", "Итог", "fake-model"):
        assert h in md
    write_report(rep, str(tmp_path / "r.md"))
    rows = evaluate(json.loads((tmp_path / "r.json").read_text(encoding="utf-8")),
                    json.loads((ROOT / "selfcheck" / "expected_defects.json").read_text(encoding="utf-8")))
    found = {r["id"] for r in rows if r["found"]}
    assert {"month-boundary", "push-limit-vs-threshold-change", "get-for-save", "error-with-200"} <= found


def test_llm_segmenter_drops_fabricated():
    from req_validator.loader import load_document
    from req_validator.quotes import QuoteIndex
    from req_validator.segmenter import segment_llm

    doc = load_document(EXAMPLE_MD)
    reqs = segment_llm(doc, FakeLLM(), QuoteIndex(doc))
    texts = " ".join(r.text for r in reqs)
    assert "Выдуманное" not in texts
    assert {"Ф-1", "Ф-2", "Ф-3", "Ф-4"} <= {r.doc_id for r in reqs}  # пропущенные ID добавлены


class _ShortQuoteLLM(FakeLLM):
    """Набор: модель возвращает замечание с цитатой «или» без rids — его нельзя привязать к Ф-3."""

    def _raw(self, system, user):
        if system == prompts.SET_SYSTEM:
            return json.dumps({"verdicts": [], "findings": [
                {"criterion": "Однозначность", "severity": "значительный", "rids": [], "quote": "или",
                 "problem": "Союз «или» без условия выбора."}]}, ensure_ascii=False)
        return super()._raw(system, user)


def test_short_quote_is_not_bound_to_foreign_requirement():
    rep = run(str(EXAMPLE_MD), _ShortQuoteLLM(), log=lambda m: None)
    assert any(f.quote == "или" for f in rep.rejected)
    assert not any(f.quote == "или" for f in rep.all_findings(True))


def test_summary_groups_always_present_and_no_duplicate_lines():
    import re as _re

    rep = run(str(EXAMPLE_MD), NoLLM(), log=lambda m: None)
    md = render_markdown(rep)
    summary = md.split("### Критичные дефекты", 1)[1].split("## 6.", 1)[0]
    for g in ("Непроверяемые формулировки", "Противоречия", "Неполные формулировки и пропуски"):
        assert f"**{g}**" in summary
    lines = _re.findall(r"^- (D-\d+) ", summary, _re.M)
    crit = [f for f in rep.all_findings() if f.severity == "критичный"]
    assert len(lines) == len(set(lines)) == len(crit)
    assert "Экономия" not in md


def test_nfr_testability_is_critical_and_in_untestable_group():
    rep = run(str(EXAMPLE_MD), NoLLM(), log=lambda m: None)
    md = render_markdown(rep)
    block = md.split("**Непроверяемые формулировки**", 1)[1].split("**Противоречия**", 1)[0]
    assert "в течение минуты" in block
