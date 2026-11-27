"""Регрессия: привязка цитат к месту и сохранение критериев при склейке повторов."""
import json

from req_validator.checker import Locator, _consolidate
from req_validator.models import Document, Finding, Page, Requirement


def _doc():
    text = ("# Док\n\n## Функциональные\n\n* **Ф-1.** Сервис отправляет push при достижении порога.\n"
            "* **Ф-2.** Сервис отправляет push при достижении порога и пишет журнал.\n\n"
            "## Ограничения\n\nСообщение показывается под полем ввода порога сразу после проверки.\n")
    doc = Document("x.md", "md", "Док", [Page(1, text)])
    reqs = [Requirement("R-01", "Ф-1", "Функциональные", "Сервис отправляет push при достижении порога."),
            Requirement("R-02", "Ф-2", "Функциональные", "Сервис отправляет push при достижении порога и пишет журнал.")]
    return doc, reqs


def test_shared_quote_goes_to_checked_requirement():
    doc, reqs = _doc()
    ok, loc = Locator(doc, reqs).describe("отправляет push при достижении порога", [reqs[1]])
    assert ok and loc.startswith("R-02")


def test_quote_outside_requirements_is_not_attributed_to_hint():
    doc, reqs = _doc()
    ok, loc = Locator(doc, reqs).describe("Сообщение показывается под полем ввода порога", [reqs[0]])
    assert ok and "R-01" not in loc and "Ограничения" in loc


def test_fuzzy_quote_section_is_not_first_heading():
    doc, reqs = _doc()
    ok, loc = Locator(doc, reqs).describe("Сообщение показываеться под полем ввода порога сразу после проверки", [])
    assert ok and "Ограничения" in loc


class _DedupLLM:
    available = True

    def json(self, system, user):
        return {"groups": [["D-001", "D-002"]]}


def test_consolidate_keeps_criterion_of_duplicate():
    a = Finding("Однозначность", "критичный", "в течение минуты", "размыто", fid="D-001", location="R-17")
    b = Finding("Проверяемость", "значительный", "в течение минуты после", "нельзя проверить", fid="D-002", location="R-20")
    assert _consolidate(_DedupLLM(), [a, b], lambda m: None) == 1
    assert b.duplicate_of == "D-001" and a.all_criteria == ["Однозначность", "Проверяемость"]


def test_service_fields_are_not_requirements():
    from conftest import EXAMPLE_MD
    from req_validator.loader import load_document
    from req_validator.segmenter import segment_rules, split_service

    reqs, service = split_service(segment_rules(load_document(EXAMPLE_MD)))
    st = " ".join(s.text for s in service)
    assert "Gitlab project" in st and "Наименование задачи" in st
    rt = " ".join(r.text for r in reqs)
    assert "REST type" in rt and "Swagger" in rt and "Ф-1" in " ".join(r.doc_id for r in reqs)
    assert [r.rid for r in reqs][:2] == ["R-01", "R-02"] and service[0].rid == "S-01"


def test_segmentation_has_no_junk():
    from conftest import EXAMPLE_MD
    from req_validator.loader import load_document
    from req_validator.segmenter import segment_rules, split_service

    reqs, service = split_service(segment_rules(load_document(EXAMPLE_MD)))
    texts = [r.text.strip().lower() for r in reqs]
    assert "или" not in texts and "не используются." not in texts
    assert not any(t.startswith("{") or t.startswith("или") for t in texts)  # JSON-примеры — не требования
    assert {s.kind for s in service} >= {"служебное поле", "пример", "пустое значение", "сведения о документе"}
    assert 45 <= len(reqs) <= 50
