from conftest import EXAMPLE_MD, EXAMPLE_PDF
from req_validator.loader import load_document
from req_validator.segmenter import explicit_ids, segment_rules


def test_explicit_ids_md():
    doc = load_document(EXAMPLE_MD)
    reqs = segment_rules(doc)
    ids = [r.doc_id for r in reqs if r.doc_id.startswith("Ф")]
    assert ids == ["Ф-1", "Ф-2", "Ф-3", "Ф-4"]
    assert set(explicit_ids(doc)) == {"Ф-1", "Ф-2", "Ф-3", "Ф-4"}


def test_unique_report_ids_and_sections():
    reqs = segment_rules(load_document(EXAMPLE_MD))
    assert len({r.rid for r in reqs}) == len(reqs)
    assert all(r.section for r in reqs)
    secs = " ".join(r.section for r in reqs)
    for s in ("Нефункциональные требования", "Критерии приемки", "Query-параметры", "Особые правила"):
        assert s in secs


def test_acceptance_rows_and_api_params():
    reqs = segment_rules(load_document(EXAMPLE_MD))
    ac = [r for r in reqs if r.kind == "acceptance"]
    assert len(ac) == 3
    assert any("cardId" in r.text for r in reqs)


def test_template_tables_skipped():
    reqs = segment_rules(load_document(EXAMPLE_MD))
    assert not any("Да / Нет" in r.text for r in reqs)


def test_pdf_matches_markdown():
    if not EXAMPLE_PDF.exists():
        import pytest
        pytest.skip("нет examples/requirements.pdf (tools/md2pdf.py)")
    md = segment_rules(load_document(EXAMPLE_MD))
    pdf = segment_rules(load_document(EXAMPLE_PDF))
    assert [r.doc_id for r in pdf if r.doc_id.startswith("Ф")] == ["Ф-1", "Ф-2", "Ф-3", "Ф-4"]
    f4 = next(r for r in pdf if r.doc_id == "Ф-4")
    assert "независимо от истории" in f4.text  # перенос через страницу склеен
    assert abs(len(md) - len(pdf)) <= 5
