"""Тесты пайплайна анализа требования: детекторы, критик, вопросы, рерайтер, скоринг, AC, провайдеры."""
import json

import pytest

from req_validator.agents import critic
from req_validator.agents.acceptance import rule_acceptance
from req_validator.agents.pipeline import Pipeline
from req_validator.agents.rule_detectors import run_rule_detectors
from req_validator.config import load_config
from req_validator.llm import BaseLLM, LLMError
from req_validator.providers import StructuredLLM, _Member
from req_validator.schemas import Defect, LLMDefects, Question


def types(text, ctx=()):
    return {d.type.value for d in run_rule_detectors(text, ctx)}


# ---------------------------------------------------------------- детекторы
def test_vague_is_ambiguous_and_untestable():
    t = types("Система должна быстро блокировать карту по запросу клиента.")
    assert {"ambiguity", "untestable"} <= t


def test_clean_requirement_has_no_defects():
    text = ("Ответ метода GET /accounts/{id}/balance занимает не более 300 мс для 95-го перцентиля при нагрузке "
            "500 запросов в секунду, измеряется на стороне API-шлюза.")
    assert types(text) == set()


def test_unrealistic_and_terms():
    assert "unrealistic" in types("Система доступна 24/7 с доступностью 100%.")
    assert "inconsistent_terms" in types("Пользователь подтверждает перевод кодом. Клиент может отменить платёж.")


def test_contradiction_with_context():
    a = "Изменение лимита на переводы вступает в силу сразу после сохранения в приложении."
    b = "Увеличение лимита на переводы применяется через 24 часа после запроса."
    ds = run_rule_detectors(a, [("X-2", b)])
    c = [d for d in ds if d.type.value == "contradiction"]
    assert c and c[0].related_id == "X-2"


def test_api_contradictions_from_task_doc():
    assert "contradiction" in types("Description: Сохранение порога. REST type: GET.")
    assert "contradiction" in types('Статус 200 возвращает {"result":"ERROR","message":"Проверьте сумму"}.')


# ---------------------------------------------------------------- критик
def test_critic_rejects_hallucinated_span():
    d_ok = Defect(type="ambiguity", span="быстро", source="llm")
    d_bad = Defect(type="ambiguity", span="мгновенно и бесплатно", source="llm")
    kept, rej = critic.verify_defects([d_ok, d_bad], "Карта блокируется быстро.")
    assert [d.span for d in kept] == ["быстро"] and rej[0].span == "мгновенно и бесплатно"


def test_critic_drops_generic_and_merges_duplicates():
    cfg = load_config()
    text = "Система должна быстро блокировать карту."
    qs = [
        Question(text="Уточните требование, пожалуйста?", span="быстро", defect_type="ambiguity"),
        Question(text="За какое время (p95) должна блокироваться карта после запроса?", span="быстро", defect_type="ambiguity",
                 options=[{"label": "5 с", "is_default": True}, {"label": "30 с"}]),
        Question(text="Каким тестом QA проверит, что карта блокируется быстро?", span="быстро", defect_type="untestable"),
        Question(text="Какой срок хранения данных клиента?", span="хранение 5 лет", defect_type="missing_nfr"),
    ]
    kept, dropped = critic.review_questions(qs, text, cfg)
    assert len(kept) == 1 and set(kept[0].covers) == {"ambiguity", "untestable"}
    reasons = " ".join(x["reason"] for x in dropped)
    assert "общий" in reasons and "дубль" in reasons and "привязки" in reasons
    assert sum(o.is_default for o in kept[0].options) == 1


def test_max_questions_and_sorting():
    pl = Pipeline(mode="rules")
    r = pl.analyze("Приложение должно быть удобным, быстрым, надёжным, эффективным, гибким и интуитивно понятным, "
                   "работать на всех устройствах, всегда без ошибок, а клиент и пользователь видят лимиты по тарифам.")
    assert 1 <= len(r.questions) <= load_config()["pipeline"]["max_questions"]
    pr = [q.priority for q in r.questions]
    order = {"блокер": 0, "важно": 1, "желательно": 2}
    assert pr == sorted(pr, key=order.get)


# ---------------------------------------------------------------- вопросы, рерайт, скоринг, AC
def test_question_fields_complete():
    r = Pipeline(mode="rules").analyze("Персональные данные клиентов хранятся в базе данных.")
    q = r.questions[0]
    assert q.defect_type.value == "missing_nfr" and q.addressee == "безопасность" and q.priority == "блокер"
    assert q.why and 2 <= len(q.options) <= 3 and sum(o.is_default for o in q.options) == 1
    assert q.span in r.text


def test_refine_loop_improves_score_and_shows_diff():
    pl = Pipeline(mode="rules")
    a = pl.analyze("Система должна быстро блокировать карту по запросу клиента в мобильном приложении.")
    rf = pl.refine(a, {q.qid: None for q in a.questions})
    assert "быстро" not in rf.after and "~~быстро~~" in rf.diff_md
    assert rf.score_after > rf.score_before
    assert rf.acceptance and "Сценарий" in rf.acceptance.gherkin()


def test_scoring_orders_clean_above_defective():
    pl = Pipeline(mode="rules")
    bad = pl.analyze("Система доступна 24/7 с доступностью 100%.").score.score
    good = pl.analyze("Сервис платежей обеспечивает доступность 99,9% в календарный месяц, измеряется синтетическими "
                      "проверками каждые 60 секунд; при недоступности клиент видит сообщение об ошибке.").score.score
    assert good >= 85 > 59 >= bad


def test_gherkin_boundaries():
    ac = rule_acceptance("Клиент задаёт порог от 1 000 до 1 000 000 ₸ включительно.")
    vals = [e["значение"] for s in ac.scenarios for e in s.examples]
    assert "999 ₸" in vals and "1 000 001 ₸" in vals


# ---------------------------------------------------------------- провайдеры: fallback, схема, кэш
class ScriptedLLM(BaseLLM):
    provider = "scripted"
    model = "m"

    def __init__(self, replies):
        super().__init__()
        self.replies = list(replies)

    def _raw(self, system, user):
        r = self.replies.pop(0)
        if isinstance(r, Exception):
            raise r
        self._record_tokens(100, 20)
        return r


def test_fallback_to_second_provider_and_schema_retry(tmp_path):
    bad = ScriptedLLM([LLMError("quota")])
    good = ScriptedLLM(['{"defects": "oops"}',  # не проходит схему → повтор с ошибкой
                        '{"defects":[{"type":"ambiguity","span":"быстро","severity":"major"}]}'])
    good.max_retries = 1
    s = StructuredLLM([_Member("a", bad, 0, 0), _Member("b", good, 1.0, 2.0)], cache_dir=str(tmp_path), cache=True)
    bad.max_retries = 1
    out = s.call("sys", "user", LLMDefects)
    assert out and out.defects[0].span == "быстро"
    assert s.usage.fallbacks and s.usage.providers["b"] == 2 and s.usage.cost_usd > 0
    # кэш: повторный вызов не трогает провайдера
    out2 = s.call("sys", "user", LLMDefects)
    assert out2.defects[0].span == "быстро" and s.usage.cached == 1


def test_all_providers_down_degrades_to_rules():
    down = ScriptedLLM([LLMError("down")] * 10)
    down.max_retries = 1
    pl = Pipeline(llm=StructuredLLM([_Member("x", down, 0, 0)], cache=False), mode="hybrid")
    r = pl.analyze("Система должна быстро блокировать карту.")
    assert r.degraded and r.defects and r.warnings


class FakeHybridLLM(BaseLLM):
    """Отвечает по типу промпта: детектор (с галлюцинацией), вопросы, критик."""
    provider = "fake"
    model = "fake"

    def _raw(self, system, user):
        if "найди дефекты" in system:
            return json.dumps({"defects": [
                {"type": "ambiguity", "span": "быстро", "severity": "major", "explanation": "нет числа"},
                {"type": "missing_nfr", "span": "шифрование AES-512", "severity": "critical", "explanation": "выдумано"},
                {"type": "missing_edge_cases", "span": "блокировать карту", "severity": "major", "explanation": "нет ошибок"},
            ]}, ensure_ascii=False)
        if "уточняющий вопрос" in system:
            return json.dumps({"questions": [
                {"text": "За какое время (p95) карта блокируется в процессинге после подтверждения?", "span": "быстро",
                 "defect_type": "ambiguity", "why": "SLA", "addressee": "бизнес", "priority": "блокер", "topic": "время и SLA",
                 "apply": "replace", "options": [{"label": "5 с", "clause": "не позднее 5 секунд для 95% запросов", "is_default": True},
                                                 {"label": "30 с", "clause": "не позднее 30 секунд"}]},
            ]}, ensure_ascii=False)
        if "критик-верификатор" in system:
            return json.dumps({"defects": [], "questions": []})
        if "перепиши требование" in system:
            return json.dumps({"text": "Система блокирует карту не позднее 5 секунд для 95% запросов.", "changes": ["время"]}, ensure_ascii=False)
        if "критерии приёмки" in system:
            return json.dumps({"feature": "Блокировка", "scenarios": [{"name": "ok", "given": ["a"], "when": ["b"], "then": ["c"]}], "test_cases": []})
        raise AssertionError(system[:80])


def test_hybrid_pipeline_with_fake_llm():
    pl = Pipeline(llm=StructuredLLM.from_llm(FakeHybridLLM()), mode="hybrid")
    r = pl.analyze("Система должна быстро блокировать карту по запросу клиента.")
    assert not r.degraded
    assert any("AES-512" in d.span for d in r.rejected)  # галлюцинация отсечена критиком
    assert "ambiguity" in r.types  # тип подтверждён правилами — LLM-находка принята
    # тип, который правила не подтвердили, — гипотеза LLM: не дефект, но видна аналитику
    assert "missing_edge_cases" not in r.types
    assert any(d.type.value == "missing_edge_cases" and "гипотеза LLM" in d.explanation for d in r.rejected)
    assert r.questions[0].source == "llm" and r.questions[0].priority == "блокер"
    rf = pl.refine(r, {r.questions[0].qid: 0})
    assert "5 секунд" in rf.after and rf.acceptance.source == "llm"


def test_document_chain_falls_back():
    from req_validator.llm import ChainLLM

    a = ScriptedLLM([LLMError("down")])
    a.max_retries = 1
    b = ScriptedLLM(['{"ok": 1}'])
    ch = ChainLLM([a, b])
    assert ch.json("s", "u") == {"ok": 1} and ch.calls == 2  # все попытки, включая неуспешную у первого провайдера
    with pytest.raises(LLMError):
        ChainLLM([])


def test_llm_schemas_are_tolerant_per_item():
    from req_validator.schemas import LLMDefects, LLMQuestions

    d = LLMDefects.model_validate({"defects": [{"type": "нечто", "span": "x y"}, {"type": "ambiguity", "span": "быстро"}]})
    assert [x.span for x in d.defects] == ["быстро"]
    q = LLMQuestions.model_validate({"questions": [
        {"text": "За какое время блокируется карта (p95)?", "span": "быстро", "defect_type": "ambiguity",
         "options": ["5 с", "30 с"], "apply": "заменить", "addressee": "Business owner"},
        {"text": "?", "span": "", "defect_type": "ambiguity"}]})
    assert len(q.questions) == 1 and q.questions[0].options[0].label == "5 с" and q.questions[0].addressee == "бизнес"
