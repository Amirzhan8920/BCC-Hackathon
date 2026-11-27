"""Строгие pydantic-схемы пайплайна анализа требования.

Все ответы LLM валидируются этими моделями; невалидный ответ — повтор с текстом ошибки,
затем следующий провайдер, затем rules-only.
"""
from __future__ import annotations

from enum import Enum
from typing import Literal, Optional

from pydantic import BaseModel, Field, field_validator


class DefectType(str, Enum):
    ambiguity = "ambiguity"
    incompleteness = "incompleteness"
    contradiction = "contradiction"
    untestable = "untestable"
    missing_nfr = "missing_nfr"
    missing_edge_cases = "missing_edge_cases"
    inconsistent_terms = "inconsistent_terms"
    unrealistic = "unrealistic"


TYPE_RU = {
    "ambiguity": "неоднозначность",
    "incompleteness": "неполнота",
    "contradiction": "противоречие",
    "untestable": "нетестируемость",
    "missing_nfr": "нет NFR",
    "missing_edge_cases": "нет edge cases",
    "inconsistent_terms": "несогласованные термины",
    "unrealistic": "нереалистичность",
}

Severity = Literal["critical", "major", "minor"]
Priority = Literal["блокер", "важно", "желательно"]
Addressee = Literal["бизнес", "аналитик", "безопасность", "QA", "архитектор", "комплаенс"]

SEVERITY_RANK = {"critical": 0, "major": 1, "minor": 2}
PRIORITY_RANK = {"блокер": 0, "важно": 1, "желательно": 2}
SEVERITY_TO_PRIORITY = {"critical": "блокер", "major": "важно", "minor": "желательно"}


def _norm_type(v):
    if isinstance(v, Enum):
        return v.value
    s = str(v or "").strip().lower().replace(" ", "_").replace("-", "_")
    alias = {
        "неоднозначность": "ambiguity", "ambiguous": "ambiguity", "vague": "ambiguity",
        "неполнота": "incompleteness", "incomplete": "incompleteness",
        "противоречие": "contradiction", "conflict": "contradiction",
        "нетестируемость": "untestable", "not_testable": "untestable", "unverifiable": "untestable",
        "нет_nfr": "missing_nfr", "nfr": "missing_nfr",
        "нет_edge_cases": "missing_edge_cases", "edge_cases": "missing_edge_cases",
        "несогласованные_термины": "inconsistent_terms", "terminology": "inconsistent_terms",
        "нереалистичность": "unrealistic", "infeasible": "unrealistic",
    }
    return alias.get(s, s)


class Defect(BaseModel):
    type: DefectType
    span: str = Field(min_length=2, max_length=400, description="дословная цитата из требования")
    severity: Severity = "major"
    explanation: str = ""
    source: Literal["rule", "llm", "domain"] = "llm"
    related_id: Optional[str] = None  # требование из контекста, с которым противоречие
    related_span: Optional[str] = None
    rule_id: Optional[str] = None
    anchor: Optional[str] = None  # ядро цитаты (размытое слово) — что заменяет ответ
    verified: bool = False  # критик нашёл span в тексте

    @field_validator("type", mode="before")
    @classmethod
    def _t(cls, v):
        return _norm_type(v)

    @field_validator("severity", mode="before")
    @classmethod
    def _sev(cls, v):
        s = str(v or "").lower()
        if s.startswith(("crit", "крит", "block", "блок", "high")):
            return "critical"
        if s.startswith(("min", "незнач", "low", "жел")):
            return "minor"
        return "major"

    @property
    def key(self) -> tuple[str, str]:
        return (self.type.value, " ".join(self.span.lower().split()))


class AnswerOption(BaseModel):
    label: str = Field(min_length=1, max_length=200, description="короткий вариант ответа")
    clause: str = Field("", max_length=500, description="формулировка для вставки в требование")
    is_default: bool = False


class Question(BaseModel):
    qid: str = ""
    text: str = Field(min_length=8, max_length=500)
    span: str = Field(min_length=2, max_length=400)
    defect_type: DefectType
    why: str = Field("", max_length=400, description="риск для бизнеса или разработки")
    addressee: Addressee = "аналитик"
    priority: Priority = "важно"
    options: list[AnswerOption] = Field(default_factory=list)
    topic: str = "прочее"
    apply: Literal["replace", "append"] = "append"  # как вписать ответ в требование
    source: Literal["rule", "llm", "domain"] = "rule"
    risk: float = 0.0  # для сортировки, считает критик
    covers: list[str] = Field(default_factory=list)  # типы дефектов, которые снимает ответ (после склейки)
    replace_target: Optional[str] = None  # что именно заменяет clause при apply=replace (по умолчанию span)
    severity: Severity = "major"

    @field_validator("defect_type", mode="before")
    @classmethod
    def _t(cls, v):
        return _norm_type(v)

    @field_validator("addressee", mode="before")
    @classmethod
    def _addr(cls, v):
        s = str(v or "").lower()
        if any(k in s for k in ("безопас", "иб", "security")):
            return "безопасность"
        if any(k in s for k in ("комплаенс", "compliance", "aml", "финмон")):
            return "комплаенс"
        if any(k in s for k in ("qa", "тест")):
            return "QA"
        if any(k in s for k in ("архит", "разработ", "api", "dev")):
            return "архитектор"
        if any(k in s for k in ("бизнес", "заказ", "владел", "product", "business")):
            return "бизнес"
        return "аналитик"

    @field_validator("priority", mode="before")
    @classmethod
    def _prio(cls, v):
        s = str(v or "").lower()
        if s.startswith(("блок", "block", "crit", "крит")):
            return "блокер"
        if s.startswith(("жел", "nice", "minor", "незнач", "low")):
            return "желательно"
        return "важно"

    @property
    def default(self) -> Optional[AnswerOption]:
        return next((o for o in self.options if o.is_default), self.options[0] if self.options else None)


class QualityScore(BaseModel):
    score: int = Field(ge=0, le=100)
    grade: str
    by_characteristic: dict[str, int] = Field(default_factory=dict)  # 0–100 по каждой характеристике
    signals: dict[str, bool] = Field(default_factory=dict)
    notes: list[str] = Field(default_factory=list)


class GherkinScenario(BaseModel):
    name: str
    given: list[str] = Field(default_factory=list)
    when: list[str] = Field(default_factory=list)
    then: list[str] = Field(default_factory=list)
    examples: list[dict[str, str]] = Field(default_factory=list)


class TestCase(BaseModel):
    id: str
    kind: Literal["позитивный", "негативный", "граничный"] = "позитивный"
    title: str
    steps: list[str] = Field(default_factory=list)
    expected: str = ""


class AcceptanceCriteria(BaseModel):
    feature: str
    scenarios: list[GherkinScenario] = Field(default_factory=list)
    test_cases: list[TestCase] = Field(default_factory=list)
    source: Literal["rule", "llm"] = "rule"

    def gherkin(self) -> str:
        out = [f"Функция: {self.feature}", ""]
        for s in self.scenarios:
            out.append(("  Структура сценария: " if s.examples else "  Сценарий: ") + s.name)
            for kw, items in (("Дано", s.given), ("Когда", s.when), ("Тогда", s.then)):
                for i, it in enumerate(items):
                    out.append(f"    {kw if i == 0 else 'И'} {it}")
            if s.examples:
                cols = list(s.examples[0].keys())
                out += ["", "    Примеры:", "      | " + " | ".join(cols) + " |"]
                out += ["      | " + " | ".join(str(e.get(c, "")) for c in cols) + " |" for e in s.examples]
            out.append("")
        return "\n".join(out).rstrip() + "\n"


class Usage(BaseModel):
    calls: int = 0
    cached: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    cost_usd: float = 0.0
    providers: dict[str, int] = Field(default_factory=dict)
    fallbacks: list[str] = Field(default_factory=list)


class AnalysisResult(BaseModel):
    text: str
    domain: str = ""
    mode: Literal["rules", "llm", "hybrid"] = "hybrid"
    defects: list[Defect] = Field(default_factory=list)
    rejected: list[Defect] = Field(default_factory=list)  # отсечены критиком
    questions: list[Question] = Field(default_factory=list)
    dropped_questions: list[dict] = Field(default_factory=list)  # отсечены критиком, с причиной
    score: Optional[QualityScore] = None
    degraded: bool = False  # LLM недоступна, работали правила
    warnings: list[str] = Field(default_factory=list)
    usage: Usage = Field(default_factory=Usage)
    elapsed_s: float = 0.0

    @property
    def types(self) -> set[str]:
        return {d.type.value for d in self.defects}


class RefineResult(BaseModel):
    before: str
    after: str
    diff_md: str
    answered: list[dict] = Field(default_factory=list)
    analysis_after: AnalysisResult
    score_before: int
    score_after: int
    remaining_questions: list[Question] = Field(default_factory=list)
    acceptance: Optional[AcceptanceCriteria] = None


# --- схемы ответов LLM (то, что модель обязана вернуть)
class LLMDefects(BaseModel):
    defects: list[Defect] = Field(default_factory=list)


class LLMQuestions(BaseModel):
    questions: list[Question] = Field(default_factory=list)


class CriticVerdict(BaseModel):
    index: int
    keep: bool
    reason: str = ""


class LLMCritic(BaseModel):
    defects: list[CriticVerdict] = Field(default_factory=list)
    questions: list[CriticVerdict] = Field(default_factory=list)


class LLMRewrite(BaseModel):
    text: str = Field(min_length=5)
    changes: list[str] = Field(default_factory=list)


class JudgeItem(BaseModel):
    index: int
    specificity: int = Field(ge=1, le=5)
    grounding: int = Field(ge=1, le=5)
    usefulness: int = Field(ge=1, le=5)
    non_duplication: int = Field(ge=1, le=5)


class LLMJudge(BaseModel):
    covered: list[bool] = Field(default_factory=list)  # по каждому expected_question
    items: list[JudgeItem] = Field(default_factory=list)
