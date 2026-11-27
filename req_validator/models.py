"""Структуры данных агента."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Optional


@dataclass
class Page:
    number: int
    text: str


@dataclass
class Document:
    path: str
    fmt: str
    title: str
    pages: list[Page]

    @property
    def text(self) -> str:
        return "\n\n".join(p.text for p in self.pages)


@dataclass
class Requirement:
    rid: str  # идентификатор в отчёте: R-01
    doc_id: str  # идентификатор в документе: «Ф-1» или «—»
    section: str  # путь раздела: «Часть A › Функциональные требования»
    text: str  # дословная цитата
    kind: str = "other"
    page: Optional[int] = None
    columns: list[str] = field(default_factory=list)  # заголовки столбцов, если это строка таблицы

    @property
    def short(self) -> str:
        t = " ".join(self.text.split())
        return t if len(t) <= 140 else t[:137].rstrip() + "…"


@dataclass
class Finding:
    criterion: str
    severity: str  # критичный | значительный | незначительный
    quote: str
    problem: str
    recommendation: str = ""
    rids: list[str] = field(default_factory=list)
    scope: str = "requirement"  # requirement | set
    source: str = "llm"  # llm | rule
    location: str = ""
    verified: bool = False
    fid: str = ""
    related_quote: str = ""
    related_location: str = ""
    question: str = ""  # уточняющий вопрос аналитику/заказчику, снимающий дефект
    duplicate_of: str = ""  # тот же дефект уже описан в другом замечании
    also: list[str] = field(default_factory=list)  # другие места, где проявляется этот дефект
    also_criteria: list[str] = field(default_factory=list)  # критерии склеенных дублей

    @property
    def all_criteria(self) -> list[str]:
        return [self.criterion] + [c for c in self.also_criteria if c != self.criterion]


@dataclass
class CriterionVerdict:
    criterion: str
    status: str  # соответствует | нарушение | неприменимо
    comment: str = ""


@dataclass
class RequirementCheck:
    rid: str
    verdicts: list[CriterionVerdict] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)


@dataclass
class SetCheck:
    verdicts: list[CriterionVerdict] = field(default_factory=list)
    findings: list[Finding] = field(default_factory=list)


@dataclass
class Question:
    qid: str
    text: str
    to: str = "аналитик"  # кому адресован: аналитик | бизнес-заказчик | архитектор | разработчик API | QA
    options: list[str] = field(default_factory=list)  # варианты ответа, если уместно
    fids: list[str] = field(default_factory=list)  # к каким замечаниям относится
    priority: str = "значительный"
    # обогащение (enrich.py): тема, риск, приоритет-ярлык, цитата, тип дефекта, дефолт
    topic: str = ""
    why: str = ""
    priority_label: str = ""  # блокер | важно | желательно
    quote: str = ""
    defect_types: list[str] = field(default_factory=list)
    default: str = ""


@dataclass
class Verdict:
    ready: str  # да | с оговорками | нет
    rationale: str
    fix_first: list[str] = field(default_factory=list)
    questions: list[Question] = field(default_factory=list)


@dataclass
class RunInfo:
    document_title: str
    document_path: str
    date: str
    model: str
    provider: str
    agent_version: str
    segmenter: str
    duration_s: float = 0.0
    llm_calls: int = 0
    warnings: list[str] = field(default_factory=list)  # что не удалось проверить моделью
    rendered_by: str = ""  # версия агента, перерендерившая отчёт из report.json (если отличается)


@dataclass
class Report:
    run: RunInfo
    requirements: list[Requirement]
    checks: list[RequirementCheck]
    set_check: SetCheck
    verdict: Verdict
    rejected: list[Finding] = field(default_factory=list)  # замечания без подтверждённой цитаты
    service: list[Requirement] = field(default_factory=list)  # служебные поля шаблона — не требования

    def all_findings(self, with_duplicates: bool = False) -> list[Finding]:
        out = [f for c in self.checks for f in c.findings]
        out += self.set_check.findings
        return out if with_duplicates else [f for f in out if not f.duplicate_of]

    def to_dict(self) -> dict:
        return asdict(self)
