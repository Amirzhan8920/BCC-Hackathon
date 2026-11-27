"""Нарезка документа на отдельные требования.

Два режима:
* rules — детерминированный разбор структуры (заголовки, пункты с ID, списки, строки таблиц,
  абзацы). Повторяемый результат, без обращения к модели.
* llm — модель выделяет требования сама (для неструктурированных документов).
  Все цитаты сверяются с исходником; явные ID из текста добавляются, если модель их пропустила.
"""
from __future__ import annotations

import re

from .models import Document, Requirement
from .quotes import QuoteIndex

ID_RE = re.compile(
    r"^\s*(?:[*\-•]\s+)?(?:\*\*)?\s*((?:[A-ZА-ЯЁ]{1,6}|FR|NFR|REQ)[-‑–]?\d+(?:\.\d+)*)\.?\s*(?:\*\*)?\.?\s*(.+)$"
)
HEADING_RE = re.compile(r"^(#{1,6})\s+(.*)$")
STATUS_LINE_RE = re.compile(r"^\*{0,2}[1-5]\d{2}\.\*{0,2}\s")
CONNECTIVES = {"или", "либо", "или же", "а также", "и"}
BULLET_RE = re.compile(r"^\s*(?:[*\-•]|(\d+)[.)])\s+(.*)$")
TABLE_SEP_RE = re.compile(r"^\|?\s*:?-{2,}")

# таблицы-шаблоны: их незаполненность — дефект набора, а не отдельные требования
SKIP_TABLE_SECTIONS = ("ревью требований", "блок согласующих", "лист согласования")
# разделы с метаданными
META_SECTIONS = ("общие сведения", "общие параметры")

KIND_BY_SECTION = [
    ("нефункциональ", "nonfunctional"),
    ("функциональ", "functional"),
    ("данн", "data"),
    ("интеграц", "integration"),
    ("критери", "acceptance"),
    ("тестир", "testing"),
    ("дизайн", "ui"),
    ("ui", "ui"),
    ("sequence", "integration"),
    ("bpmn", "process"),
    ("архитектур", "architecture"),
    ("цел", "goal"),
    ("парамет", "api"),
    ("ответ", "api"),
    ("статус", "api"),
    ("логика", "api"),
    ("правил", "api"),
    ("схема", "api"),
    ("rest", "api"),
    ("общие сведения", "meta"),
]


# служебные поля шаблона ТЗ: паспорт задачи и паспорт API-метода — это не требования
SERVICE_KEYS = ("controller", "url type", "gitlab project", "framework", "author", "developer")


EMPTY_RE = re.compile(r"^(не используются|не используется|не применяется|не требуется|нет|отсутству\w+|—|-)\.?$", re.I)
EXAMPLE_RE = re.compile(r"^(?:(?:или|либо)\s+)?(?:\*{0,2}\d{3}\*{0,2}\s*)?[{\[]", re.I)
DOCINFO_SECTIONS = ("ревью требований", "блок согласующих", "лист согласования", "история изменений")


def non_requirement(r: Requirement) -> str:
    """Почему фрагмент — не требование: служебное поле, пример, пустое значение, сведения о документе. '' — требование."""
    sec = r.section.split(" › ")[-1].lower()
    t = _clean(r.text).replace("`", "")
    if any(k in sec for k in META_SECTIONS[:1]):  # «общие сведения» — паспорт задачи
        return "служебное поле"
    first = t.split("|", 1)[0].strip().lower()
    if "общие параметры" in sec and first in SERVICE_KEYS:
        return "служебное поле"
    if EXAMPLE_RE.match(t):
        return "пример"
    if EMPTY_RE.match(t):
        return "пустое значение"
    if any(k in sec for k in DOCINFO_SECTIONS):
        return "сведения о документе"
    return ""


def is_service(r: Requirement) -> bool:
    return bool(non_requirement(r))


def split_service(reqs: list[Requirement]) -> tuple[list[Requirement], list[Requirement]]:
    """Отделяет не-требования и перенумеровывает: требования R-01…, прочее S-01… (kind = причина)."""
    main = [r for r in reqs if not non_requirement(r)]
    service = [r for r in reqs if non_requirement(r)]
    for i, r in enumerate(main, 1):
        r.rid = f"R-{i:02d}"
    for i, r in enumerate(service, 1):
        r.kind = non_requirement(r)
        r.rid = f"S-{i:02d}"
    return main, service


def _kind(section: str) -> str:
    s = section.split(" › ")[-1].lower()
    for key, kind in KIND_BY_SECTION:
        if key in s:
            return kind
    return "other"


def _clean(s: str) -> str:
    return re.sub(r"\s+", " ", s.replace("**", "")).strip()


def _split_sentences(text: str) -> list[str]:
    parts = re.split(r"(?<=[.!?])\s+(?=[A-ZА-ЯЁ«\"])", text.strip())
    return [p.strip() for p in parts if p.strip()]


def segment_rules(doc: Document) -> list[Requirement]:
    reqs: list[Requirement] = []
    stack: list[tuple[int, str]] = []
    counters: dict[str, int] = {}

    def section_path() -> str:
        # пропускаем заголовок документа (первый уровень), если он единственный
        names = [n for _, n in stack]
        if len(names) > 1 and stack[0][0] == 1:
            names = names[1:]
        return " › ".join(names) or "Без раздела"

    def add(doc_id: str, text: str, page: int | None, local_label: str | None = None):
        text = text.strip()
        # «…карты. 404» — номер кода, приклеившийся к абзацу (заголовок следующего примера)
        text = re.sub(r"(?<=[.!?])\s+\*{0,2}\d{3}\*{0,2}$", "", text)
        if not text or len(_clean(text)) < 3 or _clean(text).lower().strip(" :") in CONNECTIVES:
            return
        sec = section_path()
        if not doc_id:
            counters[sec] = counters.get(sec, 0) + 1
            doc_id = "—"
            label = local_label or f"абз. {counters[sec]}"
        else:
            label = None
        reqs.append(
            Requirement(
                rid="",
                doc_id=doc_id if label is None else f"— ({label})",
                section=sec,
                text=text,
                kind=_kind(sec),
                page=page,
            )
        )

    prev_header: list[str] | None = None  # заголовок таблицы, на которой закончилась прошлая страница
    prev_row = 0
    for page in doc.pages:
        lines = page.text.splitlines()
        first = next((x.strip() for x in lines if x.strip()), "")
        cont_table = prev_header is not None and first.startswith("|")
        i = 0
        # перенос пункта через границу страницы: страница начинается со строчной буквы
        if reqs and lines and lines[0].strip()[:1].islower() and not reqs[-1].text.rstrip().endswith((".", ":", ";")):
            cont = []
            while lines and lines[0].strip() and not HEADING_RE.match(lines[0].strip()):
                cont.append(lines.pop(0).strip())
            reqs[-1].text += " " + " ".join(cont)
        table_header: list[str] | None = None
        table_row = 0
        last_header: list[str] | None = None
        last_row = 0
        in_code = False
        code_buf: list[str] = []
        para_buf: list[str] = []

        def flush_para():
            nonlocal para_buf
            if not para_buf:
                return
            text = " ".join(x.strip() for x in para_buf)
            para_buf = []
            sec = section_path().lower()
            if "требован" in sec or "правил" in sec:
                for s in _split_sentences(text):
                    add("", s, page.number)
            else:
                add("", text, page.number)

        while i < len(lines):
            line = lines[i]
            st = line.strip()
            i += 1
            if st.startswith("```"):
                if in_code:
                    in_code = False
                    code = "\n".join(code_buf).strip()
                    code_buf = []
                    if code:
                        if reqs and reqs[-1].section == section_path():
                            reqs[-1].text += "\n" + code
                        else:
                            add("", code, page.number, "блок кода")
                else:
                    flush_para()
                    in_code = True
                continue
            if in_code:
                code_buf.append(line)
                continue
            if not st:
                flush_para()
                if table_header is not None:
                    last_header, last_row = table_header, table_row
                table_header = None
                continue
            if st == "---":
                flush_para()
                continue
            m = HEADING_RE.match(st)
            if m:
                flush_para()
                level = len(m.group(1))
                name = _clean(m.group(2))
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, name))
                table_header = None
                continue
            if st.startswith("|"):
                flush_para()
                cells = [c.strip() for c in st.strip("|").split("|")]
                if TABLE_SEP_RE.match(st.strip("|").strip()) and all(
                    re.fullmatch(r":?-{2,}:?", c.replace(" ", "")) or not c for c in cells
                ):
                    continue
                if table_header is None:
                    hdr = [_clean(c) for c in cells]
                    if cont_table and prev_header and len(cells) == len(prev_header):
                        # таблица продолжается с прошлой страницы: прежний заголовок и нумерация строк
                        cont_table = False
                        table_header, table_row = prev_header, prev_row
                        if hdr == prev_header:
                            continue  # заголовок повторён на новой странице
                    else:
                        cont_table = False
                        table_header = hdr
                        table_row = 0
                        continue
                sec_l = section_path().lower()
                if any(k in sec_l for k in SKIP_TABLE_SECTIONS):
                    continue
                table_row += 1
                vals = [_clean(c).replace("`", "") for c in cells]
                if not any(vals):
                    continue
                first = vals[0]
                label = f"табл., строка {table_row}" + (f" «{first[:40]}»" if first else "")
                add("", " | ".join(v or "—" for v in vals), page.number, label)
                reqs[-1].columns = [h.replace("`", "") for h in table_header]
                continue
            mid = ID_RE.match(st)
            if mid and re.search(r"\d", mid.group(1)) and not re.fullmatch(r"\d+", mid.group(1)):
                flush_para()
                body = [mid.group(2)]
                # продолжение пункта (перенос строки в PDF)
                while i < len(lines) and lines[i].strip() and not (
                    HEADING_RE.match(lines[i].strip())
                    or BULLET_RE.match(lines[i])
                    or ID_RE.match(lines[i].strip())
                    or lines[i].strip().startswith("|")
                ):
                    body.append(lines[i].strip())
                    i += 1
                add(mid.group(1).replace("‑", "-").replace("–", "-"), " ".join(body), page.number)
                continue
            mb = BULLET_RE.match(line)
            if mb and mb.group(1) and int(mb.group(1)) >= 100:
                mb = None  # «200. Ответ…» — код ответа, а не номер пункта списка
            if mb:
                flush_para()
                num = mb.group(1)
                body = [mb.group(2)]
                while i < len(lines) and lines[i].strip() and not (
                    HEADING_RE.match(lines[i].strip())
                    or BULLET_RE.match(lines[i])
                    or lines[i].strip().startswith("|")
                ):
                    body.append(lines[i].strip())
                    i += 1
                add("", " ".join(body), page.number, f"п. {num}" if num else None)
                continue
            if para_buf and (st.startswith("**") or STATUS_LINE_RE.match(st)):
                flush_para()  # строка с меткой кода ответа («**200.** …», «200. …») — отдельный пункт
            para_buf.append(st)
        flush_para()
        # таблица на конце страницы может продолжиться на следующей
        last_line = next((x.strip() for x in reversed(lines) if x.strip()), "")
        if last_line.startswith("|"):
            prev_header, prev_row = (table_header, table_row) if table_header is not None else (last_header, last_row)
        else:
            prev_header, prev_row = None, 0

    # документ-заголовок и вводный текст до первого раздела — не требования
    title_only = {doc.title}
    reqs = [
        r for r in reqs
        if (r.section != "Без раздела" and r.section not in title_only) or r.doc_id[:1] != "—"
    ]
    for n, r in enumerate(reqs, 1):
        r.rid = f"R-{n:02d}"
    return reqs


def explicit_ids(doc: Document) -> dict[str, str]:
    """Явные идентификаторы требований в тексте → строка с ними."""
    found: dict[str, str] = {}
    for line in doc.text.splitlines():
        m = ID_RE.match(line.strip())
        if m and re.search(r"\d", m.group(1)) and not re.fullmatch(r"\d+", m.group(1)):
            found.setdefault(m.group(1), _clean(m.group(2)))
    return found


def segment_llm(doc: Document, llm, index: QuoteIndex) -> list[Requirement]:
    from . import prompts

    data = llm.json(prompts.SEGMENT_SYSTEM, prompts.segment_user(doc.text))
    items = data.get("requirements", []) if isinstance(data, dict) else data
    reqs: list[Requirement] = []
    for it in items:
        quote = str(it.get("quote", "")).strip()
        if not quote:
            continue
        hit = index.find(quote)
        if hit is None:
            continue  # модель выдумала формулировку — не берём
        reqs.append(
            Requirement(
                rid="",
                doc_id=str(it.get("doc_id") or "—"),
                section=str(it.get("section") or "Без раздела"),
                text=hit.text,
                kind=str(it.get("kind") or "other"),
                page=hit.page,
            )
        )
    have = {r.doc_id for r in reqs}
    for doc_id, text in explicit_ids(doc).items():
        if doc_id not in have:
            hit = index.find(text)
            reqs.append(
                Requirement("", doc_id, "Добавлено по явному ID", text, "other", hit.page if hit else None)
            )
    for n, r in enumerate(reqs, 1):
        r.rid = f"R-{n:02d}"
    return reqs
