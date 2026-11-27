"""Детерминированные правила. Работают без модели, дают подсказки модели и страхуют от пропусков.

Каждое правило возвращает замечание с дословной цитатой строки документа.
"""
from __future__ import annotations

import re

from .models import Document, Finding, Requirement
from .quotes import norm

VAGUE = re.compile(
    r"(?<![\w-])(быстро|своевременн\w*|удобн\w*|оптимальн\w*|достаточн\w*|по возможности|"
    r"при необходимости|и т\.\s?д\.?|и т\.\s?п\.?|и тому подобное|как правило|максимально|"
    r"интуитивн\w*|надёжн\w*|надежн\w*|гибк\w*|в разумн\w*|приемлем\w*|эффективн\w*|"
    r"современн\w*|дружелюбн\w*|и др\.|прочее|в основном|обычно|желательно|по умолчанию)(?![\w-])",
    re.I,
)
PLACEHOLDER = re.compile(
    r"(TBD|TODO|уточняется|будет уточнен\w*|заполняются\s+\w+|не заполнен\w*|отметки не проставлены|"
    r"Да / Нет|\?\?\?)",
    re.I,
)
# мелкая/крупная единица одной валюты: (мелкая, крупная, подпись)
UNIT_PAIRS = [
    (r"тиын\w*", r"(тенге|₸|KZT)", "тиыны и тенге"),
    (r"копе(?:йк|ек)\w*", r"(рубл\w*|₽|RUB)", "копейки и рубли"),
    (r"цент\w*", r"(доллар\w*|\$|USD)", "центы и доллары"),
]
TIME_LIMIT = re.compile(r"в течение\s+(?:\d+\s+)?(?:секунд\w*|минут\w*|час\w*|мс|миллисекунд\w*)", re.I)


def _strip_md(line: str) -> str:
    s = line.strip()
    s = re.sub(r"^#{1,6}\s+", "", s)
    s = re.sub(r"^[*\-•]\s+", "", s)
    return s.replace("**", "").replace("`", "").strip()


def _context(line: str, m: re.Match, width: int = 70) -> str:
    s = _strip_md(line)
    pos = s.lower().find(m.group(0).lower())
    if pos < 0:
        return s[:width * 2]
    a = max(0, pos - width)
    b = min(len(s), pos + len(m.group(0)) + width)
    # обрезаем по словам
    if a > 0:
        a = s.find(" ", a) + 1
    if b < len(s):
        sp = s.rfind(" ", 0, b)
        b = sp if sp > pos else b
    return s[a:b].strip(" |")


def _cell_quote(line: str, needle: str) -> str:
    """Для строки таблицы — цитата из ячейки, где найдено совпадение, плюс первая ячейка."""
    cells = [c.strip().replace("**", "").replace("`", "") for c in line.strip().strip("|").split("|")]
    for c in cells:
        if needle.lower() in c.lower():
            return c
    return " ".join(cells)[:160]


def run_rules(doc: Document, reqs: list[Requirement]) -> list[Finding]:
    out: list[Finding] = []
    text = doc.text
    lines = text.splitlines()

    # контекст заголовков: для каждой строки — ближайший заголовок
    heading_for: list[str] = []
    cur = ""
    for ln in lines:
        m = re.match(r"^#{1,6}\s+(.*)", ln.strip())
        if m:
            cur = m.group(1).replace("**", "").strip()
        heading_for.append(cur)
    skip_vague = ("ревью требований", "блок согласующих")

    in_code = False
    checklist_done = False
    for i, ln in enumerate(lines):
        st = ln.strip()
        if st.startswith("```"):
            in_code = not in_code
            continue
        if in_code or not st or re.match(r"^\|?\s*:?-{3}", st):
            continue
        sec = heading_for[i].lower()
        # 1. размытые формулировки
        if not any(k in sec for k in skip_vague) and not st.startswith("#"):
            for m in VAGUE.finditer(st):
                word = m.group(0)
                if word.lower() == "по умолчанию":
                    continue  # обычно это нормальная формулировка
                q = _cell_quote(st, word) if st.startswith("|") else _context(st, m)
                out.append(
                    Finding(
                        criterion="Однозначность",
                        severity="значительный",
                        quote=q,
                        problem=f"Размытое слово «{word}» допускает разные толкования и не даёт критерия проверки.",
                        recommendation="Заменить на измеримое условие (число, диапазон, перечень).",
                        question=f"Что конкретно означает «{word}» здесь: какое число, диапазон или перечень?",
                        source="rule",
                    )
                )
        # 2. заглушки и незаполненные поля
        for m in PLACEHOLDER.finditer(st):
            q = _cell_quote(st, m.group(0)) if st.startswith("|") else _context(st, m)
            if any(norm(q) == norm(f.quote) for f in out):
                continue
            if "да / нет" in m.group(0).lower():
                # незаполненный чек-лист — одно замечание на весь чек-лист
                if checklist_done:
                    continue
                checklist_done = True
                q = _cell_quote(st, "")
                q = [c for c in (x.strip() for x in st.strip("|").split("|")) if c][0].replace("**", "")
                out.append(
                    Finding(
                        criterion="Полнота набора",
                        severity="значительный",
                        quote=q,
                        problem="Чек-лист ревью не заполнен: во всех пунктах оставлены варианты шаблона «Да / Нет». "
                        "Не подтверждены пункты: " + "; ".join(_unchecked_items(lines)) + ".",
                        recommendation="Пройти чек-лист и проставить отметки с примечаниями.",
                        question="Кто проводит ревью по чек-листу и когда будут проставлены отметки?",
                        scope="set",
                        source="rule",
                    )
                )
                continue
            out.append(
                Finding(
                    criterion="Полнота набора",
                    severity="значительный",
                    quote=q,
                    problem="Раздел или поле не заполнено (заглушка шаблона).",
                    recommendation="Заполнить раздел или явно указать «не требуется» с обоснованием.",
                    question=(f"Кто и к какому сроку заполнит «{q}», или это не требуется для этой задачи?"
                              if len(q) <= 50 else "Кто и к какому сроку заполнит этот раздел, или он не требуется?"),
                    scope="set",
                    source="rule",
                )
            )
        # 3. значение-прочерк в таблице параметров
        if st.startswith("|"):
            cells = [c.strip().replace("**", "") for c in st.strip("|").split("|")]
            if len(cells) == 2 and cells[1] in ("—", "-", "", "–") and cells[0]:
                out.append(
                    Finding(
                        criterion="Полнота набора",
                        severity="значительный",
                        quote=f"{cells[0]} | {cells[1]}" if cells[1] else cells[0],
                        problem=f"Поле «{cells[0]}» не заполнено.",
                        recommendation="Указать значение или причину отсутствия.",
                        question=f"Какое значение у поля «{cells[0]}» и когда оно появится?",
                        scope="set",
                        source="rule",
                    )
                )
            for c in cells:
                if re.search(r"Prod:\s*[—–-]\s*$", c.replace("`", "")):
                    out.append(
                        Finding(
                            criterion="Полнота",
                            severity="значительный",
                            quote=c.replace("`", "").strip()[-40:].strip(" ."),
                            problem="Не указан адрес для продуктивной среды.",
                            recommendation="Указать Prod URL или зафиксировать, когда он будет определён.",
                            question="Какой адрес метода в продуктивной среде?",
                            source="rule",
                        )
                    )
        # 4. ограничение по времени без условий измерения
        for m in TIME_LIMIT.finditer(st):
            if "%" in st or "процент" in st.lower() or "перцентил" in st.lower():
                continue
            out.append(
                Finding(
                    criterion="Проверяемость",
                    severity="значительный",
                    quote=_context(st, m),
                    problem="Ограничение по времени без условий измерения: от какого события отсчёт, "
                    "до какого (передано/доставлено), при какой нагрузке и для какой доли событий.",
                    recommendation="Например: «95% событий обрабатываются не позже 60 с с момента получения, "
                    "при нагрузке до N событий/с, время измеряется по меткам сервиса».",
                    question="От какого события и до какого считается время, для какой доли событий (95%, 99%?) "
                    "и при какой нагрузке?",
                    source="rule",
                )
            )

    low = text.lower()
    # 5. разные единицы одной величины (мелкая/крупная денежная единица) без правила пересчёта
    for small, big, pair in UNIT_PAIRS:
        ms = re.search(rf"[^,.;:\n|]*{small}[^,.;:\n|]*", text, re.I)
        if ms and re.search(big, text, re.I):
            out.append(
                Finding(
                    criterion="Непротиворечивость",
                    severity="значительный",
                    quote=ms.group(0).strip(),
                    problem=f"Суммы указаны в разных единицах ({pair}) без правила пересчёта и округления.",
                    recommendation="Зафиксировать единую единицу хранения и сравнения или явное правило конвертации.",
                    question=f"В каких единицах ({pair}) хранятся и сравниваются суммы и как округляется дробная часть?",
                    scope="set",
                    source="rule",
                )
            )
    # 6. REST: изменение состояния через GET
    mget = re.search(r"REST type\W+GET", text, re.I)
    if mget:
        verbs = (re.search(r"/[\w/]*(save|create|update|delete|set|add|remove|cancel|reset)\w*", text, re.I)
                 or re.search(r"(сохранени|изменени|создани|удалени|отмен|сброс)\w*", text, re.I))
        if verbs:
            out.append(
                Finding(
                    criterion="Корректность",
                    severity="критичный",
                    quote=re.sub(r"\*\*", "", mget.group(0)).replace("**", ""),
                    related_quote=verbs.group(0).strip("/").split("/")[-1],
                    problem="Метод изменяет данные, но объявлен как GET: GET должен быть безопасным и "
                    "идемпотентным, параметры попадают в URL и логи.",
                    recommendation="Использовать POST/PUT с телом запроса.",
                    question="Какой метод использовать для изменяющей операции (сохранение, отмена, сброс, удаление): POST, PUT или DELETE? GET должен только читать.",
                    scope="set",
                    source="rule",
                )
            )
    # 7. Content-Type json при отсутствии тела
    if re.search(r"application/json", text) and re.search(r"тело не используется", low):
        out.append(
            Finding(
                criterion="Непротиворечивость",
                severity="незначительный",
                quote="Тело не используется",
                related_quote="application/json",
                problem="Указан Content-Type application/json, но тело запроса не используется.",
                recommendation="Убрать Content-Type или перенести параметры в JSON-тело.",
                question="Параметры передаются в query или в JSON-теле запроса?",
                scope="set",
                source="rule",
            )
        )
    # 8. ошибка внутри успешного кода: цитата — реальная строка документа с признаком ошибки
    for m in re.finditer(r"#{2,6}\s*(2\d\d)\.[^\n]*\n(.*?)(?=\n#{2,6}\s|\Z)", text, re.S):
        code = m.group(1)
        err = re.search(r'[^\n]*"(?:result|status)"\s*:\s*"(?:ERROR|FAIL\w*)"[^\n]*', m.group(2), re.I)
        if err:
            out.append(
                Finding(
                    criterion="Непротиворечивость",
                    severity="критичный",
                    quote=err.group(0).strip().strip("`"),
                    problem=f"Ответ с признаком ошибки описан в разделе успешного кода {code}, хотя для неверных параметров есть код 4xx.",
                    recommendation="Определить один способ сообщать об ошибке валидации (например, 400 + message).",
                    question=f"Какой HTTP-код возвращается при ошибке валидации: {code} с признаком ошибки в теле или 400?",
                    scope="set",
                    source="rule",
                )
            )
    # 9. заголовок кода не совпадает с возвращаемым кодом
    for m in re.finditer(r"#{2,6}\s*(\d{3})\.[^\n]*\n(.*?)(?=\n#{2,6}\s|\Z)", text, re.S):
        code = m.group(1)
        other = re.search(r"возвращается\s+(\d{3})", m.group(2))
        if other and other.group(1) != code:
            sent = re.search(r"[^\n.]*возвращается\s+\d{3}[^\n.]*", m.group(2)).group(0).strip()
            out.append(
                Finding(
                    criterion="Непротиворечивость",
                    severity="значительный",
                    quote=sent,
                    problem=f"В разделе кода {code} описан возврат кода {other.group(1)}.",
                    recommendation="Выбрать один код и описать его в своём разделе.",
                    question=f"Какой код верный для этого случая: {code} или {other.group(1)}, и в каком разделе его описать?",
                    scope="set",
                    source="rule",
                )
            )
    # 10. пустые разделы: заголовок, за которым сразу следующий заголовок того же/высшего уровня
    for i, ln in enumerate(lines):
        m = re.match(r"^(#{2,6})\s+(.*)", ln.strip())
        if not m:
            continue
        j = i + 1
        while j < len(lines) and not lines[j].strip():
            j += 1
        if j < len(lines):
            n = re.match(r"^(#{2,6})\s+", lines[j].strip())
            if n and len(n.group(1)) <= len(m.group(1)):
                out.append(
                    Finding(
                        criterion="Полнота набора",
                        severity="значительный",
                        quote=m.group(2).replace("**", "").strip(),
                        problem="Раздел пустой.",
                        recommendation="Заполнить раздел или удалить с пояснением.",
                        question=f"Что должно быть в разделе «{m.group(2).replace('**', '').strip()[:60]}»?",
                        scope="set",
                        source="rule",
                    )
                )

    # 11. неединичные требования с явным ID (много предложений)
    for r in reqs:
        if r.doc_id and not r.doc_id.startswith("—"):
            sentences = [s for s in re.split(r"(?<=[.!?])\s+", r.text) if len(s) > 10]
            if len(sentences) >= 3:
                out.append(
                    Finding(
                        criterion="Единичность",
                        severity="незначительный",
                        quote=sentences[0].rstrip("."),
                        rids=[r.rid],
                        problem=f"В {r.doc_id} объединено {len(sentences)} самостоятельных утверждения — "
                        "их сложно трассировать и проверять по отдельности.",
                        recommendation=f"Разбить на {r.doc_id}.1, {r.doc_id}.2 … по одному условию в каждом.",
                        source="rule",
                    )
                )
    return out


def _unchecked_items(lines: list[str]) -> list[str]:
    """Первые ячейки строк чек-листа, где оставлен шаблон «Да / Нет» (каждый пункт — отдельная непроверенная гарантия)."""
    out = []
    for ln in lines:
        st = ln.strip()
        if st.startswith("|") and re.search(r"Да / Нет", st):
            first = next((c.strip().replace("**", "") for c in st.strip("|").split("|") if c.strip()), "")
            if first and first not in out:
                out.append(first[:90])
    return out


def _find_line(lines: list[str], needle: str) -> str:
    for ln in lines:
        if needle in ln.lower():
            s = _strip_md(ln)
            pos = s.lower().find(needle)
            a = max(0, pos - 60)
            if a:
                a = s.find(" ", a) + 1
            return s[a : pos + 40].rsplit(" ", 1)[0] if len(s) > pos + 40 else s[a:]
    return needle
