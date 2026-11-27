"""Агент 2a — детерминированные детекторы по 8 типам дефектов (+ банковский пакет в domain_bank.py).

Каждый детектор возвращает Defect с дословным span и rule_id. По rule_id генератор вопросов
берёт шаблон вопроса (questions.py). Правила общие для любого требования — не подогнаны под
конкретные записи датасета; настраивались только на dev-сплите.
"""
from __future__ import annotations

import re
from typing import Iterable

from ..schemas import Defect
from .parser import NUM, Parsed, parse, to_float

# --- лексиконы
VAGUE = {
    # слово -> (тип дефекта-спутник или None, класс величины для вопроса)
    r"быстр\w*": "time", r"оперативн\w*": "time", r"своевременн\w*": "time", r"мгновенн\w*": "time",
    r"незамедлительн\w*": "time", r"периодическ\w*": "period", r"регулярн\w*": "period",
    r"удобн\w*": "ux", r"интуитивн\w*": "ux", r"дружелюбн\w*": "ux", r"понятн\w*": "ux",
    r"большое количество": "volume", r"больш\w+ объ[её]м\w*": "volume", r"много\b": "volume",
    r"несколько\b": "volume", r"достаточн\w*": "volume",
    r"надёжн\w*": "quality", r"надежн\w*": "quality", r"эффективн\w*": "quality", r"оптимальн\w*": "quality",
    r"хорош\w+": "criterion", r"плох\w+": "criterion", r"подозрительн\w+": "criterion",
    r"при необходимости": "criterion", r"по возможности": "criterion", r"как правило": "criterion",
    r"и т\.\s?д\.?": "list", r"и т\.\s?п\.?": "list", r"и др\.": "list", r"и далее": "list",
    r"в зависимости от": "criterion", r"но больше": "criterion", r"но меньше": "criterion", r"в течение операционного дня": "time",
    r"в полночь": "tz", r"высок\w+ доступност\w*": "quality",
}
VAGUE_RE = re.compile(r"(?<![\w-])(" + "|".join(VAGUE) + r")(?![\w-])", re.I)
# размытые метрики качества — ещё и нетестируемость
UNTESTABLE_VAGUE = {"ux", "quality", "volume"}
UNTESTABLE_EXTRA_RE = re.compile(r"(?<![\w-])(при плохом интернете|плохой связи|под нагрузкой|без задержек|без сбоев)(?![\w-])", re.I)
PERF_LIMIT_RE = re.compile(
    rf"((?:не более|не позднее|не дольше|в течение|за|до)\s+(?:{NUM}\s*(?:мс|миллисекунд\w*|секунд\w*|сек\b|минут\w*|с\b)|минуты|минуту))",
    re.I,
)
PERF_VERB_RE = re.compile(r"(ответ|загруж|переда|отправ|блокир|зачисл|обраб|доставл|формир|выполня)", re.I)
PLACEHOLDER_RE = re.compile(
    r"(TBD|TODO|уточняется|будет уточнен\w*|заполня\w+ \w+|не заполнен\w*|не отмечено|отметки не проставлены|"
    r"\?\?\?|:\s*—|Да / Нет|пуст\b)",
    re.I,
)
REFERENCE_RE = re.compile(
    r"((?:рассчитывается |определяется |формируется |выполняется )?(?:по|согласно)\s+(?:действующим\s+)?"
    r"(?:тариф\w*|требовани\w+ \w+|регламент\w*|политик\w*|методик\w*|договор\w*|внутренн\w+ \w+))",
    re.I,
)
UNREALISTIC_RE = re.compile(
    r"(?<![\w.,])(100\s*%(?:\s+\w+){0,3}(?:\s+без ложных срабатываний)?|всегда без ошибок|без ошибок|никогда не\s+\w+|"
    r"на всех устройствах|любых устройствах|в любое время без ограничений|без каких-либо ограничений|"
    r"нулев\w+ (?:простоя|задержк\w*)|без ложных срабатываний|без (?:каких-либо )?сбоев)",
    re.I,
)
TERM_GROUPS = [
    ("клиент", [r"клиент\w*", r"пользовател\w*", r"юзер\w*", r"заёмщик\w*", r"заемщик\w*", r"держател\w*"]),
    ("перевод", [r"перевод\w*", r"платёж\w*", r"платеж\w*"]),
    ("операция", [r"операци\w*", r"транзакци\w*"]),
    ("депозит", [r"депозит\w*", r"вклад\w*"]),
    ("единицы суммы", [r"тиын\w*", r"тенге|₸"]),
    ("тип поля", [r"\binteger\b", r"\bstring\b"]),
]
EDGE_TRIGGERS = [
    # (шаблон, rule_id) — общие банковские понятия, у которых обычно есть ошибки/границы/статусы.
    # Не содержат формулировок из датасета: срабатывают на понятие, а не на фразу.
    (r"((?:на |обо |о )?(?:все|всех|любы[ех])\s+(?:покупк|операци|транзакци|платеж|платёж)\w*)", "edge.all"),
    (r"(\w+ в очеред\w+|очеред\w+)", "edge.queue"),
    (r"(отмен\w+(?: \w+){0,2}(?: в течение [^.;,]+)?)", "edge.cancel"),
    (r"(\w+ блокиру(?:ется|ются))", "edge.block"),
    (r"((?:вход|авторизаци|аутентификаци)\w*[\w ]{0,40}?(?:PIN|ПИН|биометри|парол)\w*(?:[\w-]*)?(?: или (?:PIN|ПИН|биометри|парол)\w*)?)", "edge.auth"),
    (r"((?:идентификаци|верификаци)\w*[^.;,]{0,50})", "edge.kyc"),
    (r"((?:решени|одобрени)\w*[^.;]{0,50}автоматическ\w*|автоматическ\w* (?:решени|одобр)\w*)", "edge.auto"),
    (r"((?:пере)?выпуст\w* карт\w*|(?:пере)?выпуск карт\w*)", "edge.lifecycle"),
    (r"(за (?:выбранный|указанный|любой) период|за период)", "edge.period"),
    (r"(по номеру (?:телефона|карты|счёта|счета))", "edge.recipient"),
    (r"(возврат\w*[^.;]{0,50})", "edge.refund"),
    (r"([\w ]{0,20}\b0 или 1\b|переключател\w+)", "edge.toggle"),
    (r"((?:активн|действующ)\w+ карт\w*(?: \w+)?)", "edge.state"),
    (r"(при изменении (?:порог|лимит|тариф|настро)\w*)", "edge.change"),
    (r"((?:межбанковск|внешн|международн)\w* (?:перевод|платеж|платёж)\w*)", "edge.cutoff"),
    (r"((?:суточн|дневн|месячн|ежедневн)\w* лимит\w*[^—.;,]{0,40})", "edge.limit_period"),
]
EDGE_GUARD_RE = re.compile(r"(если\b|в случае|иначе|при недоступ|при ошибк|отклон|недоступ|не более|не чаще|кроме|исключ|причин)", re.I)
SAME_BUT_RE = re.compile(r"(так\w+ же,? как [^,.;]+,? но [\w ]+)", re.I)
# пары антонимов для противоречий между требованиями одной темы
ANTONYMS = [
    (r"(сразу после [\w ]+|сразу|немедленно)", r"(через \d+ час\w*[\w ]*|через \d+ дн\w*[\w ]*)", "timing"),
    (r"(хран\w+ бессрочно|бессрочно)", r"(удаля\w+ через \d+ (?:год|лет)[\w ]*)", "retention"),
    (r"(без ограничений)", r"(требу\w+ [\w ]{0,25}подтвержд\w*(?: [\w-]+)?|только после [\w ]+|запрещ\w+)", "restriction"),
    (r"(в любой день|в любое время)", r"(только в [\w ]+)", "schedule"),
    (r"(максимум один [\w ]+|не более одного [\w ]+|только один [\w ]+)", r"(независимо от [\w ]+|каждый раз)", "count"),
]
TOPIC_STOP = {"клиент", "клиента", "система", "должна", "может", "после", "через", "только", "более", "менее", "всех", "любой"}


def _span(text: str, m: re.Match, group: int = 1) -> str:
    return m.group(group).strip(" ,.;:")


TRAIL_RE = re.compile(r"(?:\s+(?:не|ни|и|или|а|но|в|во|на|по|с|со|при|для|от|до|что|как|к|у|о|об|из))+$", re.I)


def _d(type_, span, sev, expl, rule_id, **kw) -> Defect:
    span = TRAIL_RE.sub("", span.strip(" ,.;:")) or span  # «отменить запись не» → «отменить запись»
    return Defect(type=type_, span=span, severity=sev, explanation=expl, source="rule", rule_id=rule_id, **kw)


def _phrase(text: str, m: re.Match, words: int = 2) -> str:
    """Размытое слово + до N следующих слов (до знака препинания): «хорошей платёжной дисциплине»."""
    tail = re.match(r"((?:\s+(?:и\s+)?[\w-]+){0,%d})" % words, text[m.end(1):])
    ph = (m.group(1) + (tail.group(1) if tail else "")).strip()
    return re.sub(r"\s+(и|или|а|в|на|по|с|при|для)$", "", ph)


def detect_ambiguity(p: Parsed) -> list[Defect]:
    out = []
    for m in VAGUE_RE.finditer(p.text):
        w = m.group(1)
        cls = next(v for k, v in VAGUE.items() if re.fullmatch(k, w, re.I))
        if cls == "tz" and re.search(r"(по времени|UTC|Алмат|Астан|GMT)", p.text, re.I):
            continue
        sev = "critical" if cls in ("criterion", "period") else ("minor" if cls in ("list", "tz") else "major")
        span = _phrase(p.text, m) if cls in ("criterion", "ux", "time", "volume", "quality") else w
        if any(span in d.span for d in out):
            continue
        out.append(_d("ambiguity", span, sev, f"«{w}» допускает разные толкования: нет числа, перечня или критерия.",
                      f"amb.{cls}", anchor=w))
    # время суток без часового пояса
    for m in re.finditer(r"\b(в \d{1,2}:\d{2})\b", p.text):
        if not re.search(r"(по времени|UTC|Алмат|Астан|GMT)", p.text, re.I):
            out.append(_d("ambiguity", m.group(1), "minor", "Время указано без часового пояса.", "amb.tz"))
    return out


def detect_untestable(p: Parsed) -> list[Defect]:
    out = []
    for m in VAGUE_RE.finditer(p.text):
        w = m.group(1)
        cls = next(v for k, v in VAGUE.items() if re.fullmatch(k, w, re.I))
        if cls in UNTESTABLE_VAGUE or (cls == "time" and w.lower().startswith(("быстр", "оператив"))):
            span = _phrase(p.text, m)
            if any(span in d.span for d in out):
                continue
            out.append(_d("untestable", span, "major", f"«{w}» нельзя объективно проверить тестом.", f"unt.{cls}", anchor=w))
    for m in UNTESTABLE_EXTRA_RE.finditer(p.text):
        out.append(_d("untestable", m.group(1), "major", "Условие проверки не определено измеримо.", "unt.env"))
    if not p.has_percentile and PERF_VERB_RE.search(p.text):
        for m in PERF_LIMIT_RE.finditer(p.text):
            out.append(_d("untestable", m.group(1), "major",
                          "Предел времени без перцентиля, нагрузки и точки измерения — нельзя однозначно принять.",
                          "unt.perf"))
            break
    for m in PLACEHOLDER_RE.finditer(p.text):
        if re.search(r"тестир", p.text, re.I):
            out.append(_d("untestable", m.group(1).strip(": "), "major", "Нет сценариев и критериев тестирования.", "unt.placeholder"))
            break
    return out


def detect_incompleteness(p: Parsed) -> list[Defect]:
    out = []
    empty_fields, first = [], None
    for m in PLACEHOLDER_RE.finditer(p.text):
        s = m.group(1).strip()
        if s.startswith(":"):
            # «Prod: —» — берём ключ слева; все пустые поля — одно замечание
            left = re.search(r"([\w-]+)\s*:\s*—", p.text[max(0, m.start() - 30): m.end()])
            if left:
                empty_fields.append(left.group(1))
                first = first or f"{left.group(1)}: —"
            continue
        # заглушка с началом предложения: «Документ (версия/дата) в источнике не заполнен»
        start = max(p.text.rfind(".", 0, m.start()), p.text.rfind(";", 0, m.start())) + 1
        clause = p.text[start:m.end()].strip()
        s = clause if 0 < len(clause) <= 90 else s
        out.append(_d("incompleteness", s, "critical", "Поле или раздел не заполнены (заглушка).", "inc.placeholder"))
    if first:
        out.append(_d("incompleteness", first, "critical", "Пустые поля: " + ", ".join(empty_fields) + ".", "inc.fields"))
    for m in REFERENCE_RE.finditer(p.text):
        out.append(_d("incompleteness", _span(p.text, m), "major",
                      "Ссылка на внешний документ без самих правил: требование нельзя реализовать по тексту.", "inc.reference"))
    # короткое требование без чисел и условий: «Клиент может устанавливать лимиты по карте.»
    if p.words <= 9 and not p.has_measurable and not p.has_condition and len(p.sentences) == 1:
        m = re.search(r"(?:может|должн\w+|поддерживает|выполняется|проходит)?\s*([^.]+?)\.?$", p.text)
        verb = re.search(r"((?:может |должн\w+ )?\w+(?:ет|ют|ит|ят|ется|ются|ться|ть)\b.*?)\.?$", p.text)
        span = (verb.group(1) if verb else (m.group(1) if m else p.text)).strip(" .")
        out.append(_d("incompleteness", span[:150], "major",
                      "Требование без параметров, границ и условий: непонятно, что именно реализовать.", "inc.short"))
    for m in re.finditer(r"(\d\s*или\s*\d{3})", p.text):  # «200 или 201»
        out.append(_d("incompleteness", m.group(1), "minor", "Перечислены коды/значения, не описанные дальше.", "inc.codes"))
    return out


def detect_unrealistic(p: Parsed) -> list[Defect]:
    out = []
    for m in UNREALISTIC_RE.finditer(p.text):
        s = m.group(1).strip()
        if re.match(r"100\s*%", s) and re.search(r"(доля|не менее 100|100 % предоплат)", p.text, re.I):
            continue
        out.append(_d("unrealistic", s, "critical" if "100" in s or "без ошибок" in s else "major",
                      "Абсолютная цель недостижима и не принимается тестом.", "unr.absolute"))
    return out


def detect_inconsistent_terms(p: Parsed) -> list[Defect]:
    out = []
    for name, pats in TERM_GROUPS:
        hits = []
        for pat in pats:
            m = re.search(rf"(?<![\w-])({pat})(?![\w-])", p.text, re.I)
            if m:
                hits.append(m)
        if len(hits) >= 2:
            if name == "тип поля" and not re.search(r"\b(\w+)\b[^.;]*\binteger\b.*\b\1\b[^.;]*\bstring\b", p.text, re.S):
                continue
            last = max(hits, key=lambda m: m.start())
            # span — фраза вокруг второго термина
            seg = re.search(rf"((?:[\w-]+\s+){{0,2}}{re.escape(last.group(1))}(?:\s+[\w-]+){{0,2}})", p.text)
            span = (seg.group(1) if seg else last.group(1)).strip(" —:;")
            sev = "critical" if name == "единицы суммы" else ("major" if name == "тип поля" else "minor")
            out.append(_d("inconsistent_terms", span, sev,
                          f"Одна сущность названа по-разному: {', '.join(h.group(1) for h in hits)}.", f"term.{name}"))
    return out


def detect_edge_cases(p: Parsed) -> list[Defect]:
    out = []
    guarded = bool(EDGE_GUARD_RE.search(p.text))
    for pat, rid in EDGE_TRIGGERS:
        m = re.search(pat, p.text, re.I)
        if not m:
            continue
        if guarded and rid not in ("edge.refund", "edge.change", "edge.toggle", "edge.block", "edge.queue", "edge.state"):
            continue
        if rid == "edge.recipient" and re.search(r"(₸|лимит|сумм)", p.text, re.I):
            continue
        out.append(_d("missing_edge_cases", _span(p.text, m), "major",
                      "Не описаны ошибки, границы или альтернативные сценарии.", rid))
    return out


def detect_contradiction(p: Parsed, context: Iterable[tuple[str, str]] = ()) -> list[Defect]:
    out = []
    t = p.text
    m = SAME_BUT_RE.search(t)
    if m:
        out.append(_d("contradiction", m.group(1).strip(), "critical", "Утверждение противоречит само себе.", "con.self"))
    # антонимы внутри одного требования: «не более одного …» и «… независимо от …», «бессрочно» и «удаляются через N лет»
    for a, b, kind in ANTONYMS:
        if kind not in ("count", "retention"):
            continue
        ma, mb = re.search(a, t, re.I), re.search(b, t, re.I)
        if ma and mb and (ma.end() <= mb.start() or mb.end() <= ma.start()):
            out.append(_d("contradiction", ma.group(1).strip(), "critical",
                          f"Противоречит другой части этого же требования: «{mb.group(1).strip()}».", f"con.self.{kind}",
                          related_span=mb.group(1).strip()))
    # API: изменение данных через GET, ошибка с кодом 200, 403 → 404, JSON при пустом теле
    if re.search(r"\bGET\b", t) and re.search(r"(сохран|измен|созда|удал|отмен|сброс|обнов|save|create|update|delete|remove|cancel|reset|set)", t, re.I):
        g = re.search(r"((?:REST type|метод)\W*GET)", t, re.I) or re.search(r"(GET)", t)
        out.append(_d("contradiction", g.group(1), "critical", "Изменение данных объявлено через GET.", "con.get"))
    if re.search(r"\b200\b", t) and re.search(r"ERROR", t):
        e = re.search(r"(\{[^}]*ERROR[^}]*\})", t) or re.search(r"(ERROR)", t)
        out.append(_d("contradiction", e.group(1), "critical", "Ошибка возвращается с кодом успеха 200.", "con.error200"))
    m403 = re.search(r"403", t) and re.search(r"([^.;:]*возвращается 404)", t)
    if m403:
        out.append(_d("contradiction", m403.group(1).strip(), "major", "Раздел 403 описывает ответ 404.", "con.403"))
    if re.search(r"application/json", t) and re.search(r"тело не используется", t, re.I):
        out.append(_d("contradiction", "Content-Type: application/json" if "Content-Type: application/json" in t else "application/json",
                      "minor", "Content-Type задан для неиспользуемого тела.", "con.json"))
    # с требованиями контекста: та же тема + антонимы или разные суммы
    words = _topic_words(t)
    for cid, ctext in context:
        cw = _topic_words(ctext)
        overlap = len(words & cw)
        if overlap < 1:
            continue
        for a, b, kind in ANTONYMS:
            for mine, theirs in ((a, b), (b, a)):
                mm, mt = re.search(mine, t, re.I), re.search(theirs, ctext, re.I)
                if mm and mt:
                    out.append(_d("contradiction", mm.group(1).strip(), "critical",
                                  f"Противоречит требованию {cid}: «{mt.group(1).strip()}».", f"con.ctx.{kind}",
                                  related_id=cid, related_span=mt.group(1).strip()))
        am, ac = _amounts(t), _amounts(ctext)
        if overlap >= 2 and am and ac and not (set(am) & set(ac)) and re.search(r"(максимальн|до \d|не более|одной операци|одного)", t + ctext, re.I):
            mm = re.search(rf"([^.;]{{0,40}}{NUM}\s*₸[^.;]{{0,20}})", t)
            mc = re.search(rf"([^.;]{{0,30}}{NUM}\s*₸)", ctext)
            if mm:
                out.append(_d("contradiction", mm.group(1).strip(" ,"), "critical",
                              f"Сумма расходится с требованием {cid}.", "con.ctx.amount", related_id=cid,
                              related_span=mc.group(1).strip(" ,") if mc else None))
    return _uniq(out)


def _amounts(t: str) -> list[float]:
    out = []
    for m in re.finditer(rf"({NUM})\s*₸", t):
        try:
            out.append(to_float(m.group(1)))
        except ValueError:
            pass
    return out


TOPIC_SYN = {"логи": "журна", "лог": "журна", "иин": "персо", "телеф": "персо", "транз": "опера", "платё": "перев",
             "плате": "перев", "вклад": "депоз", "юзер": "клиен", "польз": "клиен"}


def _topic_words(t: str) -> set[str]:
    ws = {w[:5] for w in re.findall(r"[а-яёa-z]{3,}", t.lower()) if w not in TOPIC_STOP and len(w) >= 4 or w in ("иин", "лог")}
    return {TOPIC_SYN.get(w, TOPIC_SYN.get(w[:4], w)) for w in ws}


def _uniq(ds: list[Defect]) -> list[Defect]:
    seen, out = set(), []
    for d in ds:
        if d.key not in seen:
            seen.add(d.key)
            out.append(d)
    return out


def run_rule_detectors(text: str, context: Iterable[tuple[str, str]] = (), parsed: Parsed | None = None) -> list[Defect]:
    p = parsed or parse(text)
    ds: list[Defect] = []
    ds += detect_ambiguity(p)
    ds += detect_untestable(p)
    ds += detect_incompleteness(p)
    ds += detect_unrealistic(p)
    ds += detect_inconsistent_terms(p)
    ds += detect_edge_cases(p)
    ds += detect_contradiction(p, list(context))
    # «короткое требование без параметров» — только если другие детекторы ничего не объяснили
    if any(d.rule_id != "inc.short" for d in ds):
        ds = [d for d in ds if d.rule_id != "inc.short"]
    return _uniq(ds)
