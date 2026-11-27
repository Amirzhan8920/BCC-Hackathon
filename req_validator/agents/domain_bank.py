"""Банковский пакет (РК): KYC/AML, лимиты, персональные данные, SLA, аудит, регуляторка.

Детекторы находят пропущенные NFR и регуляторные условия; шаблоны вопросов — в questions.py
(rule_id с префиксом bank.*). Законы и регулятор называются без номеров статей.
"""
from __future__ import annotations

import re

from ..schemas import Defect
from .parser import Parsed

LAW_PDN = "Закон РК «О персональных данных и их защите»"
LAW_AML = "Закон РК «О противодействии легализации (отмыванию) доходов, полученных преступным путём, и финансированию терроризма»"
REGULATOR = "АРРФР"

PDN_RE = re.compile(
    r"(персональн\w+ данн\w+(?: клиент\w*)?|удостоверени\w+ личности и селфи|удостоверени\w+ личности|биометри\w+|\bИИН\b|"
    r"номер карты|данные клиента)", re.I)
PDN_GUARD_RE = re.compile(r"(шифр|маскир|согласи|AES|PCI|последние 4|последние четыре|•\d{4}|доступ по ролям|на территории РК|в РК)", re.I)
TRANSFER_OUT_RE = re.compile(r"(передаются партн\w+|передаются третьим лицам|передаются в [\w ]+компани\w+)", re.I)
STORE_RE = re.compile(r"(хранятся в базе данных|хранятся в БД|хранятся на сервер\w+)", re.I)
RETENTION_RE = re.compile(r"(\d+\s*(?:лет|года|год|месяц\w*|дн\w*)|бессрочно)", re.I)
FULL_PAN_RE = re.compile(r"(отображается [\w -]*полностью|полный номер карты|номер карты полностью)", re.I)
ROLLBACK_RE = re.compile(r"(схем\w+ отката[\w ]*|откат\w* решени\w+)", re.I)
UNAVAIL_RE = re.compile(r"((?:при|в случае) (?:недоступност|отказ|сбо)\w* [\w ]+)", re.I)
RTO_RE = re.compile(r"(\d+\s*(?:минут|секунд|час))", re.I)
AUTH_RE = re.compile(r"((?:вход|авторизаци\w*) в (?:приложени|систем|мобильн|интернет-банк)\w*)", re.I)
SESSION_RE = re.compile(r"(сесси\w+|бездейств\w+|попыт\w+|заверш\w+)", re.I)
PHONE_TRANSFER_RE = re.compile(r"(\bПеревод\w* (?:по номеру|на карту|по реквизит)\w*(?: \w+)?)")
LIMIT_RE = re.compile(r"(лимит|не более \d|до \d[\d ]* ₸|антифрод)", re.I)
STATEMENT_RE = re.compile(r"((?:скачать|получить|сформировать|выгрузить) выписк\w*[\w ]*)", re.I)


def detect_bank(p: Parsed) -> list[Defect]:
    t = p.text
    out: list[Defect] = []

    def add(type_, span, sev, expl, rid):
        out.append(Defect(type=type_, span=span.strip(" ,.;"), severity=sev, explanation=expl, source="domain", rule_id=rid))

    m = FULL_PAN_RE.search(t)
    if m:
        add("missing_nfr", m.group(1), "critical", "Полный номер карты вне защищённого контура нарушает PCI DSS: показывать только последние 4 цифры.",
            "bank.pan")
    m = TRANSFER_OUT_RE.search(t)
    if m and not re.search(r"согласи", t, re.I):
        add("missing_nfr", m.group(1), "critical", f"Передача ПДн третьим лицам без согласия клиента ({LAW_PDN}).", "bank.consent")
    m = STORE_RE.search(t)
    if m and PDN_RE.search(t) and not PDN_GUARD_RE.search(t):
        add("missing_nfr", m.group(1), "critical", f"Не заданы шифрование, доступ, срок и место хранения ПДн ({LAW_PDN}).",
            "bank.pdn_storage")
    elif not out:
        m = PDN_RE.search(t)
        if m and re.search(r"(идентификац|верификац|селфи|биометр)", t, re.I) and not PDN_GUARD_RE.search(t) \
                and not RETENTION_RE.search(t):
            add("missing_nfr", m.group(1), "major", f"Биометрия и документ — ПДн: не заданы хранение, срок и доступ ({LAW_PDN}).",
                "bank.biometry")
    m = re.search(r"(Подозрительн\w+ операци\w+|подозрительн\w+ операци\w+)", t)
    if m and not re.search(r"(признак|сценари|правил\w+ мониторинга|справочник)", t, re.I):
        add("incompleteness", m.group(1), "critical", f"Не заданы признаки подозрительной операции и порядок передачи сведений ({LAW_AML}).", "bank.aml")
    m = re.search(r"((?:действия|операции|события|обращения)?\s*\w*\s*логиру\w+|записыва\w+ в журнал)", t, re.I)
    if m and not re.search(r"(пол[яе]|ID |хран\w+ \d|\d+ лет)", t):
        add("incompleteness", m.group(1), "major", "Не заданы поля журнала аудита, срок хранения и доступ.", "bank.audit")
    m = ROLLBACK_RE.search(t)
    if m:
        add("missing_nfr", m.group(1), "major", "Нет схемы отката или скрытия функционала (feature flag).", "bank.rollback")
    m = UNAVAIL_RE.search(t)
    if m and not RTO_RE.search(t):
        add("missing_nfr", m.group(1), "minor", "Не задано допустимое время недоступности и восстановления (RTO).", "bank.rto")
    m = AUTH_RE.search(t)
    if m and not SESSION_RE.search(t):
        add("missing_nfr", m.group(1), "minor", "Нет требований к сессии и блокировке после неудачных попыток входа.", "bank.session")
    m = PHONE_TRANSFER_RE.search(t)
    if m and not LIMIT_RE.search(t):
        add("missing_nfr", m.group(1), "minor", "Не заданы лимиты и антифрод-проверки перевода.", "bank.transfer_limits")
    m = STATEMENT_RE.search(t)
    if m and not re.search(r"(\d+\s*секунд|не дольше|до \d+ месяц)", t, re.I):
        add("missing_nfr", m.group(1), "minor", "Нет ограничения периода и времени формирования выписки.", "bank.statement")
    return out
