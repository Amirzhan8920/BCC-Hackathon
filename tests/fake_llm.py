"""Подставная модель для офлайн-тестов: отвечает заготовленным JSON по типу промпта."""
import json
import re

from req_validator import prompts
from req_validator.llm import BaseLLM


class FakeLLM(BaseLLM):
    provider = "fake"
    model = "fake-model"

    def __init__(self):
        super().__init__()
        self.systems = []

    def _raw(self, system, user):
        self.systems.append(system)
        if system == prompts.REQ_SYSTEM:
            batch = json.loads(user.split("идентификатор в отчёте):\n", 1)[1])
            checks = []
            for r in batch:
                findings = []
                if "дате совершения" in r["text"]:
                    findings.append({
                        "criterion": "Непротиворечивость", "severity": "критичный",
                        "quote": "Месяц определяется по дате совершения покупки в Алматы",
                        "related_quote": "Февральский счётчик вырос на 4 000 ₸",
                        "problem": "Покупка 31 января по Ф-2 относится к январю, а критерий приёмки ждёт февраль.",
                        "recommendation": "Определить, какая дата считается: совершения или проведения.",
                    })
                    # выдуманная цитата — должна быть отброшена
                    findings.append({
                        "criterion": "Однозначность", "severity": "значительный",
                        "quote": "Система должна работать быстро и удобно",
                        "problem": "Размыто.",
                    })
                checks.append({
                    "rid": r["rid"],
                    "verdicts": [{"criterion": "Проверяемость", "status": "нарушение" if findings else "соответствует", "comment": "тест"}],
                    "findings": findings,
                })
            return json.dumps({"checks": checks}, ensure_ascii=False)
        if system == prompts.SET_SYSTEM:
            return json.dumps({
                "verdicts": [{"criterion": "Непротиворечивость", "status": "нарушение", "comment": "Ф-3 и Ф-4"}],
                "findings": [{
                    "criterion": "Непротиворечивость", "severity": "критичный", "rids": [],
                    "quote": "На карту приходится максимум один такой push за календарный месяц",
                    "related_quote": "следующее достижение вызывает push независимо от истории предыдущей настройки",
                    "problem": "После смены порога Ф-4 требует второй push в месяце, Ф-3 его запрещает.",
                    "recommendation": "Явно указать приоритет правил.",
                }],
            }, ensure_ascii=False)
        if system == prompts.VERDICT_SYSTEM:
            # модель «слишком добра» — агент не должен дать итог мягче фактов
            return '```json\n{"ready": "да", "rationale": "Всё хорошо.", "fix_first": ["Исправить Ф-2"], "questions": [{"text": "Какая дата определяет месяц: совершения или проведения?", "to": "бизнес-заказчик", "options": ["совершения", "проведения"], "fids": ["D-001", "D-999"], "priority": "критичный"}]}\n```'
        if system == prompts.DEDUP_SYSTEM:
            items = json.loads(user.split("ЗАМЕЧАНИЯ:\n", 1)[1])
            same = [i["fid"] for i in items if "ERROR" in i["quote"] or "возвращается 404" in i["quote"]]
            return json.dumps({"groups": [same[:2], ["D-999", items[0]["fid"]]]})
        if system == prompts.SEGMENT_SYSTEM:
            return json.dumps({"requirements": [
                {"doc_id": "Ф-1", "section": "ФТ", "kind": "functional", "quote": "Держатель активной карты KZT задаёт целый порог от 1 000 до 1 000 000 ₸ включительно."},
                {"doc_id": None, "section": "x", "kind": "other", "quote": "Выдуманное требование, которого нет"},
            ]}, ensure_ascii=False)
        raise AssertionError("неизвестный промпт")
