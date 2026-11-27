"""Цепочка провайдеров для пайплайна анализа: DeepSeek → Gemini → rules-only.

* строгий JSON: ответ валидируется pydantic-схемой; при ошибке — повтор с текстом ошибки валидации;
* ретраи сети / 429 / 503 — внутри BaseLLM.json (llm.py);
* fallback: провайдер упал или вернул невалидный ответ после повторов → следующий в цепочке;
  все упали → StructuredLLM.call возвращает None, пайплайн работает на правилах (degraded=True);
* кэш на диске: sha256(провайдер, модель, system, user) → ответ; повторный eval бесплатный;
* учёт: вызовы, попадания в кэш, токены, стоимость по ценам из config/default.toml.
"""
from __future__ import annotations

import hashlib
import json
import os
import threading
from pathlib import Path
from typing import Optional, Type, TypeVar

from pydantic import BaseModel, ValidationError

from .config import ROOT, load_config
from .llm import BaseLLM, LLMError, OpenAICompatLLM, parse_json
from .schemas import Usage

M = TypeVar("M", bound=BaseModel)


class _Member:
    def __init__(self, name: str, llm: BaseLLM, price_in: float, price_out: float):
        self.name, self.llm, self.price_in, self.price_out = name, llm, price_in, price_out


def _build_member(name: str, cfg: dict) -> Optional[_Member]:
    pc = cfg.get("providers", {}).get(name, {})
    try:
        if name == "deepseek":
            key = os.getenv(pc.get("key_env", "DEEPSEEK_API_KEY"), "")
            base = pc.get("base_url", "https://api.deepseek.com")
            if not key and "deepseek" in os.getenv("OPENAI_BASE_URL", ""):
                key = os.getenv("OPENAI_API_KEY", "")
            if not key or key.startswith("your_"):
                return None
            llm = OpenAICompatLLM(key=key, base=base, model=os.getenv("DEEPSEEK_MODEL", pc.get("model", "deepseek-chat")))
            llm.provider = "deepseek"
        elif name == "gemini":
            key = os.getenv(pc.get("key_env", "GEMINI_API_KEY"), "") or os.getenv("GOOGLE_API_KEY", "")
            if not key or key.startswith("your_"):
                return None
            from .llm import GeminiLLM

            llm = GeminiLLM()
        else:
            return None
    except Exception:  # noqa: BLE001 — нет пакета/ключа: провайдер просто не участвует
        return None
    return _Member(name, llm, float(pc.get("price_in", 0)), float(pc.get("price_out", 0)))


class StructuredLLM:
    """LLM со строгим JSON по pydantic-схеме, fallback-цепочкой, кэшем и учётом стоимости."""

    def __init__(self, members: list[_Member] | None = None, cache_dir: str | None = None, cache: bool = True,
                 schema_retries: int = 2):
        self.members = members or []
        self.cache = cache
        self.read_cache = True  # False — свежие вызовы (кэш перезаписывается): честные время и стоимость
        self.cache_dir = Path(cache_dir) if cache_dir else ROOT / ".cache" / "llm"
        self.schema_retries = schema_retries
        self.usage = Usage()
        self._lock = threading.Lock()

    @classmethod
    def from_config(cls, providers: list[str] | None = None, cfg: dict | None = None) -> "StructuredLLM":
        cfg = cfg or load_config()
        pc = cfg.get("providers", {})
        names = providers if providers is not None else pc.get("chain", ["deepseek", "gemini"])
        members = [m for m in (_build_member(n, cfg) for n in names) if m]
        return cls(members, cache_dir=str(ROOT / pc.get("cache_dir", ".cache/llm")), cache=pc.get("cache", True),
                   schema_retries=int(pc.get("max_schema_retries", 2)))

    @classmethod
    def from_llm(cls, llm: BaseLLM, name: str = "custom", cache: bool = False) -> "StructuredLLM":
        """Обёртка над готовым BaseLLM (тесты, свой провайдер)."""
        return cls([_Member(name, llm, 0.0, 0.0)], cache=cache)

    @property
    def available(self) -> bool:
        return bool(self.members)

    @property
    def label(self) -> str:
        return " → ".join(f"{m.name}:{m.llm.model}" for m in self.members) or "rules-only"

    # --- кэш
    def _key(self, m: _Member, system: str, user: str) -> str:
        h = hashlib.sha256(json.dumps([m.name, m.llm.model, system, user], ensure_ascii=False).encode()).hexdigest()
        return h

    def _cache_get(self, key: str):
        if not self.cache or not self.read_cache:
            return None
        p = self.cache_dir / key[:2] / f"{key}.json"
        if p.exists():
            try:
                return json.loads(p.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError):
                return None
        return None

    def _cache_put(self, key: str, data) -> None:
        if not self.cache:
            return
        p = self.cache_dir / key[:2] / f"{key}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")

    def _account(self, m: _Member, tin: int, tout: int, cached: bool, usage: Usage | None) -> None:
        cost = (tin * m.price_in + tout * m.price_out) / 1_000_000
        for u in filter(None, (self.usage, usage)):
            with self._lock:
                u.calls += 1
                u.cached += int(cached)
                if not cached:
                    u.tokens_in += tin
                    u.tokens_out += tout
                    u.cost_usd = round(u.cost_usd + cost, 6)
                u.providers[m.name] = u.providers.get(m.name, 0) + 1

    def call(self, system: str, user: str, schema: Type[M], usage: Usage | None = None) -> Optional[M]:
        """Возвращает объект схемы или None, если ни один провайдер не дал валидного ответа."""
        for i, m in enumerate(self.members):
            key = self._key(m, system, user)
            hit = self._cache_get(key)
            if hit is not None:
                try:
                    obj = schema.model_validate(hit["data"])
                    self._account(m, hit.get("tin", 0), hit.get("tout", 0), True, usage)
                    return obj
                except ValidationError:
                    pass
            u = user
            for _attempt in range(self.schema_retries + 1):
                try:
                    data = m.llm.json(system, u)
                except LLMError as e:
                    self._note_fallback(m, f"{m.name}: {e}", usage)
                    break
                tin, tout = m.llm.last_tokens
                try:
                    obj = schema.model_validate(data)
                except ValidationError as e:
                    self._account(m, tin, tout, False, usage)
                    u = (user + "\n\nПрошлый ответ не прошёл проверку схемы. Ошибки:\n"
                         + str(e)[:1500] + "\nВерни исправленный JSON строго по схеме.")
                    continue
                self._account(m, tin, tout, False, usage)
                self._cache_put(key, {"data": obj.model_dump(mode="json"), "tin": tin, "tout": tout})
                return obj
            else:
                self._note_fallback(m, f"{m.name}: ответ не прошёл схему {schema.__name__}", usage)
            if i + 1 < len(self.members):
                continue
        return None

    def _note_fallback(self, m: _Member, msg: str, usage: Usage | None) -> None:
        for u in filter(None, (self.usage, usage)):
            with self._lock:
                u.fallbacks.append(msg[:200])


def parse_any(text: str):  # реэкспорт для тестов
    return parse_json(text)
