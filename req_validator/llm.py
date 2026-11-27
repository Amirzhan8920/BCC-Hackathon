"""Подключение к LLM. Провайдер меняется переменной LLM_PROVIDER, остальной код от него не зависит.

Поддержано:
* gemini — Google AI Studio (бесплатный ключ), пакет google-genai;
* openai — любой OpenAI-совместимый API (OpenAI, OpenRouter, Groq, Ollama, vLLM, LM Studio);
* anthropic — Claude API;
* none — без модели, только правила (для отладки и демонстрации).
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
from collections import Counter
from typing import Any


class LLMError(RuntimeError):
    pass


class BaseLLM:
    provider = "base"
    model = ""

    def __init__(self) -> None:
        self.calls = 0
        self.min_interval = float(os.getenv("LLM_MIN_INTERVAL", "0") or 0)
        self.max_retries = int(os.getenv("LLM_MAX_RETRIES", "6") or 6)
        self.temperature = float(os.getenv("LLM_TEMPERATURE", "0.1") or 0.1)
        self._last = 0.0
        self._lock = threading.Lock()
        self.usage: Counter = Counter()  # успешные ответы по моделям
        self.tokens_in = 0  # учёт токенов (если провайдер их возвращает)
        self.tokens_out = 0
        self._tl = threading.local()

    def _record_tokens(self, tin, tout) -> None:
        tin, tout = int(tin or 0), int(tout or 0)
        self._tl.last = (tin, tout)
        with self._lock:
            self.tokens_in += tin
            self.tokens_out += tout

    @property
    def last_tokens(self) -> tuple[int, int]:
        return getattr(self._tl, "last", (0, 0))

    @property
    def available(self) -> bool:
        return True

    def switch_model(self, err: Exception, attempt: int, model: str = "") -> bool:
        """Переход на запасную модель при перегрузке основной. По умолчанию не используется."""
        return False

    @property
    def model_label(self) -> str:
        if len(self.usage) > 1:
            return ", ".join(f"{m} ({n} запр.)" for m, n in self.usage.most_common())
        return next(iter(self.usage), self.model)

    def _raw(self, system: str, user: str) -> str:  # pragma: no cover - реализуют наследники
        raise NotImplementedError

    def json(self, system: str, user: str) -> Any:
        """Запрос с ответом в JSON. Повторяет при сетевых ошибках, лимитах и битом JSON."""
        last_err: Exception | None = None
        for attempt in range(self.max_retries):
            with self._lock:  # запросы из нескольких потоков стартуют не чаще min_interval
                wait = self.min_interval - (time.time() - self._last)
                if wait > 0:
                    time.sleep(wait)
                self._last = time.time()
                self.calls += 1
                model = self.model
            try:
                text = self._raw(system, user)
                data = parse_json(text)
                with self._lock:
                    self.usage[model] += 1
                return data
            except json.JSONDecodeError as e:
                last_err = e
                user = user + "\n\nВНИМАНИЕ: прошлый ответ был невалидным JSON. Верни строго один JSON-объект."
            except Exception as e:  # noqa: BLE001
                last_err = e
                delay = _retry_delay(e, attempt)
                if delay is None:
                    raise LLMError(f"{self.provider}: {e}") from e
                if self.switch_model(e, attempt, model):
                    delay = 1.0
                elif is_daily_quota(e) and model != self.model:
                    delay = 1.0  # другой поток уже переключил модель — просто повторяем
                elif is_daily_quota(e):
                    raise LLMError(
                        f"{self.provider}: исчерпан дневной лимит бесплатного тарифа для модели {self.model}. "
                        "Укажите другую модель в GEMINI_MODEL или повторите завтра."
                    ) from e
                time.sleep(delay)
        raise LLMError(f"{self.provider}: не удалось получить ответ после {self.max_retries} попыток: {last_err}")


def _retry_delay(e: Exception, attempt: int) -> float | None:
    msg = str(e)
    code = getattr(e, "code", None) or getattr(e, "status_code", None)
    resp = getattr(e, "response", None)
    if code is None and resp is not None:
        code = getattr(resp, "status_code", None)
    transient = code in (408, 409, 429, 500, 502, 503, 504) or any(
        k in msg for k in ("RESOURCE_EXHAUSTED", "UNAVAILABLE", "overloaded", "timed out", "Timeout",
                           "Connection", "disconnected", "RemoteProtocolError")
    )
    if not transient:
        return None
    m = re.search(r"retryDelay[\"': ]+(\d+(?:\.\d+)?)s", msg) or re.search(r"retry in (\d+(?:\.\d+)?)s", msg)
    if m:
        return min(float(m.group(1)) + 1, 90.0)  # дневной лимит ждать бессмысленно — максимум 90 с
    return min(60.0, 2.0 * (2**attempt))


def is_daily_quota(e: Exception) -> bool:
    return "PerDay" in str(e)


def parse_json(text: str) -> Any:
    t = text.strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t, flags=re.S)
    try:
        return json.loads(t)
    except json.JSONDecodeError:
        start = min([i for i in (t.find("{"), t.find("[")) if i >= 0], default=-1)
        end = max(t.rfind("}"), t.rfind("]"))
        if start >= 0 and end > start:
            return json.loads(t[start : end + 1])
        raise


class GeminiLLM(BaseLLM):
    provider = "gemini"

    def __init__(self) -> None:
        super().__init__()
        self.key = os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        self.model = os.getenv("GEMINI_MODEL", "gemini-3.8-flash")
        fb = os.getenv("GEMINI_FALLBACK_MODELS", "gemini-3.6-flash,gemini-3.5-flash,gemini-3.5-flash-lite,gemini-3.1-flash-lite")
        self.fallbacks = [m.strip() for m in fb.split(",") if m.strip() and m.strip() != self.model]
        if not self.key or self.key.startswith("your_"):
            raise LLMError("Не задан GEMINI_API_KEY. Получите ключ на https://aistudio.google.com/apikey и впишите в .env")
        from google import genai

        self.client = genai.Client(api_key=self.key)

    def switch_model(self, err: Exception, attempt: int, model: str = "") -> bool:
        # модель перегружена (503) или исчерпан её дневной лимит (429 per day) — пробуем запасную
        msg = str(err)
        overloaded = "UNAVAILABLE" in msg or "high demand" in msg
        daily = "PerDay" in msg
        with self._lock:
            if model and model != self.model:
                return True  # другой поток уже переключил модель
            if self.fallbacks and (daily or (overloaded and attempt >= 1)):
                self.model = self.fallbacks.pop(0)
                why = "исчерпан дневной лимит" if daily else "модель перегружена"
                print(f"      ! {why}, переключаюсь на {self.model}", flush=True)
                return True
        return False

    def _raw(self, system: str, user: str) -> str:
        from google.genai import types

        resp = self.client.models.generate_content(
            model=self.model,
            contents=user,
            config=types.GenerateContentConfig(
                system_instruction=system,
                temperature=self.temperature,
                response_mime_type="application/json",
            ),
        )
        um = getattr(resp, "usage_metadata", None)
        if um is not None:
            self._record_tokens(getattr(um, "prompt_token_count", 0), getattr(um, "candidates_token_count", 0))
        if not resp.text:
            raise LLMError("пустой ответ модели (возможно, сработал фильтр безопасности)")
        return resp.text


class OpenAICompatLLM(BaseLLM):
    provider = "openai"

    def __init__(self, key: str | None = None, base: str | None = None, model: str | None = None) -> None:
        super().__init__()
        import httpx

        self.key = key if key is not None else os.getenv("OPENAI_API_KEY", "")
        self.base = (base or os.getenv("OPENAI_BASE_URL", "https://api.openai.com/v1")).rstrip("/")
        self.model = model or os.getenv("OPENAI_MODEL", "gpt-4o-mini")
        self.http = httpx.Client(timeout=float(os.getenv("LLM_TIMEOUT", "300")))

    def _raw(self, system: str, user: str) -> str:
        headers = {"Authorization": f"Bearer {self.key}"} if self.key else {}
        body = {
            "model": self.model,
            "temperature": self.temperature,
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
            "response_format": {"type": "json_object"},
            "max_tokens": int(os.getenv("OPENAI_MAX_TOKENS", "8192")),
        }
        r = self.http.post(f"{self.base}/chat/completions", json=body, headers=headers)
        r.raise_for_status()
        data = r.json()
        u = data.get("usage") or {}
        self._record_tokens(u.get("prompt_tokens"), u.get("completion_tokens"))
        return data["choices"][0]["message"]["content"]


class AnthropicLLM(BaseLLM):
    provider = "anthropic"

    def __init__(self) -> None:
        super().__init__()
        import httpx

        self.key = os.getenv("ANTHROPIC_API_KEY", "")
        self.model = os.getenv("ANTHROPIC_MODEL", "claude-sonnet-5-5")
        if not self.key:
            raise LLMError("Не задан ANTHROPIC_API_KEY")
        self.http = httpx.Client(timeout=float(os.getenv("LLM_TIMEOUT", "300")))

    def _raw(self, system: str, user: str) -> str:
        r = self.http.post(
            "https://api.anthropic.com/v1/messages",
            headers={"x-api-key": self.key, "anthropic-version": "2023-06-01"},
            json={
                "model": self.model,
                "max_tokens": 16000,
                "temperature": self.temperature,
                "system": system + "\nОтвечай только JSON без пояснений.",
                "messages": [{"role": "user", "content": user}],
            },
        )
        r.raise_for_status()
        data = r.json()
        u = data.get("usage") or {}
        self._record_tokens(u.get("input_tokens"), u.get("output_tokens"))
        return "".join(b.get("text", "") for b in data["content"])


class NoLLM(BaseLLM):
    provider = "none"
    model = "— (только правила)"

    @property
    def available(self) -> bool:
        return False

    def _raw(self, system: str, user: str) -> str:
        raise LLMError("модель отключена (LLM_PROVIDER=none)")


class ChainLLM(BaseLLM):
    """Fallback-цепочка: DeepSeek → Gemini. Если упали все — LLMError, конвейер помечает прогон неполным
    и опирается на правила."""
    provider = "chain"

    @property
    def calls(self) -> int:  # все попытки всех провайдеров, включая повторы и неуспешные
        return sum(m.calls for m in getattr(self, "members", []))

    @calls.setter
    def calls(self, v: int) -> None:  # BaseLLM.__init__ присваивает 0 — игнорируем
        pass

    def __init__(self, members: list[BaseLLM]) -> None:
        super().__init__()
        if not members:
            raise LLMError("chain: не задан ни один ключ (DEEPSEEK_API_KEY / GEMINI_API_KEY)")
        self.members = members
        self.model = members[0].model

    def json(self, system: str, user: str):
        errs = []
        for m in self.members:
            try:
                data = m.json(system, user)
                with self._lock:
                    self.usage[f"{m.provider}:{m.model}"] += 1
                return data
            except LLMError as e:
                errs.append(str(e)[:200])
                print(f"      ! {m.provider} недоступен, пробую следующий провайдер", flush=True)
        raise LLMError("chain: все провайдеры недоступны: " + " | ".join(errs))


def _chain_members() -> list[BaseLLM]:
    out: list[BaseLLM] = []
    key = os.getenv("DEEPSEEK_API_KEY", "")
    if key and not key.startswith("your_"):
        ds = OpenAICompatLLM(key=key, base=os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com"),
                             model=os.getenv("DEEPSEEK_MODEL", "deepseek-chat"))
        ds.provider = "deepseek"
        out.append(ds)
    try:
        out.append(GeminiLLM())
    except (LLMError, ImportError):
        pass
    return out


def make_llm(provider: str | None = None) -> BaseLLM:
    p = (provider or os.getenv("LLM_PROVIDER") or "chain").lower()
    if p == "chain":
        members = _chain_members()
        if not members:
            nl = NoLLM()
            nl.no_keys = True  # ключей нет — работаем на правилах, отчёт помечается
            return nl
        return ChainLLM(members)
    if p == "gemini":
        return GeminiLLM()
    if p in ("openai", "ollama", "openrouter", "groq", "vllm"):
        return OpenAICompatLLM()
    if p in ("anthropic", "claude"):
        return AnthropicLLM()
    if p in ("none", "off", "rules"):
        return NoLLM()
    raise LLMError(f"Неизвестный провайдер: {p}")
