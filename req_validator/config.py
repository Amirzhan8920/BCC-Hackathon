"""Конфиг (config/default.toml) и промпты (prompts/*.md) лежат вне кода.

Переопределение: переменная окружения REQV_CONFIG=путь/к/своему.toml (сливается поверх default).
"""
from __future__ import annotations

import os
import tomllib
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"
PROMPTS_DIR = ROOT / "prompts"


def _merge(a: dict, b: dict) -> dict:
    out = dict(a)
    for k, v in b.items():
        out[k] = _merge(out[k], v) if isinstance(v, dict) and isinstance(out.get(k), dict) else v
    return out


@lru_cache(maxsize=4)
def load_config(path: str | None = None) -> dict:
    cfg = tomllib.loads((CONFIG_DIR / "default.toml").read_text(encoding="utf-8"))
    extra = path or os.getenv("REQV_CONFIG")
    if extra:
        cfg = _merge(cfg, tomllib.loads(Path(extra).read_text(encoding="utf-8")))
    return cfg


@lru_cache(maxsize=32)
def prompt(name: str) -> str:
    return (PROMPTS_DIR / f"{name}.md").read_text(encoding="utf-8").strip()
