"""Версия агента для паспорта прогона: тег/коммит git, иначе номер версии пакета."""
from __future__ import annotations

import subprocess
from pathlib import Path

from . import __version__

ROOT = Path(__file__).resolve().parent.parent


def agent_version() -> str:
    try:
        desc = subprocess.run(
            ["git", "-C", str(ROOT), "describe", "--tags", "--always", "--dirty"],
            capture_output=True, text=True, timeout=5,
        )
        if desc.returncode == 0 and desc.stdout.strip():
            return f"{__version__} (git {desc.stdout.strip()})"
    except (OSError, subprocess.SubprocessError):
        pass
    return __version__
