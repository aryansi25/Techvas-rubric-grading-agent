"""Runtime configuration and feature-flag helpers (defaulting optional UI/checks off)."""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv

_DOTENV_PATH = Path(__file__).parent / ".env"
if _DOTENV_PATH.exists():
    load_dotenv(dotenv_path=_DOTENV_PATH, override=False)

INVALID_ESSAY_MESSAGE = (
    "This doesn't look like a valid essay for this prompt. Please check the prompt and essay."
)

_TRUE_VALUES = {"1", "true", "yes", "on"}


def get_bool_flag(name: str, default: bool = False) -> bool:
    """Read a boolean environment flag dynamically so runtime/test overrides take effect."""
    raw = os.getenv(name)
    if raw is None:
        return default
    norm = raw.strip().lower()
    if not norm:
        return default
    return norm in _TRUE_VALUES


def show_next_steps() -> bool:
    return get_bool_flag("SHOW_NEXT_STEPS", default=False)


def show_language_issues() -> bool:
    return get_bool_flag("SHOW_LANGUAGE_ISSUES", default=False)


def show_quality_notices() -> bool:
    return get_bool_flag("SHOW_QUALITY_NOTICES", default=False)
