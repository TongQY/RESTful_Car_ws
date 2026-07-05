#!/usr/bin/env python3
"""Shared helpers for RESTful_Car_ws client demos."""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional

from dotenv import find_dotenv, load_dotenv


def load_project_env() -> None:
    """Load .env from the current project if it exists."""

    dotenv_path = find_dotenv(usecwd=True)
    if dotenv_path:
        load_dotenv(dotenv_path=dotenv_path, override=False)


def env_or_default(name: str, default: str) -> str:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        return default
    return value.strip()


def require_env(name: str, help_text: Optional[str] = None) -> str:
    value = os.getenv(name)
    if value is None or value.strip() == "":
        message = f"Missing required environment variable: {name}"
        if help_text:
            message += f"\n{help_text}"
        raise SystemExit(message)
    return value.strip()


def ensure_parent_dir(path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
