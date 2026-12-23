# SPDX-License-Identifier: MIT
# Copyright (c) 2025-2026 Michael L. McKnight (ML), ML Innovations Research Lab
# Contributor: Korg (AI assistant, Grok Bot)
"""Locate the installed ``shardmill`` console script without assuming a repo-local ``.venv``.

Works for a local ``.venv``, a CI install into the runner's Python, or any other
environment where ``pip install -e .`` placed the script next to the interpreter.
"""

from __future__ import annotations

import shutil
import sys
import sysconfig
from pathlib import Path


def shardmill_console_script() -> str:
    """Return the path to the installed ``shardmill`` console script."""
    name = "shardmill.exe" if sys.platform == "win32" else "shardmill"
    candidates = [
        Path(sys.executable).parent / name,
        Path(sysconfig.get_path("scripts")) / name,
    ]
    for candidate in candidates:
        if candidate.is_file():
            return str(candidate)
    found = shutil.which("shardmill")
    if found:
        return found
    raise FileNotFoundError(
        "shardmill console script not found; install it with: python -m pip install -e '.[dev]'"
    )
