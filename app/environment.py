"""Small shared loader for the repository's optional root ``.env`` file."""

from __future__ import annotations

import os
from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parents[1]


def load_project_env(root: Path | None = None) -> None:
    """Load missing environment keys from ``root/.env`` without logging values.

    Existing process environment always wins. This intentionally supports the
    simple KEY=VALUE format already used by this project and does not expand
    shell syntax or interpolate other variables.
    """
    env_path = Path(root or PROJECT_ROOT) / ".env"
    if not env_path.is_file():
        return
    for line in env_path.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        key = key.strip()
        value = value.strip().strip("\"'")
        if key and key not in os.environ:
            os.environ[key] = value
