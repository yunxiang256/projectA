"""Isolated execution of the immutable DreamerV3 baseline."""

from __future__ import annotations

import sys
from pathlib import Path

from shift_dreamer.provenance import verify_manifest


def build_upstream_command(root: Path, arguments: list[str]) -> list[str]:
    main = root / "dreamerv3" / "main.py"
    if not main.is_file():
        raise FileNotFoundError(f"missing upstream entry point: {main}")
    return [sys.executable, str(main), *arguments]


def require_verified_upstream(root: Path) -> None:
    errors = verify_manifest(root)
    if errors:
        detail = "\n".join(errors)
        raise RuntimeError(f"upstream verification failed:\n{detail}")
